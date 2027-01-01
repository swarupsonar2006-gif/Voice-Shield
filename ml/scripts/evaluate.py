"""
Voice Shield — Model Evaluation Script
Benchmark models against real/fake audio datasets.
Produces accuracy, precision, recall, F1, and EER metrics.
"""

import os
import sys
import json
import glob
import numpy as np
from pathlib import Path
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))
from preprocess import load_audio, sliding_window, SAMPLE_RATE, WINDOW_SAMPLES, HOP_SAMPLES
from inference import VoiceShieldDetector


DEFAULT_EVAL_DIR = Path(__file__).resolve().parents[1] / "evaluation"


def evaluate_dataset(
    detector: VoiceShieldDetector,
    real_dir: str,
    fake_dir: str,
    output_dir: str = str(DEFAULT_EVAL_DIR)
) -> dict:
    """
    Evaluate detector on a dataset of real and fake audio files.
    
    Args:
        detector: Loaded VoiceShieldDetector instance
        real_dir: Directory containing real/bonafide audio files
        fake_dir: Directory containing fake/spoof audio files
        output_dir: Where to save evaluation results
    
    Returns:
        Dictionary with all metrics
    """
    
    audio_extensions = {'.wav', '.mp3', '.flac', '.ogg', '.m4a'}
    
    def get_audio_files(directory):
        files = []
        for ext in audio_extensions:
            files.extend(glob.glob(os.path.join(directory, f"*{ext}")))
        return sorted(files)
    
    real_files = get_audio_files(real_dir)
    fake_files = get_audio_files(fake_dir)
    
    print(f"📂 Real files: {len(real_files)}")
    print(f"📂 Fake files: {len(fake_files)}")
    
    if not real_files or not fake_files:
        print("❌ Need both real and fake audio files for evaluation.")
        return {}
    
    # Run predictions
    y_true = []  # 0 = real, 1 = fake
    y_scores = []  # model confidence
    y_pred = []  # model prediction
    latencies_ms = []
    no_speech_skipped = 0
    errors = []
    
    print("\n🔍 Evaluating real files...")
    for i, f in enumerate(real_files):
        try:
            result = detector.analyze_file(f)
            if result.get('status') == 'no_speech':
                no_speech_skipped += 1
                continue
            y_true.append(0)
            y_scores.append(result['confidence'])
            y_pred.append(1 if result['is_fake'] else 0)
            if result.get('avg_latency_ms', 0) > 0:
                latencies_ms.append(result['avg_latency_ms'])
            if (i + 1) % 10 == 0:
                print(f"   [{i+1}/{len(real_files)}]")
        except Exception as e:
            errors.append(f"Real: {f} → {e}")
    
    print("\n🔍 Evaluating fake files...")
    for i, f in enumerate(fake_files):
        try:
            result = detector.analyze_file(f)
            if result.get('status') == 'no_speech':
                no_speech_skipped += 1
                continue
            y_true.append(1)
            y_scores.append(result['confidence'])
            y_pred.append(1 if result['is_fake'] else 0)
            if result.get('avg_latency_ms', 0) > 0:
                latencies_ms.append(result['avg_latency_ms'])
            if (i + 1) % 10 == 0:
                print(f"   [{i+1}/{len(fake_files)}]")
        except Exception as e:
            errors.append(f"Fake: {f} → {e}")

    if not y_true or len(set(y_true)) < 2:
        print("❌ Need at least one scored real file and one scored fake file for metrics.")
        return {}
    
    y_true = np.array(y_true)
    y_scores = np.array(y_scores)
    y_pred = np.array(y_pred)
    
    # Calculate metrics
    tp = np.sum((y_pred == 1) & (y_true == 1))
    tn = np.sum((y_pred == 0) & (y_true == 0))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    
    accuracy = (tp + tn) / len(y_true) if len(y_true) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    # Calculate EER (Equal Error Rate)
    from sklearn.metrics import roc_curve
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1 - tpr
    eer_idx = np.nanargmin(np.abs(fpr - fnr))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2)
    eer_threshold = float(thresholds[eer_idx])
    
    model_size_mb = getattr(detector, "model_size_mb", None)
    if model_size_mb is None and detector.model_path.exists():
        model_size_mb = round(detector.model_path.stat().st_size / (1024 * 1024), 3)
    avg_latency_ms = round(float(np.mean(latencies_ms)), 2) if latencies_ms else 0.0

    metrics = {
        "timestamp": datetime.now().isoformat(),
        "model": str(detector.model_path),
        "model_size_mb": model_size_mb,
        "window_samples": getattr(detector, "window_samples", WINDOW_SAMPLES),
        "spoof_index": getattr(detector, "spoof_index", 1),
        "apply_zscore": getattr(detector, "apply_zscore", True),
        "pad_mode": getattr(detector, "pad_mode", "zero"),
        "vad_enabled": getattr(detector, "vad", None) is not None,
        "threshold": detector.threshold,
        "strategy": detector.decision_strategy,
        "dataset": {
            "real_files": len(real_files),
            "fake_files": len(fake_files),
            "no_speech_skipped": no_speech_skipped,
            "errors": len(errors)
        },
        "metrics": {
            "accuracy": round(accuracy, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "eer": round(eer, 4),
            "eer_threshold": round(eer_threshold, 4),
            "avg_latency_ms": avg_latency_ms,
        },
        "confusion_matrix": {
            "true_positives": int(tp),
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn)
        },
        "errors": errors[:10]  # First 10 errors
    }
    
    # Print results
    print("\n" + "=" * 50)
    print("📊 EVALUATION RESULTS")
    print("=" * 50)
    print(f"  Accuracy:  {accuracy:.2%}")
    print(f"  Precision: {precision:.2%}")
    print(f"  Recall:    {recall:.2%}")
    print(f"  F1 Score:  {f1:.2%}")
    print(f"  EER:       {eer:.2%} (at threshold {eer_threshold:.4f})")
    print(f"\n  Confusion Matrix:")
    print(f"    TP={tp}  FP={fp}")
    print(f"    FN={fn}  TN={tn}")
    if errors:
        print(f"\n  ⚠️ {len(errors)} files had errors")
    print("=" * 50)
    
    # Save results
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f"eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(output_file, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\n💾 Results saved to: {output_file}")
    
    return metrics


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate a Voice Shield ONNX detector")
    parser.add_argument("model_path", help="Path to ONNX model file")
    parser.add_argument("real_dir", help="Directory containing real/bonafide audio")
    parser.add_argument("fake_dir", help="Directory containing fake/spoof audio")
    parser.add_argument("--preset", choices=["dhwani", "aasist-l"], default=None)
    parser.add_argument("--spoof-index", type=int, choices=[0, 1], default=None)
    parser.add_argument("--no-zscore", action="store_true")
    parser.add_argument("--pad-mode", choices=["zero", "repeat"], default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--strategy", choices=["average", "max", "majority"], default="average")
    parser.add_argument("--no-vad", action="store_true")
    parser.add_argument("--output-dir", default=str(DEFAULT_EVAL_DIR))
    args = parser.parse_args()

    kwargs = {
        "threshold": args.threshold,
        "decision_strategy": args.strategy,
        "use_vad": not args.no_vad,
    }
    if args.spoof_index is not None:
        kwargs["spoof_index"] = args.spoof_index
    if args.no_zscore:
        kwargs["apply_zscore"] = False
    if args.pad_mode is not None:
        kwargs["pad_mode"] = args.pad_mode

    if args.preset:
        detector = VoiceShieldDetector.from_preset(args.preset, args.model_path, **kwargs)
    else:
        detector = VoiceShieldDetector(args.model_path, **kwargs)

    evaluate_dataset(detector, args.real_dir, args.fake_dir, output_dir=args.output_dir)
