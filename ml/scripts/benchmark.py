"""
Voice Shield — Multi-Model Benchmark & Class-Order Verification
Compares models (e.g., AASIST-L vs. Dhwani) on the exact same real/fake dataset
and empirically checks which logit index corresponds to spoof/fake vs. bonafide.
"""

import glob
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import evaluate_dataset
from inference import VoiceShieldDetector
from plot_scores import plot_benchmark_comparison
from preprocess import AUDIO_EXTENSIONS, load_audio, sliding_window


DEFAULT_EVAL_DIR = Path(__file__).resolve().parents[1] / "evaluation"


def _list_audio(directory: str) -> List[str]:
    files: List[str] = []
    for ext in AUDIO_EXTENSIONS:
        files.extend(glob.glob(os.path.join(directory, f"*{ext}")))
    return sorted(files)


def _mean_logits_for_dir(detector: VoiceShieldDetector, directory: str, max_files: int = 20) -> Tuple[Optional[np.ndarray], int]:
    """Compute average raw (2,) logits over active speech windows in directory."""
    files = _list_audio(directory)[:max_files]
    logits_list: List[np.ndarray] = []

    for f in files:
        audio = load_audio(f)
        raw_chunks = sliding_window(
            audio,
            detector.window_samples,
            detector.hop_samples,
            do_normalize=False,
            pad_mode=detector.pad_mode,
        )
        for raw_chunk in raw_chunks:
            if detector.vad is not None and not detector.vad.has_speech(raw_chunk, reset=True):
                continue
            prepared = detector._prepare_chunk(raw_chunk)
            out = detector.predict_logits(prepared)
            logits_list.append(out[0][:2])

    if not logits_list:
        return None, 0
    return np.mean(np.stack(logits_list, axis=0), axis=0), len(logits_list)


def verify_class_order(
    detector: VoiceShieldDetector,
    real_dir: str,
    fake_dir: str,
    max_files: int = 20,
) -> Dict:
    """
    Empirically check which output logit index increases on fake audio vs. real audio.
    Prevents silent label-inversion bugs (e.g., AASIST-L index 0 = spoof vs. Dhwani index 1).
    """
    real_mean, real_windows = _mean_logits_for_dir(detector, real_dir, max_files=max_files)
    fake_mean, fake_windows = _mean_logits_for_dir(detector, fake_dir, max_files=max_files)

    if real_mean is None or fake_mean is None:
        return {
            "ok": False,
            "error": "Need at least one speech window in both real_dir and fake_dir.",
            "real_windows": real_windows,
            "fake_windows": fake_windows,
        }

    # Positive delta means that index is HIGHER on fake audio than on real audio
    delta = fake_mean - real_mean
    inferred_spoof_index = int(np.argmax(delta))
    separation = float(delta[inferred_spoof_index] - delta[1 - inferred_spoof_index])

    return {
        "ok": True,
        "model": str(detector.model_path),
        "real_windows": real_windows,
        "fake_windows": fake_windows,
        "real_mean_logits": [round(float(x), 4) for x in real_mean],
        "fake_mean_logits": [round(float(x), 4) for x in fake_mean],
        "delta_fake_minus_real": [round(float(x), 4) for x in delta],
        "inferred_spoof_index": inferred_spoof_index,
        "configured_spoof_index": detector.spoof_index,
        "matches_config": inferred_spoof_index == detector.spoof_index,
        "separation_margin": round(separation, 4),
    }


def format_comparison_table(entries: List[Dict]) -> str:
    """Format benchmark comparison entries as a readable Markdown table."""
    lines = [
        "| Model | Size (MB) | Window | Accuracy | Precision | Recall | F1 | EER | Latency/win | Skipped |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for e in entries:
        m = e["metrics"]
        d = e["dataset"]
        lines.append(
            f"| {e['name']} | {e.get('model_size_mb', '-')}"
            f" | {e.get('window_samples', '-')}"
            f" | {m['accuracy']:.2%} | {m['precision']:.2%} | {m['recall']:.2%}"
            f" | {m['f1_score']:.2%} | {m['eer']:.2%}"
            f" | {m.get('avg_latency_ms', 0.0):.1f} ms"
            f" | {d.get('no_speech_skipped', 0)} |"
        )
    return "\n".join(lines)


def compare_models(
    model_specs: List[Tuple[str, str, Optional[str]]],
    real_dir: str,
    fake_dir: str,
    output_dir: str = str(DEFAULT_EVAL_DIR),
    use_vad: bool = True,
    vad_model_path: Optional[str] = None,
    plot: bool = True,
) -> Dict:
    """
    Evaluate multiple models on the same dataset and save comparison JSON + PNG.
    Each spec is (display_name, model_path, preset_or_None).
    """
    entries: List[Dict] = []
    for name, path, preset in model_specs:
        print(f"\n🚀 Benchmarking {name} ({path}, preset={preset})...")
        kwargs = {"use_vad": use_vad}
        if vad_model_path:
            kwargs["vad_model_path"] = vad_model_path
        detector = (
            VoiceShieldDetector.from_preset(preset, path, **kwargs)
            if preset
            else VoiceShieldDetector(path, **kwargs)
        )
        res = evaluate_dataset(detector, real_dir, fake_dir, output_dir=output_dir)
        if not res:
            print(f"⚠️ Skipping {name} (insufficient scored files).")
            continue
        res["name"] = name
        entries.append(res)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    summary = {
        "timestamp": datetime.now().isoformat(),
        "real_dir": real_dir,
        "fake_dir": fake_dir,
        "models": entries,
    }
    json_path = out_dir / f"benchmark_{stamp}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + format_comparison_table(entries) if entries else "\n⚠️ No valid benchmark results.")
    print(f"\n💾 Benchmark JSON saved to: {json_path}")

    if plot and entries:
        png_path = plot_benchmark_comparison(entries, str(out_dir / f"benchmark_{stamp}.png"))
        summary["plot_path"] = png_path
        print(f"📊 Comparison chart saved to: {png_path}")

    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Benchmark Voice Shield detectors side-by-side")
    parser.add_argument("real_dir", help="Directory with real/bonafide clips")
    parser.add_argument("fake_dir", help="Directory with fake/spoof clips")
    parser.add_argument("--aasist-l", default=None, help="Path to aasist-l.onnx")
    parser.add_argument("--dhwani", default=None, help="Path to Dhwani best_model.onnx")
    parser.add_argument("--verify-class-order", action="store_true", help="Only run logit class-order check")
    parser.add_argument("--no-vad", action="store_true")
    parser.add_argument("--vad-model", default=None, help="Path to silero_vad.onnx")
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--output-dir", default=str(DEFAULT_EVAL_DIR))
    args = parser.parse_args()

    specs: List[Tuple[str, str, Optional[str]]] = []
    if args.aasist_l:
        specs.append(("AASIST-L", args.aasist_l, "aasist-l"))
    if args.dhwani:
        specs.append(("Dhwani", args.dhwani, "dhwani"))

    if not specs:
        print("Provide at least one model: --aasist-l <path> and/or --dhwani <path>")
        sys.exit(1)

    if args.verify_class_order:
        for name, path, preset in specs:
            det = VoiceShieldDetector.from_preset(
                preset, path, use_vad=not args.no_vad, vad_model_path=args.vad_model
            )
            check = verify_class_order(det, args.real_dir, args.fake_dir)
            print(f"\n🔎 Class-Order Check [{name}]:\n{json.dumps(check, indent=2)}")
    else:
        compare_models(
            specs,
            args.real_dir,
            args.fake_dir,
            output_dir=args.output_dir,
            use_vad=not args.no_vad,
            vad_model_path=args.vad_model,
            plot=not args.no_plot,
        )
