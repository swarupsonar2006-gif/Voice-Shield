"""
Voice Shield — ONNX Model Inference Engine
Loads pretrained models and runs deepfake detection on audio chunks.
"""

import time
import numpy as np
import onnxruntime as ort
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from preprocess import (
    load_audio, sliding_window, normalize, pad_or_trim,
    WINDOW_SAMPLES, HOP_SAMPLES, SAMPLE_RATE
)
from vad import SileroVAD, DEFAULT_VAD_MODEL_PATH


# Known model input/output conventions (always verify spoof_index empirically!)
MODEL_PRESETS: Dict[str, Dict] = {
    "dhwani": {
        "window_samples": 48000,   # 3.0s at 16 kHz
        "hop_samples": 16000,      # 1.0s hop
        "spoof_index": 1,          # Verify in Colab with benchmark.py --verify-class-order
        "apply_zscore": True,      # Wav2Vec2 XLS-R front-end expects Z-score normalization
        "pad_mode": "zero",
    },
    "aasist-l": {
        "window_samples": 64600,   # ~4.04s at 16 kHz (official clovaai/aasist window)
        "hop_samples": 16000,      # 1.0s hop
        "spoof_index": 0,          # clovaai/aasist: index 0 = spoof, index 1 = bonafide
        "apply_zscore": False,     # CRITICAL: SincConv expects raw [-1, 1] PCM (Z-score inverts!)
        "pad_mode": "repeat",      # Official clovaai/aasist cyclic tile-repeat padding
    },
}


class VoiceShieldDetector:
    """
    Core deepfake detection engine using ONNX models.
    
    Usage:
        detector = VoiceShieldDetector("models/pretrained/best_model.onnx")
        result = detector.analyze_file("suspicious_call.wav")
        print(result)
        # {'is_fake': True, 'confidence': 0.87, 'window_scores': [...]}
    """
    
    def __init__(
        self,
        model_path: str,
        threshold: float = 0.5,
        decision_strategy: str = "average",
        vad: Optional[SileroVAD] = None,
        vad_model_path: Optional[str] = None,
        vad_threshold: float = 0.5,
        min_speech_ratio: float = 0.15,
        use_vad: bool = True,
        window_samples: Optional[int] = None,
        hop_samples: Optional[int] = None,
        spoof_index: int = 1,
        apply_zscore: bool = True,
        pad_mode: str = "zero",
    ):
        """
        Args:
            model_path: Path to .onnx model file
            threshold: Score above which audio is classified as fake
            decision_strategy: How to combine window scores
                - "average": Mean of all window scores
                - "max": Highest single window score (catches short fakes)
                - "majority": Fraction of windows above threshold
            vad: Optional pre-initialized SileroVAD instance
            vad_model_path: Explicit path to silero_vad.onnx (auto-loaded if default exists)
            vad_threshold: Per-frame speech probability threshold for VAD
            min_speech_ratio: Minimum fraction of speech frames per window to score
            use_vad: Enable/disable Silero VAD gating
            window_samples: Fixed input length (auto-detected from ONNX shape if None)
            hop_samples: Step between sliding windows (default HOP_SAMPLES = 16000)
            spoof_index: Logit index for spoof/fake class (1 for Dhwani, 0 for AASIST-L)
            apply_zscore: Apply Z-score normalization before detector (False for AASIST-L!)
            pad_mode: "zero" or "repeat" when audio is shorter than window_samples
        """
        if spoof_index not in (0, 1):
            raise ValueError(f"spoof_index must be 0 or 1 (got {spoof_index})")
        if pad_mode not in ("zero", "repeat"):
            raise ValueError(f"pad_mode must be 'zero' or 'repeat' (got {pad_mode})")

        self.model_path = Path(model_path)
        self.threshold = threshold
        self.decision_strategy = decision_strategy
        self.spoof_index = int(spoof_index)
        self.apply_zscore = bool(apply_zscore)
        self.pad_mode = pad_mode
        
        # Load ONNX model
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}\n"
                f"Download it first — see ml/scripts/download_model.py"
            )
        
        self.session = ort.InferenceSession(
            str(self.model_path),
            providers=['CPUExecutionProvider']
        )
        
        # Inspect model input/output
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape
        self.output_name = self.session.get_outputs()[0].name

        # Auto-detect fixed window size from ONNX input shape when not explicitly set
        if window_samples is not None:
            self.window_samples = int(window_samples)
        elif (
            len(self.input_shape) >= 2
            and isinstance(self.input_shape[1], int)
            and self.input_shape[1] > 0
        ):
            self.window_samples = int(self.input_shape[1])
        else:
            self.window_samples = WINDOW_SAMPLES

        self.hop_samples = int(hop_samples) if hop_samples is not None else HOP_SAMPLES
        self.model_size_mb = round(self.model_path.stat().st_size / (1024 * 1024), 3)

        # Initialize optional Silero VAD gatekeeper
        self.vad: Optional[SileroVAD] = None
        if vad is not None:
            self.vad = vad
        elif use_vad:
            resolved_vad = Path(vad_model_path) if vad_model_path else DEFAULT_VAD_MODEL_PATH
            if vad_model_path is not None or resolved_vad.exists():
                self.vad = SileroVAD(
                    model_path=resolved_vad,
                    threshold=vad_threshold,
                    min_speech_ratio=min_speech_ratio,
                )
            else:
                print(
                    "ℹ️  Silero VAD model not found; running without silence gating. "
                    "Download via: python ml/scripts/download_model.py --model silero"
                )
        
        print(f"✅ Model loaded: {self.model_path.name} ({self.model_size_mb} MB)")
        print(f"   Input:  {self.input_name} → {self.input_shape} (window={self.window_samples})")
        print(f"   Output: {self.output_name} (spoof_index={self.spoof_index}, zscore={self.apply_zscore}, pad={self.pad_mode})")
        print(f"   VAD:    {'enabled' if self.vad is not None else 'disabled'}")

    @classmethod
    def from_preset(cls, preset_name: str, model_path: str, **overrides) -> "VoiceShieldDetector":
        """Instantiate detector with a known model preset ('dhwani' or 'aasist-l')."""
        key = preset_name.lower()
        if key not in MODEL_PRESETS:
            raise ValueError(
                f"Unknown preset '{preset_name}'. Choose from: {list(MODEL_PRESETS.keys())}"
            )
        cfg = dict(MODEL_PRESETS[key])
        cfg.update(overrides)
        return cls(model_path=model_path, **cfg)
    
    def _softmax(self, logits: np.ndarray) -> np.ndarray:
        """Convert raw logits to probabilities."""
        exp = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        return exp / np.sum(exp, axis=1, keepdims=True)
    
    def _prepare_chunk(self, raw_chunk: np.ndarray) -> np.ndarray:
        """Optionally apply Z-score normalization and reshape to (1, window_samples)."""
        chunk = normalize(raw_chunk) if self.apply_zscore else raw_chunk.astype(np.float32)
        return chunk.reshape(1, -1)

    def predict_logits(self, chunk: np.ndarray) -> np.ndarray:
        """Run inference on a single prepared chunk and return raw (1, 2) logits."""
        logits = self.session.run(None, {self.input_name: chunk})[0]
        return np.asarray(logits, dtype=np.float32)

    def predict_chunk(self, chunk: np.ndarray) -> float:
        """
        Run inference on a single prepared audio chunk.
        
        Args:
            chunk: Audio array shaped (1, window_samples)
        
        Returns:
            Probability of the audio being fake/spoof (0.0 to 1.0)
        """
        logits = self.predict_logits(chunk)
        probs = self._softmax(logits)
        return float(probs[0][self.spoof_index])
    
    def predict_chunks(self, chunks: List[np.ndarray]) -> List[float]:
        """Run inference on multiple chunks and return per-window scores."""
        return [self.predict_chunk(chunk) for chunk in chunks]
    
    def combine_scores(self, scores: List[float]) -> Tuple[bool, float]:
        """
        Combine per-window scores into a final decision.
        
        Returns:
            (is_fake, confidence_score)
        """
        if not scores:
            return False, 0.0
        
        if self.decision_strategy == "average":
            final_score = float(np.mean(scores))
        elif self.decision_strategy == "max":
            final_score = float(np.max(scores))
        elif self.decision_strategy == "majority":
            above_threshold = sum(1 for s in scores if s > self.threshold)
            final_score = above_threshold / len(scores)
        else:
            raise ValueError(f"Unknown strategy: {self.decision_strategy}")
        
        is_fake = final_score > self.threshold
        return is_fake, final_score
    
    def analyze_file(self, file_path: str) -> Dict:
        """
        Full analysis pipeline for an audio file.
        When Silero VAD is enabled, silence/non-speech windows are skipped
        before Z-score normalization and deepfake inference.
        """
        audio = load_audio(file_path)
        duration = len(audio) / SAMPLE_RATE

        raw_chunks = sliding_window(
            audio,
            self.window_samples,
            self.hop_samples,
            do_normalize=False,
            pad_mode=self.pad_mode,
        )

        window_scores: List[Optional[float]] = []
        scored_values: List[float] = []
        speech_ratios: Optional[List[float]] = [] if self.vad is not None else None
        latencies_ms: List[float] = []
        skipped_windows = 0

        for raw_chunk in raw_chunks:
            if self.vad is not None:
                vad_res = self.vad.analyze_chunk(raw_chunk, reset=True)
                speech_ratios.append(vad_res["speech_ratio"])
                if not vad_res["has_speech"]:
                    window_scores.append(None)
                    skipped_windows += 1
                    continue

            chunk = self._prepare_chunk(raw_chunk)
            t0 = time.perf_counter()
            score = self.predict_chunk(chunk)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            scored_values.append(score)
            window_scores.append(round(score, 4))

        if not scored_values:
            is_fake, confidence, status = False, 0.0, "no_speech"
            avg_latency_ms = 0.0
        else:
            is_fake, confidence = self.combine_scores(scored_values)
            status = "analyzed"
            avg_latency_ms = round(float(np.mean(latencies_ms)), 2)

        return {
            'file': file_path,
            'duration_seconds': round(duration, 2),
            'status': status,
            'is_fake': is_fake,
            'confidence': round(confidence, 4),
            'num_windows': len(raw_chunks),
            'scored_windows': len(scored_values),
            'skipped_windows': skipped_windows,
            'window_scores': window_scores,
            'speech_ratios': speech_ratios,
            'vad_enabled': self.vad is not None,
            'avg_latency_ms': avg_latency_ms,
            'window_samples': self.window_samples,
            'hop_samples': self.hop_samples,
            'spoof_index': self.spoof_index,
            'apply_zscore': self.apply_zscore,
            'pad_mode': self.pad_mode,
            'strategy': self.decision_strategy,
            'threshold': self.threshold
        }
    
    def analyze_stream(self, audio_chunk: np.ndarray) -> Dict:
        """
        Analyze a single chunk from a real-time audio stream.
        Used by the API for WebSocket-based live detection.
        
        Args:
            audio_chunk: Raw audio samples in [-1, 1]
        
        Returns:
            Dict with status ('analyzed' | 'no_speech'), skipped, is_fake, confidence, score
        """
        raw_chunk = pad_or_trim(audio_chunk, self.window_samples, mode=self.pad_mode)
        speech_ratio: Optional[float] = None

        if self.vad is not None:
            vad_res = self.vad.analyze_chunk(raw_chunk, reset=True)
            speech_ratio = vad_res["speech_ratio"]
            if not vad_res["has_speech"]:
                return {
                    'status': 'no_speech',
                    'skipped': True,
                    'speech_detected': False,
                    'speech_ratio': speech_ratio,
                    'is_fake': False,
                    'confidence': 0.0,
                    'score': 0.0,
                }

        chunk = self._prepare_chunk(raw_chunk)
        score = self.predict_chunk(chunk)
        return {
            'status': 'analyzed',
            'skipped': False,
            'speech_detected': True,
            'speech_ratio': speech_ratio,
            'is_fake': score > self.threshold,
            'confidence': round(score, 4),
            'score': round(score, 4)
        }


# ─── CLI Usage ───────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python inference.py <model.onnx> <audio_file>")
        print("Example: python inference.py ml/models/pretrained/best_model.onnx test.wav")
        sys.exit(1)
    
    model_path = sys.argv[1]
    audio_path = sys.argv[2]
    
    detector = VoiceShieldDetector(model_path, threshold=0.5, decision_strategy="average")
    result = detector.analyze_file(audio_path)
    
    print("\n" + "=" * 50)
    print(f"🎤 File: {result['file']}")
    print(f"⏱️  Duration: {result['duration_seconds']}s")
    print(f"🔢 Windows analyzed: {result['num_windows']}")
    print(f"📊 Per-window scores: {result['window_scores']}")
    print(f"🎯 Final score: {result['confidence']}")
    print(f"{'🚨 FAKE DETECTED' if result['is_fake'] else '✅ REAL VOICE'}")
    print("=" * 50)
