"""
Voice Shield — ONNX Model Inference Engine
Loads pretrained models and runs deepfake detection on audio chunks.
"""

import numpy as np
import onnxruntime as ort
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from preprocess import (
    load_audio, sliding_window, normalize, pad_or_trim,
    WINDOW_SAMPLES, HOP_SAMPLES, SAMPLE_RATE
)
from vad import SileroVAD, DEFAULT_VAD_MODEL_PATH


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
        """
        self.model_path = Path(model_path)
        self.threshold = threshold
        self.decision_strategy = decision_strategy
        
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
        
        print(f"✅ Model loaded: {self.model_path.name}")
        print(f"   Input:  {self.input_name} → {self.input_shape}")
        print(f"   Output: {self.output_name}")
        print(f"   VAD:    {'enabled' if self.vad is not None else 'disabled'}")
    
    def _softmax(self, logits: np.ndarray) -> np.ndarray:
        """Convert raw logits to probabilities."""
        exp = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        return exp / np.sum(exp, axis=1, keepdims=True)
    
    def predict_chunk(self, chunk: np.ndarray) -> float:
        """
        Run inference on a single 3-second audio chunk.
        
        Args:
            chunk: Normalized audio array, shape (1, 48000)
        
        Returns:
            Probability of the audio being fake (0.0 to 1.0)
        """
        logits = self.session.run(None, {self.input_name: chunk})[0]
        probs = self._softmax(logits)
        # Index 1 = fake/spoof probability (convention from most models)
        return float(probs[0][1])
    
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
            audio, WINDOW_SAMPLES, HOP_SAMPLES, do_normalize=False
        )

        window_scores: List[Optional[float]] = []
        scored_values: List[float] = []
        speech_ratios: Optional[List[float]] = [] if self.vad is not None else None
        skipped_windows = 0

        for raw_chunk in raw_chunks:
            if self.vad is not None:
                vad_res = self.vad.analyze_chunk(raw_chunk, reset=True)
                speech_ratios.append(vad_res["speech_ratio"])
                if not vad_res["has_speech"]:
                    window_scores.append(None)
                    skipped_windows += 1
                    continue

            chunk = normalize(raw_chunk).reshape(1, -1)
            score = self.predict_chunk(chunk)
            scored_values.append(score)
            window_scores.append(round(score, 4))

        if not scored_values:
            is_fake, confidence, status = False, 0.0, "no_speech"
        else:
            is_fake, confidence = self.combine_scores(scored_values)
            status = "analyzed"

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
            'strategy': self.decision_strategy,
            'threshold': self.threshold
        }
    
    def analyze_stream(self, audio_chunk: np.ndarray) -> Dict:
        """
        Analyze a single chunk from a real-time audio stream.
        Used by the API for WebSocket-based live detection.
        
        Args:
            audio_chunk: Raw audio samples in [-1, 1] (padded/trimmed to 3s)
        
        Returns:
            Dict with status ('analyzed' | 'no_speech'), skipped, is_fake, confidence, score
        """
        raw_chunk = pad_or_trim(audio_chunk, WINDOW_SAMPLES)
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

        chunk = normalize(raw_chunk).reshape(1, -1)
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
