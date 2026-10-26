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
        decision_strategy: str = "average"
    ):
        """
        Args:
            model_path: Path to .onnx model file
            threshold: Score above which audio is classified as fake
            decision_strategy: How to combine window scores
                - "average": Mean of all window scores
                - "max": Highest single window score (catches short fakes)
                - "majority": Fraction of windows above threshold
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
        
        print(f"✅ Model loaded: {self.model_path.name}")
        print(f"   Input:  {self.input_name} → {self.input_shape}")
        print(f"   Output: {self.output_name}")
    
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
        
        Returns:
            {
                'file': str,
                'duration_seconds': float,
                'is_fake': bool,
                'confidence': float,
                'num_windows': int,
                'window_scores': List[float],
                'strategy': str,
                'threshold': float
            }
        """
        audio = load_audio(file_path)
        duration = len(audio) / SAMPLE_RATE
        
        chunks = sliding_window(audio, WINDOW_SAMPLES, HOP_SAMPLES)
        # Reshape each chunk for ONNX
        chunks = [c.reshape(1, -1) for c in chunks]
        
        scores = self.predict_chunks(chunks)
        is_fake, confidence = self.combine_scores(scores)
        
        return {
            'file': file_path,
            'duration_seconds': round(duration, 2),
            'is_fake': is_fake,
            'confidence': round(confidence, 4),
            'num_windows': len(chunks),
            'window_scores': [round(s, 4) for s in scores],
            'strategy': self.decision_strategy,
            'threshold': self.threshold
        }
    
    def analyze_stream(self, audio_chunk: np.ndarray) -> Dict:
        """
        Analyze a single chunk from a real-time audio stream.
        Used by the API for WebSocket-based live detection.
        
        Args:
            audio_chunk: Raw audio samples (will be padded/trimmed to 3s)
        
        Returns:
            {'is_fake': bool, 'confidence': float, 'score': float}
        """
        chunk = pad_or_trim(audio_chunk, WINDOW_SAMPLES)
        chunk = normalize(chunk)
        chunk = chunk.reshape(1, -1)
        
        score = self.predict_chunk(chunk)
        return {
            'is_fake': score > self.threshold,
            'confidence': round(score, 4),
            'score': round(score, 4)
        }


# ─── CLI Usage ───────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    import json
    
    if len(sys.argv) < 3:
        print("Usage: python inference.py <model.onnx> <audio_file>")
        print("Example: python inference.py ../models/pretrained/best_model.onnx test.wav")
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
