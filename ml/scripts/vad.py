"""
Voice Shield — Silero VAD Gatekeeper
Filters out silence, dial tones, and non-speech before running deepfake inference.

Silero VAD v5/v6 ONNX contract (16 kHz mono):
  - Frame size: 512 samples (32 ms)
  - Rolling context: 64 samples from previous frame prepended -> input shape (1, 576)
  - LSTM state: float32 shape (2, 1, 128)
  - Sample rate: int64 scalar or shape (1,) -> 16000
  - Outputs: (speech_prob [1, 1], new_state [2, 1, 128])

IMPORTANT: Pass raw waveform audio in [-1.0, 1.0] to Silero VAD — do NOT Z-score
normalize before VAD, because Z-scoring silence amplifies background hiss.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


SAMPLE_RATE = 16000
FRAME_SAMPLES = 512          # 32 ms at 16 kHz
CONTEXT_SAMPLES = 64         # Rolling context required by Silero VAD v5/v6
STATE_SHAPE = (2, 1, 128)    # (layers, batch=1, hidden_dim)
DEFAULT_VAD_MODEL_PATH = (
    Path(__file__).resolve().parents[1] / "models" / "pretrained" / "silero_vad.onnx"
)


class SileroVAD:
    """Lightweight ONNX wrapper around Silero VAD v5/v6 for 16 kHz speech gating."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_VAD_MODEL_PATH,
        threshold: float = 0.5,
        min_speech_ratio: float = 0.15,
        sample_rate: int = SAMPLE_RATE,
        session: Optional[Any] = None,
    ):
        """
        Args:
            model_path: Path to silero_vad.onnx (ignored if session is injected).
            threshold: Per-frame probability >= threshold counts as speech.
            min_speech_ratio: Minimum fraction of speech frames to accept a chunk.
            sample_rate: Input sample rate (must be 16000 Hz).
            session: Optional pre-created ONNX-like session (useful for tests).
        """
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"SileroVAD only supports {SAMPLE_RATE} Hz audio (got {sample_rate})")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be between 0.0 and 1.0 (got {threshold})")
        if not 0.0 <= min_speech_ratio <= 1.0:
            raise ValueError(
                f"min_speech_ratio must be between 0.0 and 1.0 (got {min_speech_ratio})"
            )

        self.model_path = Path(model_path)
        self.threshold = float(threshold)
        self.min_speech_ratio = float(min_speech_ratio)
        self.sample_rate = int(sample_rate)

        if session is not None:
            self.session = session
        else:
            if not self.model_path.exists():
                raise FileNotFoundError(
                    f"Silero VAD model not found: {self.model_path}\n"
                    f"Download it first: python ml/scripts/download_model.py --model silero"
                )
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.inter_op_num_threads = 1
            options.intra_op_num_threads = 1
            self.session = ort.InferenceSession(
                str(self.model_path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )

        self._sr_input = self._build_sr_tensor()
        self._state = np.zeros(STATE_SHAPE, dtype=np.float32)
        self._context = np.zeros((1, CONTEXT_SAMPLES), dtype=np.float32)

    def _build_sr_tensor(self) -> np.ndarray:
        """Match the ONNX model's expected sr tensor rank (scalar vs [1])."""
        try:
            for inp in self.session.get_inputs():
                if inp.name == "sr":
                    if inp.shape == [] or inp.shape is None:
                        return np.array(self.sample_rate, dtype=np.int64)
                    return np.array([self.sample_rate], dtype=np.int64)
        except AttributeError:
            pass
        return np.array([self.sample_rate], dtype=np.int64)

    def reset_states(self) -> None:
        """Clear LSTM recurrent state and rolling context buffer."""
        self._state = np.zeros(STATE_SHAPE, dtype=np.float32)
        self._context = np.zeros((1, CONTEXT_SAMPLES), dtype=np.float32)

    def frame_probability(self, frame: np.ndarray) -> float:
        """
        Compute speech probability for one frame (up to 512 samples, raw [-1, 1]).
        Shorter trailing frames are zero-padded to FRAME_SAMPLES.
        """
        arr = np.asarray(frame, dtype=np.float32).reshape(-1)
        if arr.size > FRAME_SAMPLES:
            raise ValueError(
                f"Frame length {arr.size} exceeds maximum {FRAME_SAMPLES} samples"
            )
        if arr.size < FRAME_SAMPLES:
            arr = np.pad(arr, (0, FRAME_SAMPLES - arr.size), mode="constant")

        arr = np.clip(arr, -1.0, 1.0)
        chunk_2d = arr.reshape(1, FRAME_SAMPLES)
        model_input = np.concatenate([self._context, chunk_2d], axis=1).astype(np.float32)

        out_prob, new_state = self.session.run(
            None,
            {
                "input": model_input,
                "state": self._state,
                "sr": self._sr_input,
            },
        )
        self._state = np.asarray(new_state, dtype=np.float32)
        self._context = model_input[:, -CONTEXT_SAMPLES:]
        return float(np.asarray(out_prob).item())

    def analyze_chunk(self, audio: np.ndarray, reset: bool = True) -> Dict[str, Any]:
        """
        Run frame-by-frame Silero VAD across an arbitrary-length raw audio array.

        Args:
            audio: Raw mono waveform in [-1.0, 1.0] at 16 kHz.
            reset: Reset LSTM state and context before analyzing this chunk.
        """
        if reset:
            self.reset_states()

        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return {
                "has_speech": False,
                "speech_ratio": 0.0,
                "speech_frames": 0,
                "total_frames": 0,
                "max_prob": 0.0,
                "mean_prob": 0.0,
                "frame_probs": [],
            }

        probs: List[float] = []
        for start in range(0, arr.size, FRAME_SAMPLES):
            frame = arr[start : start + FRAME_SAMPLES]
            probs.append(self.frame_probability(frame))

        speech_frames = sum(1 for p in probs if p >= self.threshold)
        total_frames = len(probs)
        speech_ratio = speech_frames / total_frames

        return {
            "has_speech": speech_ratio >= self.min_speech_ratio,
            "speech_ratio": round(speech_ratio, 4),
            "speech_frames": speech_frames,
            "total_frames": total_frames,
            "max_prob": round(max(probs), 4),
            "mean_prob": round(float(np.mean(probs)), 4),
            "frame_probs": [round(p, 4) for p in probs],
        }

    def has_speech(self, audio: np.ndarray, reset: bool = True) -> bool:
        """Return True if at least min_speech_ratio of frames contain speech."""
        return bool(self.analyze_chunk(audio, reset=reset)["has_speech"])

    def get_speech_segments(
        self,
        audio: np.ndarray,
        min_speech_ms: int = 250,
        min_silence_ms: int = 100,
    ) -> List[Tuple[int, int]]:
        """
        Return merged (start_sample, end_sample) speech segments for raw 16 kHz audio.
        """
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return []

        result = self.analyze_chunk(arr, reset=True)
        flags = [p >= self.threshold for p in result["frame_probs"]]

        min_speech_samples = int(self.sample_rate * min_speech_ms / 1000)
        min_silence_samples = int(self.sample_rate * min_silence_ms / 1000)

        # Collect raw speech spans
        raw_segments: List[Tuple[int, int]] = []
        start_idx: Optional[int] = None
        for idx, is_speech in enumerate(flags):
            if is_speech and start_idx is None:
                start_idx = idx
            elif not is_speech and start_idx is not None:
                raw_segments.append(
                    (start_idx * FRAME_SAMPLES, min(idx * FRAME_SAMPLES, arr.size))
                )
                start_idx = None
        if start_idx is not None:
            raw_segments.append((start_idx * FRAME_SAMPLES, arr.size))

        if not raw_segments:
            return []

        # Merge segments separated by brief pauses
        merged: List[Tuple[int, int]] = [raw_segments[0]]
        for seg_start, seg_end in raw_segments[1:]:
            prev_start, prev_end = merged[-1]
            if seg_start - prev_end < min_silence_samples:
                merged[-1] = (prev_start, seg_end)
            else:
                merged.append((seg_start, seg_end))

        # Drop short noise bursts
        return [
            (seg_start, seg_end)
            for seg_start, seg_end in merged
            if (seg_end - seg_start) >= min_speech_samples
        ]


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python vad.py <audio_file> [silero_vad.onnx]")
        sys.exit(1)

    audio_path = sys.argv[1]
    model_path = sys.argv[2] if len(sys.argv) > 2 else str(DEFAULT_VAD_MODEL_PATH)

    from preprocess import load_audio

    audio = load_audio(audio_path, sr=SAMPLE_RATE)
    vad = SileroVAD(model_path=model_path)
    summary = vad.analyze_chunk(audio)
    segments = vad.get_speech_segments(audio)

    print(f"Audio: {audio_path} ({len(audio) / SAMPLE_RATE:.2f}s)")
    print(f"  has_speech:   {summary['has_speech']}")
    print(f"  speech_ratio: {summary['speech_ratio']:.2%}")
    print(f"  frames:       {summary['speech_frames']}/{summary['total_frames']}")
    print(f"  max_prob:     {summary['max_prob']:.4f}")
    print(f"  segments:     {[(round(s / SAMPLE_RATE, 2), round(e / SAMPLE_RATE, 2)) for s, e in segments]}")
