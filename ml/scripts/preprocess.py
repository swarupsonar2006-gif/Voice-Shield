"""
Voice Shield — ML Audio Preprocessing Pipeline
Handles audio loading, resampling, windowing, and normalization.
"""

import shutil
import subprocess
import numpy as np
import librosa
from typing import List, Tuple, Optional


# ─── Constants ───────────────────────────────────────────────────────
SAMPLE_RATE = 16000          # 16kHz — standard for speech models
WINDOW_DURATION = 3.0        # seconds per analysis window
WINDOW_SAMPLES = int(SAMPLE_RATE * WINDOW_DURATION)  # 48000
HOP_DURATION = 1.0           # seconds between window starts (2s overlap)
HOP_SAMPLES = int(SAMPLE_RATE * HOP_DURATION)        # 16000
AUDIO_EXTENSIONS = {
    ".wav", ".mp3", ".flac", ".ogg", ".m4a", ".mp4", ".3gp", ".opus", ".aac", ".webm"
}


def find_ffmpeg() -> Optional[str]:
    """Return ffmpeg executable path from PATH or imageio-ffmpeg, if available."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _load_with_pyav(file_path: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Decode compressed audio containers (.mp4/.3gp/.m4a/.aac/.opus) via PyAV."""
    import av

    resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=sr)
    chunks: List[np.ndarray] = []
    with av.open(file_path) as container:
        if not container.streams.audio:
            raise ValueError(f"No audio stream found in {file_path}")
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray().reshape(-1))
        for resampled in resampler.resample(None):
            chunks.append(resampled.to_ndarray().reshape(-1))
    if not chunks:
        return np.array([], dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32)


def _load_with_ffmpeg(file_path: str, ffmpeg_exe: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Decode any audio container via ffmpeg to raw 16 kHz mono float32 PCM."""
    proc = subprocess.run(
        [
            ffmpeg_exe, "-v", "error", "-i", file_path,
            "-f", "f32le", "-acodec", "pcm_f32le",
            "-ac", "1", "-ar", str(sr), "pipe:1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="ignore").strip()
        raise RuntimeError(f"ffmpeg failed decoding '{file_path}': {err}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def load_audio(file_path: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Load and resample an audio file to mono at the target sample rate.
    Uses librosa/soundfile first, then falls back to PyAV or ffmpeg for
    WhatsApp/mobile containers (.mp4, .3gp, .m4a, .aac, .opus, .webm).
    """
    try:
        audio, _ = librosa.load(file_path, sr=sr, mono=True)
        return audio.astype(np.float32)
    except Exception as first_err:
        try:
            return _load_with_pyav(file_path, sr=sr)
        except ImportError:
            pass
        ffmpeg_exe = find_ffmpeg()
        if ffmpeg_exe:
            return _load_with_ffmpeg(file_path, ffmpeg_exe, sr=sr)
        raise RuntimeError(
            f"Cannot decode '{file_path}' ({first_err}). "
            "Install PyAV (`pip install av`) or imageio-ffmpeg (`pip install imageio-ffmpeg`) "
            "or system FFmpeg to read WhatsApp .mp4/.3gp/.m4a/.opus audio."
        ) from first_err


def normalize(audio: np.ndarray) -> np.ndarray:
    """
    Zero-mean, unit-variance normalization.
    This is what most speech models expect.
    """
    mean = np.mean(audio)
    std = np.sqrt(np.var(audio) + 1e-7)  # epsilon to avoid div-by-zero
    return ((audio - mean) / std).astype(np.float32)


def pad_or_trim(
    audio: np.ndarray,
    target_length: int = WINDOW_SAMPLES,
    mode: str = "zero"
) -> np.ndarray:
    """
    Pad or trim audio to exactly target_length samples.

    Args:
        audio: 1D audio signal
        target_length: Output sample count
        mode: "zero" (zero-pad) or "repeat" (cyclic tile-repeat, used by AASIST)
    """
    if mode not in ("zero", "repeat"):
        raise ValueError(f"Unsupported pad mode: {mode} (expected 'zero' or 'repeat')")
    if len(audio) >= target_length:
        return audio[:target_length]
    if mode == "repeat" and len(audio) > 0:
        reps = int(np.ceil(target_length / len(audio)))
        return np.tile(audio, reps)[:target_length]
    return np.pad(audio, (0, target_length - len(audio)), mode='constant')


def sliding_window(
    audio: np.ndarray,
    window_size: int = WINDOW_SAMPLES,
    hop_size: int = HOP_SAMPLES,
    do_normalize: bool = True,
    pad_mode: str = "zero"
) -> List[np.ndarray]:
    """
    Split audio into overlapping windows for batch inference.
    
    Args:
        audio: Full audio signal
        window_size: Samples per window (default 48000 = 3s)
        hop_size: Samples between window starts (default 16000 = 1s)
        do_normalize: Apply Z-score normalization per window (set False before VAD)
        pad_mode: "zero" or "repeat" when audio is shorter than window_size
    
    Returns:
        List of audio chunks, each shaped (window_size,)
    """
    # Pad if audio is shorter than one window
    if len(audio) < window_size:
        audio = pad_or_trim(audio, window_size, mode=pad_mode)
    
    chunks = []
    for start in range(0, len(audio) - window_size + 1, hop_size):
        chunk = audio[start:start + window_size]
        if do_normalize:
            chunk = normalize(chunk)
        chunks.append(chunk)
    
    return chunks


def extract_mel_spectrogram(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_mels: int = 80,
    n_fft: int = 1024,
    hop_length: int = 256
) -> np.ndarray:
    """
    Extract log-mel spectrogram features (useful for CNN-based models).
    
    Returns:
        2D array of shape (n_mels, time_steps)
    """
    mel = librosa.feature.melspectrogram(
        y=audio, sr=sr, n_mels=n_mels,
        n_fft=n_fft, hop_length=hop_length
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    return log_mel.astype(np.float32)


def extract_mfcc(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_mfcc: int = 40
) -> np.ndarray:
    """
    Extract MFCC features (useful for traditional ML approaches).
    
    Returns:
        2D array of shape (n_mfcc, time_steps)
    """
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    return mfcc.astype(np.float32)


# ─── Convenience ─────────────────────────────────────────────────────
def preprocess_for_inference(
    file_path: str,
    window_size: int = WINDOW_SAMPLES,
    hop_size: int = HOP_SAMPLES
) -> List[np.ndarray]:
    """
    Full pipeline: load → sliding window → normalize → ready for model.
    
    Returns:
        List of normalized chunks shaped (1, window_size) for ONNX inference
    """
    audio = load_audio(file_path)
    chunks = sliding_window(audio, window_size, hop_size)
    # Reshape for ONNX: (batch=1, samples)
    return [chunk.reshape(1, -1) for chunk in chunks]


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        path = sys.argv[1]
        audio = load_audio(path)
        print(f"Loaded: {path}")
        print(f"  Duration: {len(audio)/SAMPLE_RATE:.2f}s")
        print(f"  Samples:  {len(audio)}")
        chunks = sliding_window(audio)
        print(f"  Windows:  {len(chunks)} (3s each, 1s hop)")
    else:
        print("Usage: python preprocess.py <audio_file>")
