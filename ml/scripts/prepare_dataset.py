"""
Voice Shield — Free Dataset Audit & Telephony/Codec Degradation Helper
Inspects real/fake folders for balance and audio quality, and creates
telephony-compressed copies (ffmpeg Opus/MP3 if available, otherwise a
pure-Python 8 kHz PSTN bandpass + G.711 mu-law simulation).
"""

import glob
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import soundfile as sf
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import SAMPLE_RATE, load_audio


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REAL_DIR = REPO_ROOT / "ml" / "data" / "real"
DEFAULT_FAKE_DIR = REPO_ROOT / "ml" / "data" / "fake"
DEFAULT_OUT_DIR = REPO_ROOT / "ml" / "data" / "processed" / "compressed"
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


def _list_audio(directory: Path) -> List[Path]:
    files: List[Path] = []
    if not directory.exists():
        return files
    for ext in AUDIO_EXTENSIONS:
        files.extend(Path(p) for p in glob.glob(str(directory / f"*{ext}")))
    return sorted(files)


def inspect_folder(directory: Path) -> Dict:
    """Summarize audio count, durations, sample rates, and problems in a folder."""
    files = _list_audio(directory)
    durations: List[float] = []
    sample_rates: Dict[str, int] = {}
    too_short: List[str] = []
    corrupt: List[str] = []

    for f in files:
        try:
            info = sf.info(str(f))
            dur = float(info.duration)
            sr_key = str(info.samplerate)
            sample_rates[sr_key] = sample_rates.get(sr_key, 0) + 1
            durations.append(dur)
            if dur < 0.5:
                too_short.append(f.name)
        except Exception:
            try:
                y = load_audio(str(f), sr=SAMPLE_RATE)
                dur = len(y) / SAMPLE_RATE
                durations.append(dur)
                sample_rates["resampled_16000"] = sample_rates.get("resampled_16000", 0) + 1
                if dur < 0.5:
                    too_short.append(f.name)
            except Exception as e:
                corrupt.append(f"{f.name}: {e}")

    return {
        "directory": str(directory),
        "count": len(files),
        "total_duration_s": round(sum(durations), 2),
        "min_duration_s": round(min(durations), 2) if durations else 0.0,
        "avg_duration_s": round(float(np.mean(durations)), 2) if durations else 0.0,
        "max_duration_s": round(max(durations), 2) if durations else 0.0,
        "sample_rates": sample_rates,
        "too_short_under_0_5s": too_short,
        "corrupt": corrupt,
    }


def dataset_summary(real_dir: Path = DEFAULT_REAL_DIR, fake_dir: Path = DEFAULT_FAKE_DIR) -> Dict:
    real_stats = inspect_folder(real_dir)
    fake_stats = inspect_folder(fake_dir)
    total = real_stats["count"] + fake_stats["count"]
    ratio = (
        round(min(real_stats["count"], fake_stats["count"]) / max(real_stats["count"], fake_stats["count"]), 3)
        if real_stats["count"] > 0 and fake_stats["count"] > 0
        else 0.0
    )
    return {
        "total_files": total,
        "balance_ratio": ratio,  # 1.0 = perfectly balanced
        "real": real_stats,
        "fake": fake_stats,
    }


def simulate_telephony_codec(audio: np.ndarray, sr: int = SAMPLE_RATE, mu: int = 255) -> np.ndarray:
    """
    Pure-Python telephony degradation (no ffmpeg needed):
      1. 300–3400 Hz Butterworth bandpass (PSTN/mobile voice band)
      2. Downsample 16 kHz -> 8 kHz -> upsample back to 16 kHz
      3. G.711 mu-law 8-bit companding/quantization
    """
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr

    # Bandpass only when sample rate supports 3400 Hz Nyquist cleanly
    if sr > 8000:
        sos = signal.butter(4, [300.0, 3400.0], btype="bandpass", fs=sr, output="sos")
        filtered = signal.sosfiltfilt(sos, arr).astype(np.float32) if arr.size > 30 else arr
        down = signal.resample_poly(filtered, 1, 2).astype(np.float32)
        up = signal.resample_poly(down, 2, 1)[: arr.size].astype(np.float32)
    else:
        up = arr

    clipped = np.clip(up, -1.0, 1.0)
    # mu-law encode -> 8-bit quantize -> decode
    encoded = np.sign(clipped) * np.log1p(mu * np.abs(clipped)) / np.log1p(mu)
    quantized = np.round((encoded + 1.0) * 127.5) / 127.5 - 1.0
    decoded = np.sign(quantized) * (1.0 / mu) * ((1.0 + mu) ** np.abs(quantized) - 1.0)
    return decoded.astype(np.float32)


def compress_folder(
    src_dir: Path,
    dst_dir: Path,
    use_ffmpeg_if_available: bool = True,
) -> Dict:
    """Create compressed/telephony copies for every clip in src_dir."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    files = _list_audio(src_dir)
    ffmpeg = shutil.which("ffmpeg") if use_ffmpeg_if_available else None
    mode = "ffmpeg_opus_24k" if ffmpeg else "python_pstn_mulaw"
    processed = 0
    errors: List[str] = []

    for f in files:
        try:
            if ffmpeg:
                out_path = dst_dir / f"{f.stem}_opus24k.ogg"
                subprocess.run(
                    [
                        ffmpeg, "-y", "-i", str(f),
                        "-ar", str(SAMPLE_RATE), "-ac", "1",
                        "-c:a", "libopus", "-b:a", "24k",
                        str(out_path),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            else:
                y = load_audio(str(f), sr=SAMPLE_RATE)
                degraded = simulate_telephony_codec(y, sr=SAMPLE_RATE)
                out_path = dst_dir / f"{f.stem}_pstn8k.wav"
                sf.write(str(out_path), degraded, SAMPLE_RATE, subtype="PCM_16")
            processed += 1
        except Exception as e:
            errors.append(f"{f.name}: {e}")

    return {"mode": mode, "src": str(src_dir), "dst": str(dst_dir), "processed": processed, "errors": errors}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Inspect and degrade Voice Shield audio datasets")
    parser.add_argument("--real-dir", default=str(DEFAULT_REAL_DIR))
    parser.add_argument("--fake-dir", default=str(DEFAULT_FAKE_DIR))
    parser.add_argument("--summary", action="store_true", help="Print dataset balance & duration summary")
    parser.add_argument("--compress", action="store_true", help="Generate telephony/WhatsApp-degraded copies")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    args = parser.parse_args()

    if args.summary or not args.compress:
        summary = dataset_summary(Path(args.real_dir), Path(args.fake_dir))
        print(json.dumps(summary, indent=2))

    if args.compress:
        out_root = Path(args.out_dir)
        r_res = compress_folder(Path(args.real_dir), out_root / "real")
        f_res = compress_folder(Path(args.fake_dir), out_root / "fake")
        print(json.dumps({"real": r_res, "fake": f_res}, indent=2))
