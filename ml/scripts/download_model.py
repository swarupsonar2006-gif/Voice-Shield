"""
Voice Shield — Model Download Script
Downloads pretrained models from Hugging Face to local storage.
"""

import argparse
import os
import sys
import urllib.request
from pathlib import Path


DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "pretrained"
SILERO_VAD_URL = (
    "https://raw.githubusercontent.com/snakers4/silero-vad/master/"
    "src/silero_vad/data/silero_vad.onnx"
)
SILERO_VAD_FILENAME = "silero_vad.onnx"
AASIST_L_REPO_ID = "SpeechAntiSpoofingBenchmarks/AASIST-L"
AASIST_L_FILENAME = "aasist-l.onnx"
CAMPPLUS_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/"
    "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
)
CAMPPLUS_FILENAME = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"


def download_dhwani_model(output_dir: str = str(DEFAULT_MODEL_DIR)):
    """
    Download the Dhwani deepfake detection ONNX model from Hugging Face.
    """
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("❌ Install huggingface_hub first: pip install huggingface-hub")
        sys.exit(1)
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("📥 Downloading Dhwani deepfake detection model...")
    
    # Update these values based on the actual HuggingFace model repo
    # Repository for Dhwani (Wav2Vec2 XLS-R + AASIST):
    # https://huggingface.co/ayush2635/Dhwani-Multilingual-Deepfake-Audio-Detection-Model
    
    REPO_ID = "ayush2635/Dhwani-Multilingual-Deepfake-Audio-Detection-Model"
    FILENAME = "best_model.onnx"
    
    # Optional: set HF_TOKEN env var or pass it directly for gated/private repos
    hf_token = os.environ.get("HF_TOKEN", None)
    
    try:
        downloaded_path = hf_hub_download(
            repo_id=REPO_ID,
            filename=FILENAME,
            local_dir=str(output_path),
            token=hf_token  # None = anonymous (works if repo is public)
        )
        print(f"✅ Model downloaded to: {downloaded_path}")
        return downloaded_path
    except Exception as e:
        print(f"❌ Download failed: {e}")
        print("\nTroubleshooting:")
        print("  1. Visit the model page and log in to HuggingFace:")
        print(f"     https://huggingface.co/{REPO_ID}")
        print("  2. If the repo is gated, click 'Agree and Access'")
        print("  3. Generate a token at: https://huggingface.co/settings/tokens")
        print("  4. Re-run with your token:")
        print("       HF_TOKEN=hf_... python download_model.py")
        sys.exit(1)


def verify_model(model_path: str):
    """Verify the downloaded model loads correctly."""
    try:
        import onnxruntime as ort
        session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        inputs = session.get_inputs()
        outputs = session.get_outputs()
        
        print(f"\n✅ Model verified successfully!")
        print(f"   Inputs:")
        for inp in inputs:
            print(f"     - {inp.name}: {inp.shape} ({inp.type})")
        print(f"   Outputs:")
        for out in outputs:
            print(f"     - {out.name}: {out.shape} ({out.type})")
        
        return True
    except Exception as e:
        print(f"❌ Model verification failed: {e}")
        return False


def download_silero_vad(output_dir: str = str(DEFAULT_MODEL_DIR)) -> str:
    """
    Download the MIT-licensed Silero VAD ONNX model (~2 MB, no token required).
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    dest = output_path / SILERO_VAD_FILENAME
    tmp_dest = output_path / f"{SILERO_VAD_FILENAME}.tmp"

    print("📥 Downloading Silero VAD model (~2 MB)...")
    try:
        urllib.request.urlretrieve(SILERO_VAD_URL, str(tmp_dest))
        tmp_dest.replace(dest)
        print(f"✅ Silero VAD downloaded to: {dest}")
        return str(dest)
    except Exception as e:
        if tmp_dest.exists():
            tmp_dest.unlink()
        print(f"❌ Silero VAD download failed: {e}")
        print(f"   Source URL: {SILERO_VAD_URL}")
        sys.exit(1)


def download_aasist_l(output_dir: str = str(DEFAULT_MODEL_DIR)) -> str:
    """
    Download the lightweight MIT-licensed AASIST-L ONNX model (~0.73 MB).
    """
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("❌ Install huggingface_hub first: pip install huggingface-hub")
        sys.exit(1)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN", None)

    print("📥 Downloading AASIST-L ONNX model (~0.73 MB)...")
    try:
        downloaded_path = hf_hub_download(
            repo_id=AASIST_L_REPO_ID,
            filename=AASIST_L_FILENAME,
            local_dir=str(output_path),
            token=hf_token,
        )
        print(f"✅ AASIST-L downloaded to: {downloaded_path}")
        return downloaded_path
    except Exception as e:
        print(f"❌ AASIST-L download failed: {e}")
        print(f"   Repo: https://huggingface.co/{AASIST_L_REPO_ID}")
        sys.exit(1)


def download_campplus(output_dir: str = str(DEFAULT_MODEL_DIR)) -> str:
    """
    Download the CAM++ ONNX speaker embedding model (~27 MB) from sherpa-onnx releases.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    dest = output_path / CAMPPLUS_FILENAME
    tmp_dest = output_path / f"{CAMPPLUS_FILENAME}.tmp"

    print("📥 Downloading CAM++ speaker verification model (~27 MB)...")
    try:
        urllib.request.urlretrieve(CAMPPLUS_URL, str(tmp_dest))
        tmp_dest.replace(dest)
        print(f"✅ CAM++ downloaded to: {dest}")
        return str(dest)
    except Exception as e:
        if tmp_dest.exists():
            tmp_dest.unlink()
        print(f"❌ CAM++ download failed: {e}")
        print(f"   Source URL: {CAMPPLUS_URL}")
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download pretrained Voice Shield models")
    parser.add_argument(
        "--model",
        choices=["dhwani", "silero", "aasist-l", "campplus", "all"],
        default="dhwani",
        help="Which model to download (default: dhwani)",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_MODEL_DIR),
        help=f"Target directory (default: {DEFAULT_MODEL_DIR})",
    )
    args = parser.parse_args()

    if args.model in ("silero", "all"):
        vad_path = download_silero_vad(args.output_dir)
        verify_model(vad_path)

    if args.model in ("aasist-l", "all"):
        aasist_path = download_aasist_l(args.output_dir)
        verify_model(aasist_path)

    if args.model in ("campplus", "all"):
        camp_path = download_campplus(args.output_dir)
        verify_model(camp_path)

    if args.model in ("dhwani", "all"):
        model_path = download_dhwani_model(args.output_dir)
        verify_model(model_path)
