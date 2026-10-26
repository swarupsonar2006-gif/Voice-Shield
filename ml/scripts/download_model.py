"""
Voice Shield — Model Download Script
Downloads pretrained models from Hugging Face to local storage.
"""

import os
import sys
from pathlib import Path


def download_dhwani_model(output_dir: str = "../models/pretrained"):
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
    # Common repos for voice deepfake detection:
    #   - "kresnik/deepfake-detect" 
    #   - Check https://huggingface.co/models?search=deepfake+voice
    
    REPO_ID = "kresnik/deepfake-detect"  # Update if using a different model
    FILENAME = "best_model.onnx"
    
    try:
        downloaded_path = hf_hub_download(
            repo_id=REPO_ID,
            filename=FILENAME,
            local_dir=str(output_path),
            local_dir_use_symlinks=False
        )
        print(f"✅ Model downloaded to: {downloaded_path}")
        return downloaded_path
    except Exception as e:
        print(f"❌ Download failed: {e}")
        print("\nTroubleshooting:")
        print("  1. Check your internet connection")
        print("  2. Verify the repo ID exists on HuggingFace")
        print(f"  3. Visit: https://huggingface.co/{REPO_ID}")
        print("  4. You may need to accept the model's license first")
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


if __name__ == "__main__":
    output_dir = sys.argv[1] if len(sys.argv) > 1 else "../models/pretrained"
    model_path = download_dhwani_model(output_dir)
    verify_model(model_path)
