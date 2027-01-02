"""
Unit tests for Phase 4 optimization helper (quantize_onnx.py) and notebook validity.
"""

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
ML_SCRIPTS_DIR = REPO_ROOT / "ml" / "scripts"
if str(ML_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(ML_SCRIPTS_DIR))

import quantize_onnx


class TestPhase4Optimization(unittest.TestCase):
    def test_compute_drift_detects_same_and_flipped_class(self):
        fp32 = np.array([[4.0, -2.0]], dtype=np.float32)
        close = np.array([[3.9, -1.9]], dtype=np.float32)
        flipped = np.array([[-1.0, 2.0]], dtype=np.float32)

        d_ok = quantize_onnx.compute_drift(fp32, close)
        self.assertTrue(d_ok["same_top_class"])
        self.assertAlmostEqual(d_ok["max_abs_logit_diff"], 0.1, places=4)

        d_flip = quantize_onnx.compute_drift(fp32, flipped)
        self.assertFalse(d_flip["same_top_class"])
        self.assertGreater(d_flip["max_abs_prob_diff"], 0.8)

    def test_quantize_missing_file_and_invalid_type(self):
        with self.assertRaises(FileNotFoundError):
            quantize_onnx.quantize_onnx_model("nonexistent_model.onnx")

        with tempfile.TemporaryDirectory() as tmp:
            dummy = Path(tmp) / "m.onnx"
            dummy.write_bytes(b"abc")
            with self.assertRaises(ValueError):
                quantize_onnx.quantize_onnx_model(dummy, weight_type="fp16")

    def test_quantize_notebook_is_valid_json(self):
        nb_path = REPO_ROOT / "ml" / "notebooks" / "03_phase4_distill_and_finetune.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 5)

    def test_quantize_workflow_with_injected_quantizer(self):
        src = REPO_ROOT / "ml" / "models" / "pretrained" / "aasist-l.onnx"
        sample = REPO_ROOT / "ml" / "data" / "fake" / "sample_tts_scam.wav"
        if not (src.exists() and sample.exists()):
            self.skipTest("Local AASIST-L or sample clip not present (expected in CI).")

        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "aasist-l.copy.onnx"
            report = quantize_onnx.quantize_onnx_model(
                input_path=src,
                output_path=dst,
                weight_type="qint8",
                audio_path=sample,
                preset="aasist-l",
                runs=2,
                quantizer_fn=lambda s, d, _wt: shutil.copy2(s, d),
            )
            self.assertTrue(dst.exists())
            self.assertFalse(dst.with_suffix(".tmp.onnx").exists())
            self.assertEqual(report["size_reduction_pct"], 0.0)
            self.assertTrue(report["drift"]["same_top_class"])
            self.assertEqual(report["drift"]["max_abs_logit_diff"], 0.0)

    def test_real_aasist_l_quantize_if_available(self):
        import importlib.util

        src = REPO_ROOT / "ml" / "models" / "pretrained" / "aasist-l.onnx"
        sample = REPO_ROOT / "ml" / "data" / "fake" / "sample_tts_scam.wav"
        if not (src.exists() and sample.exists() and importlib.util.find_spec("onnx")):
            self.skipTest("Requires local AASIST-L, sample clip, and 'onnx' package.")

        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "aasist-l.qint8.onnx"
            report = quantize_onnx.quantize_onnx_model(
                input_path=src,
                output_path=dst,
                weight_type="qint8",
                audio_path=sample,
                preset="aasist-l",
                runs=2,
            )
            self.assertTrue(dst.exists())
            self.assertGreater(report["fp32_size_mb"], 0.0)
            self.assertGreater(report["quant_size_mb"], 0.0)
            self.assertIn("drift", report)


if __name__ == "__main__":
    unittest.main()
