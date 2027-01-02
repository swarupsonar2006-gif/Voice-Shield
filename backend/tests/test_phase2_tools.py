"""
Unit tests for Phase 2 tools: model-agnostic inference presets, repeat padding,
splice-jump detection, plotting, empirical class-order check, and dataset helpers.
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
ML_SCRIPTS_DIR = REPO_ROOT / "ml" / "scripts"
if str(ML_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(ML_SCRIPTS_DIR))

import benchmark
import inference
import plot_scores
import prepare_dataset
import preprocess


class _FakeInput:
    def __init__(self, name, shape):
        self.name = name
        self.shape = shape


class _InvertibleFakeSession:
    """Returns higher index 0 on high-freq signal ('fake') and index 1 on low-freq ('real')."""

    def __init__(self, window_len=64600):
        self.window_len = window_len
        self.seen_stds = []

    def get_inputs(self):
        return [_FakeInput("wav", ["batch", self.window_len])]

    def get_outputs(self):
        return [_FakeInput("logits", ["batch", 2])]

    def run(self, outputs, feeds):
        x = feeds["wav"][0]
        self.seen_stds.append(float(np.std(x)))
        # Simple spectral cue: zero-crossing rate distinguishes fake vs real in test
        zcr = float(np.mean(np.abs(np.diff(np.sign(x))) > 0))
        if zcr > 0.08:
            return [np.array([[4.0, -2.0]], dtype=np.float32)]  # spoof at index 0
        return [np.array([[-2.0, 4.0]], dtype=np.float32)]      # bonafide at index 1


def _make_detector(sess, spoof_index=0, apply_zscore=False, pad_mode="repeat", window_samples=64600):
    det = inference.VoiceShieldDetector.__new__(inference.VoiceShieldDetector)
    det.model_path = Path("fake_aasist_l.onnx")
    det.threshold = 0.5
    det.decision_strategy = "average"
    det.session = sess
    det.input_name = "wav"
    det.input_shape = ["batch", window_samples]
    det.output_name = "logits"
    det.window_samples = window_samples
    det.hop_samples = 16000
    det.spoof_index = spoof_index
    det.apply_zscore = apply_zscore
    det.pad_mode = pad_mode
    det.model_size_mb = 0.731
    det.vad = None
    return det


class TestPhase2Tools(unittest.TestCase):
    def test_pad_or_trim_repeat_mode_and_validation(self):
        src = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        out = preprocess.pad_or_trim(src, 8, mode="repeat")
        np.testing.assert_allclose(out, [1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0])

        empty_out = preprocess.pad_or_trim(np.array([], dtype=np.float32), 5, mode="repeat")
        np.testing.assert_allclose(empty_out, np.zeros(5, dtype=np.float32))

        with self.assertRaises(ValueError):
            preprocess.pad_or_trim(src, 8, mode="mirror")

    def test_model_presets_and_spoof_index_behavior(self):
        self.assertEqual(inference.MODEL_PRESETS["aasist-l"]["window_samples"], 64600)
        self.assertEqual(inference.MODEL_PRESETS["aasist-l"]["spoof_index"], 0)
        self.assertFalse(inference.MODEL_PRESETS["aasist-l"]["apply_zscore"])
        self.assertEqual(inference.MODEL_PRESETS["aasist-l"]["pad_mode"], "repeat")
        self.assertEqual(inference.MODEL_PRESETS["dhwani"]["window_samples"], 48000)

        t = np.linspace(0, 4.1, 65600, endpoint=False, dtype=np.float32)
        fake_sig = 0.2 * np.sin(2 * np.pi * 1200 * t)

        sess_raw = _InvertibleFakeSession()
        det_correct = _make_detector(sess_raw, spoof_index=0, apply_zscore=False)
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "fake.wav")
            sf.write(p, fake_sig, 16000)
            res = det_correct.analyze_file(p)
            self.assertTrue(res["is_fake"])
            self.assertGreater(res["confidence"], 0.99)
            self.assertFalse(res["apply_zscore"])
            self.assertEqual(res["spoof_index"], 0)
            self.assertLess(sess_raw.seen_stds[0], 0.3)  # raw amplitude preserved!

            det_wrong_idx = _make_detector(_InvertibleFakeSession(), spoof_index=1, apply_zscore=False)
            res_inv = det_wrong_idx.analyze_file(p)
            self.assertFalse(res_inv["is_fake"])  # inverted when wrong spoof_index used

    def test_verify_class_order_detects_mismatch(self):
        t = np.linspace(0, 4.1, 65600, endpoint=False, dtype=np.float32)
        real_sig = 0.25 * np.sin(2 * np.pi * 180 * t)
        fake_sig = 0.25 * np.sin(2 * np.pi * 1400 * t)

        with tempfile.TemporaryDirectory() as tmp:
            real_dir = Path(tmp) / "real"
            fake_dir = Path(tmp) / "fake"
            real_dir.mkdir()
            fake_dir.mkdir()
            sf.write(real_dir / "r1.wav", real_sig, 16000)
            sf.write(fake_dir / "f1.wav", fake_sig, 16000)

            det_wrong = _make_detector(_InvertibleFakeSession(), spoof_index=1)
            report = benchmark.verify_class_order(det_wrong, str(real_dir), str(fake_dir))
            self.assertTrue(report["ok"])
            self.assertEqual(report["inferred_spoof_index"], 0)
            self.assertFalse(report["matches_config"])
            self.assertGreater(report["separation_margin"], 5.0)

    def test_find_splice_jumps_and_plots(self):
        scores = [None, 0.10, 0.15, None, 0.88, 0.90, 0.20]
        jumps = plot_scores.find_splice_jumps(scores, jump_threshold=0.45)
        self.assertEqual(jumps, [4, 6])

        with tempfile.TemporaryDirectory() as tmp:
            t_png = os.path.join(tmp, "timeline.png")
            plot_scores.plot_timeline(
                {
                    "file": "spliced.wav",
                    "status": "analyzed",
                    "is_fake": True,
                    "confidence": 0.61,
                    "window_scores": scores,
                    "hop_samples": 16000,
                    "window_samples": 48000,
                    "threshold": 0.5,
                },
                t_png,
            )
            self.assertTrue(Path(t_png).exists())
            self.assertGreater(Path(t_png).stat().st_size, 5000)

            c_png = os.path.join(tmp, "compare.png")
            plot_scores.plot_benchmark_comparison(
                [
                    {"name": "AASIST-L", "metrics": {"accuracy": 0.86, "f1_score": 0.85, "eer": 0.14, "avg_latency_ms": 95.0}},
                    {"name": "Dhwani", "metrics": {"accuracy": 0.92, "f1_score": 0.91, "eer": 0.08, "avg_latency_ms": 620.0}},
                ],
                c_png,
            )
            self.assertTrue(Path(c_png).exists())
            self.assertGreater(Path(c_png).stat().st_size, 5000)

    def test_dataset_summary_and_telephony_codec(self):
        t = np.linspace(0, 1.0, 16000, endpoint=False, dtype=np.float32)
        speech_like = 0.4 * np.sin(2 * np.pi * 500 * t)
        degraded = prepare_dataset.simulate_telephony_codec(speech_like, sr=16000)
        self.assertEqual(degraded.shape, speech_like.shape)
        self.assertEqual(degraded.dtype, np.float32)
        self.assertTrue(np.isfinite(degraded).all())
        self.assertLessEqual(float(np.max(np.abs(degraded))), 1.0)

        silence_deg = prepare_dataset.simulate_telephony_codec(np.zeros(1600, dtype=np.float32), sr=16000)
        self.assertTrue(np.isfinite(silence_deg).all())

        self.assertIn(".mp4", preprocess.AUDIO_EXTENSIONS)
        self.assertIn(".3gp", preprocess.AUDIO_EXTENSIONS)
        self.assertIn(".opus", preprocess.AUDIO_EXTENSIONS)

        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "real"
            fdir = Path(tmp) / "fake"
            rdir.mkdir()
            fdir.mkdir()
            sf.write(rdir / "a.wav", speech_like, 16000)
            sf.write(fdir / "b.wav", speech_like, 16000)
            sf.write(fdir / "c.wav", speech_like, 16000)

            summary = prepare_dataset.dataset_summary(rdir, fdir)
            self.assertEqual(summary["total_files"], 3)
            self.assertAlmostEqual(summary["balance_ratio"], 0.5, places=3)

            comp = prepare_dataset.compress_folder(rdir, Path(tmp) / "out", use_ffmpeg_if_available=False)
            self.assertEqual(comp["mode"], "python_pstn_mulaw")
            self.assertEqual(comp["processed"], 1)
            self.assertTrue((Path(tmp) / "out" / "a_pstn8k.wav").exists())

    def test_real_aasist_l_and_silero_smoke_if_available(self):
        aasist_path = REPO_ROOT / "ml" / "models" / "pretrained" / "aasist-l.onnx"
        silero_path = REPO_ROOT / "ml" / "models" / "pretrained" / "silero_vad.onnx"
        sample_clip = REPO_ROOT / "ml" / "data" / "fake" / "sample_silence_and_speech.wav"
        if not (aasist_path.exists() and silero_path.exists() and sample_clip.exists()):
            self.skipTest("Local AASIST-L / Silero / sample clip not present (expected in CI).")

        det = inference.VoiceShieldDetector.from_preset(
            "aasist-l",
            str(aasist_path),
            vad_model_path=str(silero_path),
        )
        res = det.analyze_file(str(sample_clip))
        self.assertEqual(res["status"], "analyzed")
        self.assertEqual(res["window_samples"], 64600)
        self.assertEqual(res["spoof_index"], 0)
        self.assertFalse(res["apply_zscore"])
        self.assertTrue(res["vad_enabled"])
        self.assertTrue(res["is_fake"])
        self.assertGreater(res["avg_latency_ms"], 0.0)


if __name__ == "__main__":
    unittest.main()
