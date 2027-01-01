"""
Real Python unit tests for Voice Shield's Silero VAD gatekeeper and
VAD-gated inference pipeline. Uses stdlib unittest + lightweight fake
ONNX sessions so tests run without downloading large models or installing
pytest/onnxruntime.
"""

import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
ML_SCRIPTS_DIR = REPO_ROOT / "ml" / "scripts"
if str(ML_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(ML_SCRIPTS_DIR))

# Allow importing inference.py even when onnxruntime isn't installed in this env
if "onnxruntime" not in sys.modules:
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        sys.modules["onnxruntime"] = types.SimpleNamespace(
            InferenceSession=None,
            SessionOptions=None,
        )

import download_model
import preprocess
import vad
import inference


class _FakeInput:
    def __init__(self, name, shape):
        self.name = name
        self.shape = shape


class _FakeVADSession:
    """Energy-based fake Silero VAD v5/v6 session that validates the ONNX contract."""

    def __init__(self, sr_shape=(1,), energy_threshold=0.05):
        self._sr_shape = list(sr_shape)
        self.energy_threshold = energy_threshold
        self.calls = []

    def get_inputs(self):
        return [
            _FakeInput("input", [1, vad.CONTEXT_SAMPLES + vad.FRAME_SAMPLES]),
            _FakeInput("state", list(vad.STATE_SHAPE)),
            _FakeInput("sr", self._sr_shape),
        ]

    def run(self, outputs, feeds):
        inp = feeds["input"]
        state = feeds["state"]
        sr = feeds["sr"]

        assert inp.shape == (1, vad.CONTEXT_SAMPLES + vad.FRAME_SAMPLES), inp.shape
        assert inp.dtype == np.float32, inp.dtype
        assert state.shape == vad.STATE_SHAPE, state.shape
        assert state.dtype == np.float32, state.dtype
        assert sr.dtype == np.int64, sr.dtype
        assert int(np.asarray(sr).item()) == vad.SAMPLE_RATE, sr

        self.calls.append((inp.copy(), state.copy(), sr.shape))
        rms = float(np.sqrt(np.mean(inp[:, vad.CONTEXT_SAMPLES:] ** 2)))
        prob = 0.9 if rms >= self.energy_threshold else 0.05
        new_state = state + 1.0  # Observable mutation to verify state threading
        return np.array([[prob]], dtype=np.float32), new_state.astype(np.float32)


class _FakeDetectorSession:
    """Tracks how many deepfake inferences run and asserts normalized input."""

    def __init__(self, fake_logit=3.0, real_logit=-1.0):
        self.fake_logit = fake_logit
        self.real_logit = real_logit
        self.run_count = 0
        self.last_input = None

    def get_inputs(self):
        return [_FakeInput("input_values", [1, preprocess.WINDOW_SAMPLES])]

    def get_outputs(self):
        return [_FakeInput("logits", [1, 2])]

    def run(self, outputs, feeds):
        chunk = feeds["input_values"]
        assert chunk.shape == (1, preprocess.WINDOW_SAMPLES), chunk.shape
        assert chunk.dtype == np.float32, chunk.dtype
        self.run_count += 1
        self.last_input = chunk.copy()
        return [np.array([[self.real_logit, self.fake_logit]], dtype=np.float32)]


def _make_detector(detector_session, vad_obj=None, strategy="average", threshold=0.5):
    det = inference.VoiceShieldDetector.__new__(inference.VoiceShieldDetector)
    det.model_path = Path("fake_best_model.onnx")
    det.threshold = threshold
    det.decision_strategy = strategy
    det.session = detector_session
    det.input_name = "input_values"
    det.input_shape = [1, preprocess.WINDOW_SAMPLES]
    det.output_name = "logits"
    det.window_samples = preprocess.WINDOW_SAMPLES
    det.hop_samples = preprocess.HOP_SAMPLES
    det.spoof_index = 1
    det.apply_zscore = True
    det.pad_mode = "zero"
    det.model_size_mb = 0.0
    det.vad = vad_obj
    return det


class TestSileroVAD(unittest.TestCase):
    def test_rolling_context_and_state_threading(self):
        sess = _FakeVADSession(sr_shape=(1,))
        v = vad.SileroVAD(session=sess)

        frame1 = np.full(vad.FRAME_SAMPLES, 0.25, dtype=np.float32)
        frame2 = np.full(vad.FRAME_SAMPLES, -0.25, dtype=np.float32)

        v.frame_probability(frame1)
        v.frame_probability(frame2)

        inp1, state1, sr_shape1 = sess.calls[0]
        inp2, state2, _ = sess.calls[1]

        np.testing.assert_allclose(inp1[0, : vad.CONTEXT_SAMPLES], 0.0)
        np.testing.assert_allclose(inp1[0, vad.CONTEXT_SAMPLES :], 0.25)
        np.testing.assert_allclose(inp2[0, : vad.CONTEXT_SAMPLES], 0.25)
        np.testing.assert_allclose(inp2[0, vad.CONTEXT_SAMPLES :], -0.25)
        np.testing.assert_allclose(state1, 0.0)
        np.testing.assert_allclose(state2, 1.0)
        self.assertEqual(sr_shape1, (1,))

        # reset_states clears both context and recurrent state
        v.reset_states()
        v.frame_probability(frame1)
        inp3, state3, _ = sess.calls[2]
        np.testing.assert_allclose(inp3[0, : vad.CONTEXT_SAMPLES], 0.0)
        np.testing.assert_allclose(state3, 0.0)

    def test_scalar_sr_shape_supported(self):
        sess = _FakeVADSession(sr_shape=())
        v = vad.SileroVAD(session=sess)
        v.frame_probability(np.zeros(vad.FRAME_SAMPLES, dtype=np.float32))
        _, _, sr_shape = sess.calls[0]
        self.assertEqual(sr_shape, ())

    def test_silence_vs_speech_and_partial_frame(self):
        sess = _FakeVADSession()
        v = vad.SileroVAD(session=sess, threshold=0.5, min_speech_ratio=0.15)

        silence = np.zeros(16000 + 100, dtype=np.float32)  # partial trailing frame
        res_silence = v.analyze_chunk(silence)
        self.assertFalse(res_silence["has_speech"])
        self.assertEqual(res_silence["speech_frames"], 0)
        self.assertEqual(res_silence["total_frames"], 32)

        t = np.linspace(0, 1.0, 16000, endpoint=False, dtype=np.float32)
        tone = 0.3 * np.sin(2 * np.pi * 220 * t)
        res_speech = v.analyze_chunk(tone)
        self.assertTrue(res_speech["has_speech"])
        self.assertGreater(res_speech["speech_ratio"], 0.9)

    def test_get_speech_segments_merges_short_gap_and_drops_burst(self):
        sess = _FakeVADSession()
        v = vad.SileroVAD(session=sess, threshold=0.5, min_speech_ratio=0.15)

        audio = np.zeros(16000 * 3, dtype=np.float32)
        # Short noise burst (64 ms = 2 frames) -> dropped (<250 ms)
        audio[0 : 2 * 512] = 0.4
        # Speech burst 1: 0.5s - 1.0s
        audio[8000:16000] = 0.4
        # Brief 64 ms pause -> merged with burst 2
        audio[16000 + 1024 : 24000] = 0.4
        # Longer 0.5s silence, then speech burst 3: 2.0s - 2.6s
        audio[32000:41600] = 0.4

        segments = v.get_speech_segments(audio, min_speech_ms=250, min_silence_ms=100)
        self.assertEqual(len(segments), 2)
        self.assertLess(segments[0][0], 8500)
        self.assertGreaterEqual(segments[0][1], 23500)
        self.assertLessEqual(segments[1][0], 32500)
        self.assertGreaterEqual(segments[1][1], 41000)

    def test_validation_errors(self):
        sess = _FakeVADSession()
        with self.assertRaises(ValueError):
            vad.SileroVAD(session=sess, sample_rate=8000)
        with self.assertRaises(ValueError):
            vad.SileroVAD(session=sess, threshold=1.5)
        with self.assertRaises(ValueError):
            vad.SileroVAD(session=sess, min_speech_ratio=-0.1)
        v = vad.SileroVAD(session=sess)
        with self.assertRaises(ValueError):
            v.frame_probability(np.zeros(vad.FRAME_SAMPLES + 1, dtype=np.float32))


class TestVADGatedInference(unittest.TestCase):
    def test_preprocess_raw_sliding_window_preserves_silence_amplitude(self):
        rng = np.random.default_rng(42)
        quiet_hiss = (1e-3 * rng.standard_normal(preprocess.WINDOW_SAMPLES)).astype(np.float32)
        raw_chunks = preprocess.sliding_window(quiet_hiss, do_normalize=False)
        norm_chunks = preprocess.sliding_window(quiet_hiss, do_normalize=True)

        self.assertLess(float(np.std(raw_chunks[0])), 2e-3)
        self.assertGreater(float(np.std(norm_chunks[0])), 0.9)

    def test_stream_skips_silence_and_scores_speech(self):
        vad_obj = vad.SileroVAD(session=_FakeVADSession(), min_speech_ratio=0.15)
        det_sess = _FakeDetectorSession(fake_logit=4.0, real_logit=-1.0)
        det = _make_detector(det_sess, vad_obj=vad_obj)

        # Pure silence -> deepfake model must NOT be called
        silence = np.zeros(preprocess.WINDOW_SAMPLES, dtype=np.float32)
        out_sil = det.analyze_stream(silence)
        self.assertEqual(out_sil["status"], "no_speech")
        self.assertTrue(out_sil["skipped"])
        self.assertFalse(out_sil["is_fake"])
        self.assertEqual(out_sil["confidence"], 0.0)
        self.assertEqual(det_sess.run_count, 0)

        # Tiny hiss -> still skipped because VAD runs BEFORE Z-score normalization
        rng = np.random.default_rng(0)
        tiny_hiss = (1e-4 * rng.standard_normal(preprocess.WINDOW_SAMPLES)).astype(np.float32)
        out_hiss = det.analyze_stream(tiny_hiss)
        self.assertEqual(out_hiss["status"], "no_speech")
        self.assertEqual(det_sess.run_count, 0)

        # Active speech -> scored once with Z-score normalized audio
        t = np.linspace(0, 3.0, preprocess.WINDOW_SAMPLES, endpoint=False, dtype=np.float32)
        speech = 0.25 * np.sin(2 * np.pi * 180 * t)
        out_speech = det.analyze_stream(speech)
        self.assertEqual(out_speech["status"], "analyzed")
        self.assertFalse(out_speech["skipped"])
        self.assertTrue(out_speech["is_fake"])
        self.assertEqual(det_sess.run_count, 1)
        self.assertAlmostEqual(float(np.mean(det_sess.last_input)), 0.0, places=4)
        self.assertAlmostEqual(float(np.std(det_sess.last_input)), 1.0, places=3)

    def test_analyze_file_skips_silent_windows_and_handles_all_silence(self):
        vad_obj = vad.SileroVAD(session=_FakeVADSession(), min_speech_ratio=0.15)
        det_sess = _FakeDetectorSession(fake_logit=3.0, real_logit=-2.0)
        det = _make_detector(det_sess, vad_obj=vad_obj)

        with tempfile.TemporaryDirectory() as tmp:
            # 1) All-silence 5s wav -> 3 windows, all skipped
            sil_path = os.path.join(tmp, "silence.wav")
            sf.write(sil_path, np.zeros(16000 * 5, dtype=np.float32), 16000)
            res_sil = det.analyze_file(sil_path)
            self.assertEqual(res_sil["status"], "no_speech")
            self.assertEqual(res_sil["num_windows"], 3)
            self.assertEqual(res_sil["scored_windows"], 0)
            self.assertEqual(res_sil["skipped_windows"], 3)
            self.assertEqual(res_sil["window_scores"], [None, None, None])
            self.assertEqual(det_sess.run_count, 0)

            # 2) 5s silence + 3s speech (8s total -> 6 windows: 0-3, 1-4, 2-5, 3-6, 4-7, 5-8)
            mix = np.zeros(16000 * 8, dtype=np.float32)
            t = np.linspace(0, 3.0, 16000 * 3, endpoint=False, dtype=np.float32)
            mix[16000 * 5 :] = 0.3 * np.sin(2 * np.pi * 200 * t)
            mix_path = os.path.join(tmp, "mixed.wav")
            sf.write(mix_path, mix, 16000)

            res_mix = det.analyze_file(mix_path)
            self.assertEqual(res_mix["status"], "analyzed")
            self.assertEqual(res_mix["num_windows"], 6)
            self.assertEqual(res_mix["skipped_windows"], 3)
            self.assertEqual(res_mix["scored_windows"], 3)
            self.assertEqual(det_sess.run_count, 3)
            self.assertTrue(res_mix["is_fake"])
            self.assertIsNone(res_mix["window_scores"][0])
            self.assertIsNotNone(res_mix["window_scores"][-1])

    def test_download_model_silero_uses_atomic_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            def _fake_urlretrieve(url, dest):
                self.assertIn("silero_vad.onnx", url)
                Path(dest).write_bytes(b"fake-onnx")

            with mock.patch.object(download_model.urllib.request, "urlretrieve", _fake_urlretrieve):
                out = download_model.download_silero_vad(output_dir=tmp)

            self.assertTrue(Path(out).exists())
            self.assertEqual(Path(out).read_bytes(), b"fake-onnx")
            self.assertFalse(Path(f"{out}.tmp").exists())


if __name__ == "__main__":
    unittest.main()
