"""
FastAPI endpoint and WebSocket streaming tests for Voice Shield.
Uses FastAPI's TestClient + fake detector/VAD so tests run fast in CI
without downloading the 1.26 GB Dhwani model.
"""

import io
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
ML_SCRIPTS_DIR = REPO_ROOT / "ml" / "scripts"
for p in (str(BACKEND_DIR), str(ML_SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import app.main as api_main
import inference
import preprocess
import vad


def _make_wav_bytes(samples: np.ndarray, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, samples.astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class _FakeInput:
    def __init__(self, name, shape):
        self.name = name
        self.shape = shape


class _FakeVADSession:
    """Energy-based fake Silero VAD v5/v6 session (scalar sr rank)."""

    def __init__(self, energy_threshold=0.05):
        self.energy_threshold = energy_threshold

    def get_inputs(self):
        return [
            _FakeInput("input", [1, vad.CONTEXT_SAMPLES + vad.FRAME_SAMPLES]),
            _FakeInput("state", list(vad.STATE_SHAPE)),
            _FakeInput("sr", []),
        ]

    def run(self, outputs, feeds):
        inp = feeds["input"]
        state = feeds["state"]
        rms = float(np.sqrt(np.mean(inp[:, vad.CONTEXT_SAMPLES :] ** 2)))
        prob = 0.9 if rms >= self.energy_threshold else 0.05
        return np.array([[prob]], dtype=np.float32), state.copy()


class _FakeDetectorSession:
    def __init__(self, fake_logit=3.0, real_logit=-1.0):
        self.fake_logit = fake_logit
        self.real_logit = real_logit
        self.run_count = 0
        self.max_abs_seen = []

    def get_inputs(self):
        return [_FakeInput("input_values", [1, preprocess.WINDOW_SAMPLES])]

    def get_outputs(self):
        return [_FakeInput("logits", [1, 2])]

    def run(self, outputs, feeds):
        chunk = feeds["input_values"]
        self.run_count += 1
        self.max_abs_seen.append(float(np.max(np.abs(chunk))))
        return [np.array([[self.real_logit, self.fake_logit]], dtype=np.float32)]


def _build_fake_detector(det_session=None, with_vad=True, threshold=0.5, strategy="average"):
    det = inference.VoiceShieldDetector.__new__(inference.VoiceShieldDetector)
    det.model_path = Path("fake_best_model.onnx")
    det.threshold = threshold
    det.decision_strategy = strategy
    det.session = det_session or _FakeDetectorSession()
    det.input_name = "input_values"
    det.input_shape = [1, preprocess.WINDOW_SAMPLES]
    det.output_name = "logits"
    det.window_samples = preprocess.WINDOW_SAMPLES
    det.hop_samples = preprocess.HOP_SAMPLES
    det.spoof_index = 1
    det.apply_zscore = True
    det.pad_mode = "zero"
    det.model_size_mb = 0.0
    det.vad = vad.SileroVAD(session=_FakeVADSession()) if with_vad else None
    return det


class TestVoiceShieldAPI(unittest.TestCase):
    def setUp(self):
        self.original_detector = api_main.detector
        # Skip lifespan model loading from disk; each test explicitly sets api_main.detector
        self.client = TestClient(api_main.app)

    def tearDown(self):
        api_main.detector = self.original_detector

    def test_root_and_health_when_model_unloaded(self):
        api_main.detector = None

        r_root = self.client.get("/")
        self.assertEqual(r_root.status_code, 200)
        self.assertFalse(r_root.json()["model_loaded"])

        r_health = self.client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json()["status"], "healthy")
        self.assertFalse(r_health.json()["model_loaded"])
        self.assertFalse(r_health.json()["vad_enabled"])

    def test_health_and_config_endpoints(self):
        api_main.detector = _build_fake_detector(with_vad=True, threshold=0.6, strategy="max")

        r_health = self.client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        data = r_health.json()
        self.assertTrue(data["model_loaded"])
        self.assertTrue(data["vad_enabled"])
        self.assertEqual(data["threshold"], 0.6)
        self.assertEqual(data["strategy"], "max")

        r_cfg = self.client.get("/config")
        self.assertEqual(r_cfg.status_code, 200)
        self.assertEqual(r_cfg.json()["model"], "fake_best_model.onnx")
        self.assertTrue(r_cfg.json()["vad_enabled"])

        # Valid threshold update
        r_set = self.client.post("/config/threshold/0.75")
        self.assertEqual(r_set.status_code, 200)
        self.assertEqual(r_set.json()["threshold"], 0.75)
        self.assertEqual(api_main.detector.threshold, 0.75)

        # Out-of-range threshold rejected
        r_bad = self.client.post("/config/threshold/1.5")
        self.assertEqual(r_bad.status_code, 200)
        self.assertIn("error", r_bad.json())

        # Unloaded model returns error on /config
        api_main.detector = None
        self.assertIn("error", self.client.get("/config").json())
        self.assertIn("error", self.client.post("/config/threshold/0.5").json())

    def test_analyze_file_and_temp_cleanup(self):
        api_main.detector = _build_fake_detector(with_vad=True)
        t = np.linspace(0, 3.0, 16000 * 3, endpoint=False, dtype=np.float32)
        wav_bytes = _make_wav_bytes(0.3 * np.sin(2 * np.pi * 220 * t))

        unlinked_paths = []
        real_unlink = api_main.os.unlink

        def _tracking_unlink(path):
            unlinked_paths.append(path)
            real_unlink(path)

        with mock.patch.object(api_main.os, "unlink", _tracking_unlink):
            resp = self.client.post(
                "/analyze",
                files={"file": ("sample.wav", wav_bytes, "audio/wav")},
            )

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["filename"], "sample.wav")
        self.assertEqual(body["status"], "analyzed")
        self.assertTrue(body["is_fake"])
        self.assertTrue(body["vad_enabled"])
        self.assertEqual(len(unlinked_paths), 1)
        self.assertFalse(Path(unlinked_paths[0]).exists())

        # Unloaded model returns error JSON
        api_main.detector = None
        resp_unloaded = self.client.post(
            "/analyze",
            files={"file": ("sample.wav", wav_bytes, "audio/wav")},
        )
        self.assertIn("error", resp_unloaded.json())

    def test_analyze_empty_or_extensionless_filename_handled_safely(self):
        api_main.detector = _build_fake_detector(with_vad=False)
        wav_bytes = _make_wav_bytes(np.zeros(16000 * 3, dtype=np.float32))

        # Empty filename: FastAPI may reject with 422 or pass "" through to fallback
        resp_empty = self.client.post(
            "/analyze",
            files={"file": ("", wav_bytes, "audio/wav")},
        )
        self.assertIn(resp_empty.status_code, (200, 422))
        if resp_empty.status_code == 200:
            self.assertEqual(resp_empty.json()["filename"], "audio.wav")
        else:
            self.assertIn("detail", resp_empty.json())

        # Filename without extension falls back to .wav suffix and still analyzes
        resp_noext = self.client.post(
            "/analyze",
            files={"file": ("voiceclip", wav_bytes, "audio/wav")},
        )
        self.assertEqual(resp_noext.status_code, 200)
        self.assertEqual(resp_noext.json()["filename"], "voiceclip")

    def test_analyze_batch_handles_valid_and_corrupt_files(self):
        api_main.detector = _build_fake_detector(with_vad=True)
        t = np.linspace(0, 3.0, 16000 * 3, endpoint=False, dtype=np.float32)
        wav_bytes = _make_wav_bytes(0.3 * np.sin(2 * np.pi * 200 * t))

        resp = self.client.post(
            "/analyze/batch",
            files=[
                ("files", ("good.wav", wav_bytes, "audio/wav")),
                ("files", ("corrupt.wav", b"not-a-valid-wav", "audio/wav")),
            ],
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["total"], 2)
        self.assertEqual(body["results"][0]["filename"], "good.wav")
        self.assertEqual(body["results"][0]["status"], "analyzed")
        self.assertEqual(body["results"][1]["filename"], "corrupt.wav")
        self.assertIn("error", body["results"][1])

    def test_websocket_closes_when_model_unloaded(self):
        api_main.detector = None
        with self.client.websocket_connect("/ws/stream") as ws:
            msg = ws.receive_json()
            self.assertIn("error", msg)

    def test_websocket_sliding_window_and_vad_skip(self):
        det_sess = _FakeDetectorSession(fake_logit=4.0, real_logit=-1.0)
        api_main.detector = _build_fake_detector(det_session=det_sess, with_vad=True)

        # 5 seconds of active tone sent in 1-second (16,000-sample) int16 PCM packets
        # Window=3s (48k), Hop=1s (16k) -> emits exactly 3 results (at 3s, 4s, 5s)
        t = np.linspace(0, 5.0, 16000 * 5, endpoint=False, dtype=np.float32)
        tone_i16 = (0.35 * np.sin(2 * np.pi * 220 * t) * 32767.0).astype(np.int16)

        with self.client.websocket_connect("/ws/stream") as ws:
            received = []
            for sec in range(5):
                chunk = tone_i16[sec * 16000 : (sec + 1) * 16000]
                ws.send_bytes(chunk.tobytes())
                if sec >= 2:  # 3s, 4s, 5s mark
                    received.append(ws.receive_json())

            self.assertEqual(len(received), 3)
            self.assertEqual(det_sess.run_count, 3)
            for res in received:
                self.assertEqual(res["status"], "analyzed")
                self.assertFalse(res["skipped"])
                self.assertTrue(res["speech_detected"])
                self.assertTrue(res["is_fake"])

        # Separate WebSocket session with 3 seconds of pure silence -> skipped by VAD
        det_sess_sil = _FakeDetectorSession()
        api_main.detector = _build_fake_detector(det_session=det_sess_sil, with_vad=True)
        silence_i16 = np.zeros(16000 * 3, dtype=np.int16)

        with self.client.websocket_connect("/ws/stream") as ws:
            ws.send_bytes(silence_i16.tobytes())
            res_sil = ws.receive_json()
            self.assertEqual(res_sil["status"], "no_speech")
            self.assertTrue(res_sil["skipped"])
            self.assertFalse(res_sil["speech_detected"])
            self.assertFalse(res_sil["is_fake"])
            self.assertEqual(res_sil["confidence"], 0.0)
            self.assertEqual(det_sess_sil.run_count, 0)


if __name__ == "__main__":
    unittest.main()
