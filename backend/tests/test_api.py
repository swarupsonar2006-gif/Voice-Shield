"""
FastAPI endpoint, security, alert store, speaker, challenge, and WebSocket tests
for Voice Shield Phase 5. Uses TestClient + fake runtime components so tests run
fast in CI without downloading large models.
"""

import io
import os
import sys
import tempfile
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

import app.core.config as app_config
import app.main as api_main
import app.services.runtime as api_runtime
from app.services.alert_store import AlertStore
import inference
import preprocess
import speaker_verify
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

    def get_inputs(self):
        return [_FakeInput("input_values", [1, preprocess.WINDOW_SAMPLES])]

    def get_outputs(self):
        return [_FakeInput("logits", [1, 2])]

    def run(self, outputs, feeds):
        self.run_count += 1
        return [np.array([[self.real_logit, self.fake_logit]], dtype=np.float32)]


class _DynamicSpliceDetector:
    """Returns real score on low-amp chunks and fake score on high-amp chunks."""

    def __init__(self):
        self.model_path = Path("splice_fake.onnx")
        self.threshold = 0.5
        self.decision_strategy = "average"
        self.input_shape = [1, 48000]
        self.window_samples = 48000
        self.hop_samples = 16000
        self.spoof_index = 1
        self.apply_zscore = False
        self.vad = None

    def analyze_stream(self, audio_chunk):
        score = 0.95 if float(np.max(np.abs(audio_chunk))) > 0.5 else 0.05
        return {
            "status": "analyzed",
            "skipped": False,
            "speech_detected": True,
            "speech_ratio": 1.0,
            "is_fake": score > self.threshold,
            "confidence": score,
            "score": score,
        }


class _FakeSpeakerExtractor:
    def extract(self, audio, sample_rate=16000):
        # Deterministic embedding based on RMS energy bucket
        rms = float(np.sqrt(np.mean(np.square(audio))))
        if rms > 0.15:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)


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
        self.tmpdir = tempfile.TemporaryDirectory()
        self.orig_api_key = app_config.settings.API_KEY
        self.orig_max_mb = app_config.settings.MAX_UPLOAD_MB
        app_config.settings.API_KEY = ""
        app_config.settings.MAX_UPLOAD_MB = 15.0

        self.alert_store = AlertStore(Path(self.tmpdir.name) / "alerts.db")
        self.speaker_verifier = speaker_verify.SpeakerVerifier(
            store_path=Path(self.tmpdir.name) / "voiceprints.json",
            extractor=_FakeSpeakerExtractor(),
            match_threshold=0.5,
        )
        api_main.app.state.runtime = api_runtime.AppRuntime(
            detector=None,
            speaker_verifier=self.speaker_verifier,
            scam_analyzer=None,
            alert_store=self.alert_store,
        )
        self.client = TestClient(api_main.app)

    def tearDown(self):
        app_config.settings.API_KEY = self.orig_api_key
        app_config.settings.MAX_UPLOAD_MB = self.orig_max_mb
        api_main.app.state.runtime = None
        self.tmpdir.cleanup()

    def _set_detector(self, det):
        api_main.app.state.runtime.detector = det

    def test_root_and_health_when_model_unloaded(self):
        r_root = self.client.get("/")
        self.assertEqual(r_root.status_code, 200)
        self.assertFalse(r_root.json()["model_loaded"])

        r_health = self.client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json()["status"], "healthy")
        self.assertFalse(r_health.json()["model_loaded"])
        self.assertFalse(r_health.json()["vad_enabled"])
        self.assertTrue(r_health.json()["speaker_verify_ready"])

    def test_health_and_config_endpoints(self):
        det = _build_fake_detector(with_vad=True, threshold=0.6, strategy="max")
        self._set_detector(det)

        data = self.client.get("/health").json()
        self.assertTrue(data["model_loaded"])
        self.assertTrue(data["vad_enabled"])
        self.assertEqual(data["threshold"], 0.6)
        self.assertEqual(data["strategy"], "max")

        cfg = self.client.get("/config").json()
        self.assertEqual(cfg["model"], "fake_best_model.onnx")
        self.assertTrue(cfg["vad_enabled"])

        r_set = self.client.post("/config/threshold/0.75")
        self.assertEqual(r_set.status_code, 200)
        self.assertEqual(r_set.json()["threshold"], 0.75)

        self.assertIn("error", self.client.post("/config/threshold/1.5").json())

        self._set_detector(None)
        self.assertIn("error", self.client.get("/config").json())
        self.assertIn("error", self.client.post("/config/threshold/0.5").json())

    def test_analyze_returns_risk_card_logs_metadata_only_and_cleans_temp(self):
        self._set_detector(_build_fake_detector(with_vad=True))
        t = np.linspace(0, 3.0, 16000 * 3, endpoint=False, dtype=np.float32)
        wav_bytes = _make_wav_bytes(0.3 * np.sin(2 * np.pi * 220 * t))

        unlinked = []
        real_unlink = os.unlink

        def _track(path):
            unlinked.append(path)
            real_unlink(path)

        with mock.patch("app.api.routes.analysis.os.unlink", _track):
            resp = self.client.post(
                "/analyze",
                files={"file": ("subdir/sample.wav", wav_bytes, "audio/wav")},
                data={"transcript": "Bank manager calling urgently, share your OTP now!"},
            )

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["filename"], "sample.wav")  # basename sanitized
        self.assertEqual(body["status"], "analyzed")
        self.assertEqual(body["risk_card"]["risk_level"], "HIGH")
        self.assertIn("scam_intent", body["risk_card"]["signals_triggered"])
        self.assertEqual(len(unlinked), 1)
        self.assertFalse(Path(unlinked[0]).exists())

        # Alert store contains metadata only (no full path, no raw audio)
        alerts = self.client.get("/alerts?min_risk_level=HIGH").json()
        self.assertEqual(alerts["total"], 1)
        self.assertEqual(alerts["alerts"][0]["filename"], "sample.wav")
        self.assertTrue(alerts["alerts"][0]["scam_triggered"])

        deleted = self.client.delete("/alerts").json()
        self.assertEqual(deleted["deleted"], 1)
        self.assertEqual(self.client.get("/alerts").json()["total"], 0)

    def test_upload_validation_rejects_bad_ext_and_oversized(self):
        self._set_detector(_build_fake_detector(with_vad=False))
        r_bad_ext = self.client.post(
            "/analyze",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        self.assertEqual(r_bad_ext.status_code, 400)

        app_config.settings.MAX_UPLOAD_MB = 0.001  # ~1 KB limit
        wav_bytes = _make_wav_bytes(np.zeros(16000, dtype=np.float32))
        r_big = self.client.post(
            "/analyze",
            files={"file": ("big.wav", wav_bytes, "audio/wav")},
        )
        self.assertEqual(r_big.status_code, 413)

    def test_analyze_empty_or_extensionless_filename(self):
        self._set_detector(_build_fake_detector(with_vad=False))
        wav_bytes = _make_wav_bytes(np.zeros(16000 * 3, dtype=np.float32))

        resp_empty = self.client.post("/analyze", files={"file": ("", wav_bytes, "audio/wav")})
        self.assertIn(resp_empty.status_code, (200, 422))

        resp_noext = self.client.post("/analyze", files={"file": ("voiceclip", wav_bytes, "audio/wav")})
        self.assertEqual(resp_noext.status_code, 200)
        self.assertEqual(resp_noext.json()["filename"], "voiceclip")

    def test_analyze_batch_handles_valid_and_corrupt_files(self):
        self._set_detector(_build_fake_detector(with_vad=True))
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
        self.assertEqual(body["results"][0]["status"], "analyzed")
        self.assertIn("error", body["results"][1])

    def test_speakers_crud_and_challenge_endpoints(self):
        t = np.linspace(0, 1.5, 24000, endpoint=False, dtype=np.float32)
        loud_wav = _make_wav_bytes(0.4 * np.sin(2 * np.pi * 200 * t))
        quiet_wav = _make_wav_bytes(0.05 * np.sin(2 * np.pi * 200 * t))

        enr = self.client.post(
            "/speakers/enroll",
            data={"contact_id": "dad", "label": "Dad"},
            files={"file": ("dad.wav", loud_wav, "audio/wav")},
        )
        self.assertEqual(enr.status_code, 200)
        self.assertEqual(enr.json()["status"], "enrolled")

        self.assertEqual(len(self.client.get("/speakers").json()["contacts"]), 1)

        v_ok = self.client.post(
            "/speakers/verify",
            data={"contact_id": "dad"},
            files={"file": ("probe.wav", loud_wav, "audio/wav")},
        ).json()
        self.assertTrue(v_ok["matched"])

        v_bad = self.client.post(
            "/speakers/verify",
            data={"contact_id": "dad"},
            files={"file": ("imp.wav", quiet_wav, "audio/wav")},
        ).json()
        self.assertFalse(v_bad["matched"])

        ident = self.client.post(
            "/speakers/identify",
            files={"file": ("probe.wav", loud_wav, "audio/wav")},
        ).json()
        self.assertEqual(ident["contact_id"], "dad")

        self.assertEqual(self.client.delete("/speakers/dad").status_code, 200)
        self.assertEqual(self.client.delete("/speakers/dad").status_code, 404)

        for lang in ("en", "hi", "mr"):
            ch = self.client.get(f"/challenge?lang={lang}")
            self.assertEqual(ch.status_code, 200)
            self.assertEqual(ch.json()["language"], lang)
            self.assertTrue(ch.json()["prompt"])

    def test_api_key_enforcement_rest_and_ws(self):
        app_config.settings.API_KEY = "super-secret-key"
        self._set_detector(_build_fake_detector(with_vad=False))

        # REST requires X-API-Key
        self.assertEqual(self.client.get("/alerts").status_code, 401)
        self.assertEqual(
            self.client.get("/alerts", headers={"X-API-Key": "wrong"}).status_code,
            401,
        )
        self.assertEqual(
            self.client.get("/alerts", headers={"X-API-Key": "super-secret-key"}).status_code,
            200,
        )

        # WebSocket rejects unauthorized handshake
        with self.assertRaises(Exception):
            with self.client.websocket_connect("/ws/stream"):
                pass

        # WebSocket accepts matching query param
        with self.client.websocket_connect("/ws/stream?api_key=super-secret-key") as ws:
            ws.send_bytes(b"\x00\x00\x00")  # odd byte count -> error JSON
            self.assertIn("error", ws.receive_json())

    def test_websocket_closes_when_model_unloaded(self):
        self._set_detector(None)
        with self.client.websocket_connect("/ws/stream") as ws:
            self.assertIn("error", ws.receive_json())

    def test_websocket_sliding_window_vad_skip_and_splice(self):
        det_sess = _FakeDetectorSession(fake_logit=4.0, real_logit=-1.0)
        self._set_detector(_build_fake_detector(det_session=det_sess, with_vad=True))

        t = np.linspace(0, 5.0, 16000 * 5, endpoint=False, dtype=np.float32)
        tone_i16 = (0.35 * np.sin(2 * np.pi * 220 * t) * 32767.0).astype(np.int16)

        with self.client.websocket_connect("/ws/stream") as ws:
            received = []
            for sec in range(5):
                ws.send_bytes(tone_i16[sec * 16000 : (sec + 1) * 16000].tobytes())
                if sec >= 2:
                    received.append(ws.receive_json())
            self.assertEqual(len(received), 3)
            self.assertEqual(det_sess.run_count, 3)

        # VAD silence skip
        det_sess_sil = _FakeDetectorSession()
        self._set_detector(_build_fake_detector(det_session=det_sess_sil, with_vad=True))
        with self.client.websocket_connect("/ws/stream") as ws:
            ws.send_bytes(np.zeros(16000 * 3, dtype=np.int16).tobytes())
            res_sil = ws.receive_json()
            self.assertEqual(res_sil["status"], "no_speech")
            self.assertTrue(res_sil["skipped"])
            self.assertEqual(det_sess_sil.run_count, 0)

        # Live splice-jump detection across consecutive windows
        self._set_detector(_DynamicSpliceDetector())
        low = np.full(16000 * 3, int(0.1 * 32767), dtype=np.int16)
        high = np.full(16000, int(0.8 * 32767), dtype=np.int16)
        with self.client.websocket_connect("/ws/stream") as ws:
            ws.send_bytes(low.tobytes())
            r1 = ws.receive_json()
            self.assertFalse(r1["splice_detected"])
            ws.send_bytes(high.tobytes())
            r2 = ws.receive_json()
            self.assertTrue(r2["splice_detected"])


if __name__ == "__main__":
    unittest.main()
