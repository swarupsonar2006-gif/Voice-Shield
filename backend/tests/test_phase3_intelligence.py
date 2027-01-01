"""
Unit tests for Phase 3 — 3-Signal Intelligence Engine:
  - speaker_verify.py (CAM++ voiceprint store + cosine similarity + verification)
  - scam_intent.py    (en / Hinglish / Hindi / Marathi scam & urgency scoring)
  - fusion.py         (dynamic renormalization, anti-bypass floors, splice detection)
  - analyze_pipeline.py (unified end-to-end risk card)
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
ML_SCRIPTS_DIR = REPO_ROOT / "ml" / "scripts"
if str(ML_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(ML_SCRIPTS_DIR))

import analyze_pipeline
import fusion
import inference
import scam_intent
import speaker_verify


class _FakeSpeakerExtractor:
    """Maps simple sine-like or vector inputs deterministically to 4-D embeddings."""

    def __init__(self, mapping):
        self.mapping = mapping

    def extract(self, audio, sample_rate=16000):
        arr = np.asarray(audio, dtype=np.float32)
        key = int(round(float(arr[0]) * 100))
        return np.asarray(self.mapping[key], dtype=np.float32)


class TestSpeakerVerify(unittest.TestCase):
    def test_cosine_similarity_and_risk_mapping(self):
        self.assertAlmostEqual(speaker_verify.cosine_similarity([1, 0], [1, 0]), 1.0, places=5)
        self.assertAlmostEqual(speaker_verify.cosine_similarity([1, 0], [0, 1]), 0.0, places=5)
        self.assertAlmostEqual(speaker_verify.cosine_similarity([1, 0], [-1, 0]), -1.0, places=5)
        self.assertEqual(speaker_verify.cosine_similarity([0, 0], [1, 0]), 0.0)

        self.assertEqual(speaker_verify.similarity_to_risk(0.92, 0.50), 0.0)
        self.assertAlmostEqual(speaker_verify.similarity_to_risk(0.50, 0.50), 0.5, places=4)
        self.assertEqual(speaker_verify.similarity_to_risk(0.10, 0.50), 1.0)

    def test_enroll_verify_identify_and_embedding_only_storage(self):
        ext = _FakeSpeakerExtractor(
            {
                10: [1.0, 0.0, 0.0, 0.0],   # Dad enrollment
                11: [0.98, 0.2, 0.0, 0.0],  # Dad real call (~0.98 sim)
                20: [0.0, 1.0, 0.0, 0.0],   # Mom enrollment
                90: [0.0, 0.0, 1.0, 0.0],   # Stranger / impostor (~0.0 sim)
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            store_path = Path(tmp) / "voiceprints.json"
            verifier = speaker_verify.SpeakerVerifier(store_path=store_path, extractor=ext, match_threshold=0.50)

            enr = verifier.enroll("dad", np.array([0.10], dtype=np.float32), label="Dad")
            self.assertEqual(enr["status"], "enrolled")
            self.assertEqual(enr["embedding_dim"], 4)
            verifier.enroll("mom", np.array([0.20], dtype=np.float32), label="Mom")

            # Confirm store contains ONLY embedding metadata (no raw audio keys)
            raw_json = json.loads(store_path.read_text(encoding="utf-8"))
            self.assertEqual(set(raw_json["dad"].keys()), {"contact_id", "label", "embedding_dim", "embedding"})

            # Verify matching voice
            v_ok = verifier.verify("dad", np.array([0.11], dtype=np.float32))
            self.assertTrue(v_ok["matched"])
            self.assertGreater(v_ok["similarity"], 0.95)
            self.assertEqual(v_ok["risk_score"], 0.0)

            # Verify impostor
            v_bad = verifier.verify("dad", np.array([0.90], dtype=np.float32))
            self.assertFalse(v_bad["matched"])
            self.assertEqual(v_bad["similarity"], 0.0)
            self.assertEqual(v_bad["risk_score"], 1.0)

            # Identify picks Dad on Dad's second sample
            ident = verifier.identify(np.array([0.11], dtype=np.float32))
            self.assertEqual(ident["contact_id"], "dad")
            self.assertTrue(ident["matched"])

            # Missing contact
            self.assertEqual(verifier.verify("boss", np.array([0.11], dtype=np.float32))["status"], "contact_not_found")

    def test_unavailable_graceful_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            verifier = speaker_verify.SpeakerVerifier(
                model_path=Path(tmp) / "missing.onnx",
                store_path=Path(tmp) / "vp.json",
            )
            self.assertFalse(verifier.available)
            self.assertEqual(verifier.enroll("dad", np.zeros(100))["status"], "unavailable")
            self.assertEqual(verifier.verify("dad", np.zeros(100))["status"], "unavailable")


class TestScamIntent(unittest.TestCase):
    def test_multilingual_scam_detection(self):
        cases = [
            (
                "Hello, this is your bank manager calling urgently. Please share your OTP immediately to avoid account suspension.",
                {"credential_theft", "authority_impersonation"},
                True,
            ),
            (
                "Beta accident hua hai, turant UPI se paise bhejo, kisi ko mat batana.",
                {"emergency_panic", "urgent_payment", "secrecy_pressure"},
                True,
            ),
            (
                "मैं बैंक मैनेजर बोल रहा हूँ, तुरंत ओटीपी बताओ वरना खाता बंद हो जाएगा।",
                {"authority_impersonation", "credential_theft"},
                True,
            ),
            (
                "अपघात झाला आहे लगेच पैसे पाठवा आणि कोणाला सांगू नका.",
                {"emergency_panic", "urgent_payment", "secrecy_pressure"},
                True,
            ),
            (
                "You are under digital arrest by cyber cell. Do not disconnect the call.",
                {"authority_impersonation", "secrecy_pressure"},
                False,
            ),
        ]
        for text, expected_cats, expect_urgent in cases:
            res = scam_intent.analyze_text(text)
            self.assertTrue(res["triggered"], f"Should trigger on: {text}")
            self.assertTrue(expected_cats.issubset(set(res["categories"])), f"Missing cats in {res}")
            self.assertEqual(res["urgency_detected"], expect_urgent)
            self.assertGreaterEqual(res["score"], 0.65)

    def test_benign_and_word_boundary_safety(self):
        benign = scam_intent.analyze_text("Please finish your homework urgently before dinner tonight.")
        self.assertFalse(benign["triggered"])
        self.assertEqual(benign["score"], 0.0)
        self.assertTrue(benign["urgency_detected"])  # urgency alone does NOT trigger risk

        substrings = scam_intent.analyze_text("I opened Photoshop to draw cupid and backup my photos.")
        self.assertFalse(substrings["triggered"])
        self.assertEqual(substrings["categories"], [])

        empty = scam_intent.analyze_text("   ")
        self.assertEqual(empty["status"], "empty_text")
        self.assertEqual(empty["score"], 0.0)

    def test_analyzer_with_custom_transcriber_and_unconfigured(self):
        unconf = scam_intent.ScamIntentAnalyzer()
        self.assertEqual(unconf.analyze_audio("dummy.wav")["status"], "asr_unavailable")

        analyzer = scam_intent.ScamIntentAnalyzer(
            transcriber=lambda path: "Share your OTP right now, account blocked!"
        )
        res = analyzer.analyze_audio("dummy.wav")
        self.assertEqual(res["status"], "analyzed")
        self.assertEqual(res["asr_backend"], "custom")
        self.assertTrue(res["triggered"])


class TestRiskFusion(unittest.TestCase):
    def test_all_safe_returns_low(self):
        card = fusion.fuse_signals(
            spoof_score=0.05,
            speaker_result={"status": "verified", "label": "Dad", "similarity": 0.90, "matched": True, "risk_score": 0.0},
            scam_result=scam_intent.analyze_text("Hey, I'll reach home by 7 pm."),
            window_scores=[0.04, 0.05, 0.06],
        )
        self.assertEqual(card["risk_level"], "LOW")
        self.assertLess(card["risk_score"], 20)
        self.assertEqual(card["signals_triggered"], [])
        self.assertFalse(card["splice_detected"])

    def test_real_human_bank_scammer_escalated_to_high(self):
        scam_res = scam_intent.analyze_text(
            "This is the bank manager, share your OTP immediately or account blocked."
        )
        card = fusion.fuse_signals(spoof_score=0.05, scam_result=scam_res)
        self.assertEqual(card["risk_level"], "HIGH")
        self.assertGreaterEqual(card["risk_score"], 65)
        self.assertIn("high_scam_intent_floor", card["escalation_rules"])
        self.assertIn("scam_intent", card["signals_triggered"])

    def test_silent_deepfake_and_impersonation_floors(self):
        card_df = fusion.fuse_signals(spoof_score=0.95)
        self.assertEqual(card_df["effective_weights"], {"spoof": 1.0})
        self.assertEqual(card_df["risk_level"], "HIGH")
        self.assertGreaterEqual(card_df["risk_score"], 70)

        card_imp = fusion.fuse_signals(
            spoof_score=0.10,
            speaker_result={"status": "verified", "label": "Mom", "similarity": 0.12, "matched": False, "risk_score": 1.0},
            scam_result={"status": "analyzed", "score": 0.45, "triggered": True, "categories": ["urgent_payment"], "matched_phrases": ["upi"], "urgency_detected": False, "reasons": ["Demands urgent money"]},
        )
        self.assertEqual(card_imp["risk_level"], "HIGH")
        self.assertGreaterEqual(card_imp["risk_score"], 75)
        self.assertIn("impersonation_plus_scam_floor", card_imp["escalation_rules"])

    def test_splice_jump_boosts_score_and_records_timestamps(self):
        card = fusion.fuse_signals(
            spoof_score=0.35,
            window_scores=[None, 0.10, 0.12, 0.90, 0.88],
            hop_seconds=1.0,
        )
        self.assertTrue(card["splice_detected"])
        self.assertEqual(card["splice_window_indices"], [3])
        self.assertEqual(card["splice_timestamps_s"], [3.0])
        self.assertEqual(card["risk_score"], 45)  # 35 + 10 splice bonus
        self.assertEqual(card["risk_level"], "MEDIUM")

    def test_empty_signals_returns_zero_low(self):
        card = fusion.fuse_signals()
        self.assertEqual(card["risk_score"], 0)
        self.assertEqual(card["risk_level"], "LOW")
        self.assertEqual(card["signals_available"], [])

    def test_real_end_to_end_pipeline_smoke_if_available(self):
        aasist_path = REPO_ROOT / "ml" / "models" / "pretrained" / "aasist-l.onnx"
        silero_path = REPO_ROOT / "ml" / "models" / "pretrained" / "silero_vad.onnx"
        sample_clip = REPO_ROOT / "ml" / "data" / "fake" / "sample_tts_scam.wav"
        if not (aasist_path.exists() and silero_path.exists() and sample_clip.exists()):
            self.skipTest("Local AASIST-L / Silero / sample clip not present (expected in CI).")

        det = inference.VoiceShieldDetector.from_preset(
            "aasist-l",
            str(aasist_path),
            vad_model_path=str(silero_path),
        )
        report = analyze_pipeline.analyze_call_audio(
            audio_path=str(sample_clip),
            detector=det,
            transcript="Hello, this is your bank manager calling urgently. Please share your OTP immediately to avoid account suspension.",
        )
        card = report["risk_card"]
        self.assertEqual(card["risk_level"], "HIGH")
        self.assertGreaterEqual(card["risk_score"], 90)
        self.assertEqual(set(card["signals_triggered"]), {"spoof", "scam_intent"})


if __name__ == "__main__":
    unittest.main()
