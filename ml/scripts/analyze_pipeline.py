"""
Voice Shield — Unified 3-Signal Analysis Pipeline (CLI)

Wires together:
  Silero VAD -> Deepfake Detector (AASIST-L / Dhwani)
             -> Optional CAM++ Speaker Verification
             -> Optional Scam Intent (transcript text / IndicConformer / Whisper)
             -> Risk Fusion & Explainable Alert Card
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fusion import fuse_signals
from inference import VoiceShieldDetector
from preprocess import SAMPLE_RATE
from scam_intent import ScamIntentAnalyzer
from speaker_verify import SpeakerVerifier


def analyze_call_audio(
    audio_path: str,
    detector: VoiceShieldDetector,
    speaker_verifier: Optional[SpeakerVerifier] = None,
    contact_id: Optional[str] = None,
    scam_analyzer: Optional[ScamIntentAnalyzer] = None,
    transcript: Optional[str] = None,
    language: str = "auto",
) -> Dict[str, Any]:
    """Run all available signals on an audio file and return a unified risk report."""
    spoof_res = detector.analyze_file(audio_path)
    spoof_score = None if spoof_res["status"] == "no_speech" else float(spoof_res["confidence"])

    speaker_res = None
    if speaker_verifier is not None and speaker_verifier.available:
        speaker_res = (
            speaker_verifier.verify(contact_id, audio_path)
            if contact_id
            else speaker_verifier.identify(audio_path)
        )

    scam_res = None
    if transcript is not None:
        scam_res = (scam_analyzer or ScamIntentAnalyzer()).analyze_transcript(transcript, language=language)
    elif scam_analyzer is not None:
        scam_res = scam_analyzer.analyze_audio(audio_path, language=language)

    hop_seconds = spoof_res.get("hop_samples", 16000) / SAMPLE_RATE
    risk_card = fuse_signals(
        spoof_score=spoof_score,
        speaker_result=speaker_res,
        scam_result=scam_res,
        window_scores=spoof_res.get("window_scores"),
        hop_seconds=hop_seconds,
    )

    return {
        "file": audio_path,
        "risk_card": risk_card,
        "deepfake": spoof_res,
        "speaker": speaker_res,
        "scam_intent": scam_res,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Voice Shield 3-signal pipeline on audio")
    parser.add_argument("model_path", help="Path to ONNX deepfake model")
    parser.add_argument("audio_path", help="Path to audio clip")
    parser.add_argument("--preset", choices=["dhwani", "aasist-l"], default="aasist-l")
    parser.add_argument("--transcript", default=None, help="Optional transcript text for scam intent")
    parser.add_argument("--contact-id", default=None, help="Optional enrolled contact ID to verify")
    parser.add_argument("--whisper", default=None, help="Optional local Whisper model size")
    parser.add_argument("--no-vad", action="store_true")
    args = parser.parse_args()

    det = VoiceShieldDetector.from_preset(args.preset, args.model_path, use_vad=not args.no_vad)
    spk = SpeakerVerifier()
    scam = ScamIntentAnalyzer(whisper_model_name=args.whisper) if args.whisper else None

    report = analyze_call_audio(
        audio_path=args.audio_path,
        detector=det,
        speaker_verifier=spk if spk.available else None,
        contact_id=args.contact_id,
        scam_analyzer=scam,
        transcript=args.transcript,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
