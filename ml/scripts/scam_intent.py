"""
Voice Shield — Signal C: Multilingual Scam-Script & Urgency Intent Engine

Runs 100% offline and free:
  - Optional ASR backends:
      1. sherpa-onnx + AI4Bharat IndicConformer INT8 (hi/mr mobile-friendly NeMo CTC, MIT)
      2. openai-whisper (optional local desktop fallback)
      3. Injectable transcriber callable (testing / custom ASR)
  - Multilingual scam-pattern & urgency scorer covering:
      * English
      * Romanized Hinglish / Marathi-English
      * Devanagari Hindi (हिंदी) & Marathi (मराठी)

Catches REAL HUMAN scammers (e.g., "digital arrest", OTP theft, bank-officer vishing)
who would score ~0% fake on deepfake-only detectors.
"""

import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union


# Category weights sum above 1.0 so multi-category scams saturate cleanly at 1.0.
SCAM_CATEGORIES: Dict[str, Dict[str, Any]] = {
    "credential_theft": {
        "weight": 0.45,
        "label": "Requests OTP / PIN / credentials",
        "phrases": [
            "otp", "one time password", "pin number", "upi pin", "cvv", "atm pin",
            "password", "passcode", "verification code", "security code", "share code",
            "share your otp", "tell me the otp", "otp batao", "otp bhejo", "otp sanga",
            "otp सांगा", "ओटीपी", "पिन नंबर", "यूपीआई पिन", "पासवर्ड", "कोड सांगा",
            "कोड बताओ", "वेरिफिकेशन कोड",
        ],
    },
    "urgent_payment": {
        "weight": 0.40,
        "label": "Demands urgent money / UPI transfer",
        "phrases": [
            "upi", "gpay", "google pay", "phonepe", "paytm", "transfer money",
            "send money", "bank transfer", "wire transfer", "pay now", "bail money",
            "ransom", "fine amount", "penalty", "paise bhejo", "paise transfer",
            "paise pathva", "paisa bhejo", "turant paise", "lagech paise",
            "पैसे भेजो", "पैसे पाठवा", "पैसे ट्रांसफर", "यूपीआई", "रुपये भेजो",
            "जमानत", "जुर्माना", "दंड भरा",
        ],
    },
    "authority_impersonation": {
        "weight": 0.35,
        "label": "Claims bank / police / government authority",
        "phrases": [
            "bank manager", "rbi", "reserve bank", "cbi", "enforcement directorate",
            "cyber cell", "cyber crime", "police station", "customs officer",
            "income tax", "narcotics", "digital arrest", "account suspension",
            "account suspend", "account blocked", "account freeze", "account frozen",
            "sim block", "sim card block", "legal action", "arrest warrant",
            "khata band", "खाता बंद", "खाते बंद", "बैंक मैनेजर", "बँक मॅनेजर",
            "डिजिटल अरेस्ट", "पुलिस", "पोलीस", "साइबर सेल", "सायबर सेल",
            "वॉरंट", "अकाउंट ब्लॉक", "खाते गोठवले",
        ],
    },
    "emergency_panic": {
        "weight": 0.35,
        "label": "Uses medical / accident / arrest panic pretext",
        "phrases": [
            "accident", "hospital", "icu", "emergency", "critical condition",
            "kidnapped", "arrested", "police custody", "jail", "bleeding",
            "tera beta", "tumhara beta", "your son", "your daughter",
            "अपघात", "दुर्घटना", "अस्पताल", "रुग्णालय", "हॉस्पिटल",
            "गिरफ्तार", "अटक", "जेल", "किडनैप", "अपहरण",
        ],
    },
    "secrecy_pressure": {
        "weight": 0.30,
        "label": "Pressures victim to stay quiet or stay on the call",
        "phrases": [
            "don't tell anyone", "do not tell anyone", "keep this secret",
            "stay on the call", "don't hang up", "do not disconnect",
            "don't cut the call", "video call only", "don't inform police",
            "kisi ko mat batana", "konalach sangu naka", "call mat kaatna",
            "call cut mat karo", "किसी को मत बताना", "कोणाला सांगू नका",
            "कॉल मत काटना", "कॉल कट करू नका",
        ],
    },
    "kyc_remote_access": {
        "weight": 0.40,
        "label": "KYC update / remote-access app lure",
        "phrases": [
            "kyc", "update kyc", "pan card update", "anydesk", "teamviewer",
            "rustdesk", "quicksupport", "screen share", "share your screen",
            "install apk", "download app", "click the link", "केवायसी", "केवाईसी",
            "एनीडेस्क", "लिंक पर क्लिक", "लिंकवर क्लिक",
        ],
    },
}

# Urgency terms amplify risk ONLY when at least one scam category also matches.
# This prevents benign lines like "Finish homework urgently" from flagging as HIGH.
URGENCY_TERMS: List[str] = [
    "urgent", "urgently", "immediately", "right now", "asap", "within 10 minutes",
    "within 5 minutes", "today itself", "last warning", "final notice",
    "abhi", "turant", "jaldi", "fatafat", "lagech", "tattkal",
    "लगेच", "तुरंत", "जल्दी", "अभी", "तातडीने", "तात्काळ", "अंतिम सूचना",
]

# Short ASCII abbreviations require word-boundary matching to avoid substring false positives
_WORD_BOUNDARY_TERMS = {"otp", "upi", "cvv", "rbi", "cbi", "icu", "kyc", "apk"}


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def _phrase_present(norm_text: str, phrase: str) -> bool:
    p = phrase.lower().strip()
    if p in _WORD_BOUNDARY_TERMS:
        return re.search(rf"\b{re.escape(p)}\b", norm_text) is not None
    return p in norm_text


def analyze_text(text: str, language: str = "auto") -> Dict[str, Any]:
    """
    Score a call/voice-note transcript for impersonation scam intent.

    Returns dict containing:
      - score (float in [0.0, 1.0])
      - triggered (bool)
      - categories (list of matched category keys)
      - matched_phrases (list of matched keywords/phrases)
      - urgency_detected (bool)
      - urgency_terms (list)
      - reasons (plain-language descriptions)
    """
    norm = _normalize_text(text)
    if not norm:
        return {
            "status": "empty_text",
            "language": language,
            "score": 0.0,
            "triggered": False,
            "categories": [],
            "matched_phrases": [],
            "urgency_detected": False,
            "urgency_terms": [],
            "reasons": [],
            "transcript": "",
        }

    matched_categories: List[str] = []
    matched_phrases: List[str] = []
    reasons: List[str] = []
    raw_score = 0.0

    for cat_name, cfg in SCAM_CATEGORIES.items():
        hits = [p for p in cfg["phrases"] if _phrase_present(norm, p)]
        if hits:
            matched_categories.append(cat_name)
            matched_phrases.extend(hits)
            reasons.append(f"{cfg['label']} ({', '.join(hits[:3])})")
            raw_score += float(cfg["weight"])

    urgency_hits = [u for u in URGENCY_TERMS if _phrase_present(norm, u)]
    urgency_detected = bool(urgency_hits)
    # Urgency bonus applies ONLY when paired with a concrete scam category
    if urgency_detected and matched_categories:
        raw_score += 0.15
        reasons.append(f"Urgency pressure detected ({', '.join(urgency_hits[:3])})")

    score = float(min(1.0, round(raw_score, 4)))
    return {
        "status": "analyzed",
        "language": language,
        "score": score,
        "triggered": bool(score >= 0.35),
        "categories": matched_categories,
        "matched_phrases": sorted(set(matched_phrases)),
        "urgency_detected": urgency_detected,
        "urgency_terms": sorted(set(urgency_hits)),
        "reasons": reasons,
        "transcript": text.strip(),
    }


def _make_sherpa_indic_transcriber(
    model_path: Path,
    tokens_path: Path,
    num_threads: int = 2,
) -> Callable[[str], str]:
    """Create an offline sherpa-onnx NeMo CTC transcriber (e.g. IndicConformer INT8)."""
    import sherpa_onnx
    import soundfile as sf

    recognizer = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
        model=str(model_path),
        tokens=str(tokens_path),
        num_threads=num_threads,
    )

    def _transcribe(audio_path: str) -> str:
        samples, rate = sf.read(audio_path, dtype="float32", always_2d=True)
        mono = samples.mean(axis=1)
        stream = recognizer.create_stream()
        stream.accept_waveform(rate, mono)
        recognizer.decode_stream(stream)
        return (stream.result.text or "").strip()

    return _transcribe


class ScamIntentAnalyzer:
    """Combines optional offline ASR with multilingual scam-intent scoring."""

    def __init__(
        self,
        transcriber: Optional[Callable[[str], str]] = None,
        indic_model_path: Optional[Union[str, Path]] = None,
        indic_tokens_path: Optional[Union[str, Path]] = None,
        whisper_model_name: Optional[str] = None,
        num_threads: int = 2,
    ):
        self.transcriber = transcriber
        self.backend_name = "custom" if transcriber is not None else None
        self.unavailable_reason: Optional[str] = None

        if self.transcriber is None and indic_model_path and indic_tokens_path:
            mp, tp = Path(indic_model_path), Path(indic_tokens_path)
            if mp.exists() and tp.exists():
                try:
                    self.transcriber = _make_sherpa_indic_transcriber(mp, tp, num_threads=num_threads)
                    self.backend_name = "sherpa_indicconformer"
                except ImportError:
                    self.unavailable_reason = "sherpa-onnx not installed (pip install sherpa-onnx)"
            else:
                self.unavailable_reason = f"IndicConformer files missing: {mp}, {tp}"

        if self.transcriber is None and whisper_model_name:
            try:
                import whisper

                model = whisper.load_model(whisper_model_name)

                def _whisper_tx(audio_path: str) -> str:
                    out = model.transcribe(audio_path, fp16=False)
                    return (out.get("text") or "").strip()

                self.transcriber = _whisper_tx
                self.backend_name = f"whisper_{whisper_model_name}"
            except ImportError:
                self.unavailable_reason = "openai-whisper not installed"

        if self.transcriber is None and self.unavailable_reason is None:
            self.unavailable_reason = "No ASR backend configured; pass transcript text directly."

    def analyze_transcript(self, text: str, language: str = "auto") -> Dict[str, Any]:
        return analyze_text(text, language=language)

    def analyze_audio(self, audio_path: Union[str, Path], language: str = "auto") -> Dict[str, Any]:
        if self.transcriber is None:
            return {
                "status": "asr_unavailable",
                "reason": self.unavailable_reason,
                "score": 0.0,
                "triggered": False,
                "categories": [],
                "reasons": [],
                "transcript": "",
            }
        transcript = self.transcriber(str(audio_path))
        result = analyze_text(transcript, language=language)
        result["asr_backend"] = self.backend_name
        return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Analyze scam intent in text or audio")
    parser.add_argument("--text", default=None, help="Transcript text to score")
    parser.add_argument("--audio", default=None, help="Audio file to transcribe and score")
    parser.add_argument("--whisper", default=None, help="Optional Whisper model size (e.g. tiny, base)")
    parser.add_argument("--indic-model", default=None, help="Path to IndicConformer model.int8.onnx")
    parser.add_argument("--indic-tokens", default=None, help="Path to IndicConformer tokens.txt")
    parser.add_argument("--lang", default="auto")
    args = parser.parse_args()

    if args.text is not None:
        print(json.dumps(analyze_text(args.text, language=args.lang), indent=2, ensure_ascii=False))
    elif args.audio is not None:
        analyzer = ScamIntentAnalyzer(
            indic_model_path=args.indic_model,
            indic_tokens_path=args.indic_tokens,
            whisper_model_name=args.whisper,
        )
        print(json.dumps(analyzer.analyze_audio(args.audio, language=args.lang), indent=2, ensure_ascii=False))
    else:
        parser.error("Provide --text or --audio")
