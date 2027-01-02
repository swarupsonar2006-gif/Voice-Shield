"""
Voice Shield — Live Anti-AI Liveness Challenge Generator (Prevention Layer)

Generates unpredictable challenge-response prompts in English (en), Hindi (hi),
and Marathi (mr) to defeat real-time voice cloning / TTS impersonation bots.
"""

import secrets
import uuid
from typing import Dict, List


_RNG = secrets.SystemRandom()

_TEMPLATES: Dict[str, List[Dict[str, str]]] = {
    "en": [
        {
            "type": "reverse_digits",
            "prompt": "Ask them to immediately say {digits} backwards.",
            "instruction": "Read the numbers out loud right now without pausing.",
            "watch": "Live voice-cloning/TTS pipelines often pause 1.5–4s or misread reversed digits.",
            "safe_word_tip": "Prefer your pre-agreed family safe word when possible.",
        },
        {
            "type": "personal_context",
            "prompt": "Ask a quick unguessable question (e.g., what we ate last night or our pet's nickname).",
            "instruction": "Interrupt them mid-sentence and wait for an immediate natural answer.",
            "watch": "AI callers stall, dodge personal details, or repeat urgent scripts.",
            "safe_word_tip": "Never tell the caller your family safe word first — let them say it.",
        },
        {
            "type": "prosody_switch",
            "prompt": "Ask them to laugh softly, then spell the word '{word}' slowly.",
            "instruction": "Watch for robotic transitions or sudden silence.",
            "watch": "Voice changers break down on laughter, whispering, and sudden speed changes.",
            "safe_word_tip": "If unsure, hang up and call back on the saved contact number.",
        },
    ],
    "hi": [
        {
            "type": "reverse_digits",
            "prompt": "उनसे तुरंत ये अंक उल्टे बोलने को कहें: {digits}",
            "instruction": "बिना रुके अभी ये नंबर बोलकर पूछें।",
            "watch": "लाइव AI वॉइस क्लोन अक्सर 1.5–4 सेकंड रुकता है या उल्टे अंक गलत बोलता है।",
            "safe_word_tip": "संभव हो तो अपने परिवार का पहले से तय सेफ-वर्ड पूछें।",
        },
        {
            "type": "personal_context",
            "prompt": "अचानक कोई निजी सवाल पूछें (जैसे: कल रात खाने में क्या बना था या घर का निकनेम क्या है)।",
            "instruction": "उन्हें बीच में टोककर तुरंत जवाब मांगें।",
            "watch": "नकली कॉलर सवाल टालता है या बार-बार तुरंत पैसे/OTP की बात करता है।",
            "safe_word_tip": "अपना सेफ-वर्ड खुद पहले न बोलें — सामने वाले को बोलने दें।",
        },
    ],
    "mr": [
        {
            "type": "reverse_digits",
            "prompt": "त्यांना लगेच हे अंक उलट क्रमाने सांगायला सांगा: {digits}",
            "instruction": "न थांबता आत्ताच हे अंक विचारून बघा.",
            "watch": "लाइव्ह AI व्हॉइस क्लोन अनेकदा 1.5–4 सेकंद थांबतो किंवा उलट अंक चुकवतो.",
            "safe_word_tip": "शक्य असल्यास तुमच्या कुटुंबाचा ठरलेला सेफ-वर्ड विचारा.",
        },
        {
            "type": "personal_context",
            "prompt": "अचानक एखादा खाजगी प्रश्न विचारा (उदा. काल रात्री जेवणात काय होते किंवा घरातील टोपणनाव).",
            "instruction": "बोलण्याच्या मध्येच प्रश्न विचारून तात्काळ उत्तर घ्या.",
            "watch": "फसवे कॉलर प्रश्न टाळतात आणि घाईने पैसे/OTP मागतात.",
            "safe_word_tip": "शंका असल्यास फोन कट करून सेव्ह केलेल्या नंबरवर पुन्हा कॉल करा.",
        },
    ],
}

_WORDS = ["SHIELD", "MANGO", "RIVER", "LOTUS", "TIGER"]


def generate_challenge(lang: str = "en") -> Dict[str, str]:
    """Generate a random anti-AI liveness challenge for the requested language."""
    key = (lang or "en").lower().strip()
    if key not in _TEMPLATES:
        key = "en"
    tpl = _RNG.choice(_TEMPLATES[key])
    digits = "-".join(str(_RNG.randint(1, 9)) for _ in range(4))
    word = _RNG.choice(_WORDS)
    return {
        "challenge_id": uuid.uuid4().hex[:12],
        "language": key,
        "challenge_type": tpl["type"],
        "prompt": tpl["prompt"].format(digits=digits, word=word),
        "instruction": tpl["instruction"],
        "what_to_watch_for": tpl["watch"],
        "safe_word_tip": tpl["safe_word_tip"],
    }
