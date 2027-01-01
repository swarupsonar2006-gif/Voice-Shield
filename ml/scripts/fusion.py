"""
Voice Shield — 3-Signal Risk Fusion & Explainable Alert Card Engine

Combines:
  - Signal A (Spoof / Deepfake): AASIST-L or Dhwani probability in [0.0, 1.0]
  - Signal B (Speaker Mismatch): CAM++ impersonation risk in [0.0, 1.0]
  - Signal C (Scam Intent):      Multilingual scam-script risk in [0.0, 1.0]
  - Splice-Jump Bonus:           Catches short cloned phrases inserted into real speech

Key safety property:
  * Dynamic weight renormalization works even when only 1 or 2 signals exist.
  * Anti-bypass escalation floors catch REAL-HUMAN scammers (low spoof, high scam intent)
    AND silent deepfakes (high spoof, no scam keywords yet).
"""

from typing import Any, Dict, List, Optional


DEFAULT_WEIGHTS: Dict[str, float] = {
    "spoof": 0.45,
    "speaker_mismatch": 0.30,
    "scam_intent": 0.25,
}


def detect_splice_jumps(
    window_scores: Optional[List[Optional[float]]],
    jump_threshold: float = 0.45,
    hop_seconds: float = 1.0,
) -> Dict[str, Any]:
    """Detect sharp jumps between consecutive active speech window scores."""
    if not window_scores:
        return {"splice_detected": False, "indices": [], "timestamps_s": []}

    indices: List[int] = []
    timestamps_s: List[float] = []
    prev_score: Optional[float] = None
    for idx, score in enumerate(window_scores):
        if score is None:
            continue
        if prev_score is not None and abs(float(score) - prev_score) >= jump_threshold:
            indices.append(idx)
            timestamps_s.append(round(idx * hop_seconds, 2))
        prev_score = float(score)

    return {
        "splice_detected": bool(indices),
        "indices": indices,
        "timestamps_s": timestamps_s,
    }


def _risk_level(score_0_100: int) -> str:
    if score_0_100 >= 65:
        return "HIGH"
    if score_0_100 >= 35:
        return "MEDIUM"
    return "LOW"


def _clamp01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def fuse_signals(
    spoof_score: Optional[float] = None,
    speaker_result: Optional[Dict[str, Any]] = None,
    scam_result: Optional[Dict[str, Any]] = None,
    window_scores: Optional[List[Optional[float]]] = None,
    hop_seconds: float = 1.0,
    weights: Optional[Dict[str, float]] = None,
    splice_jump_threshold: float = 0.45,
) -> Dict[str, Any]:
    """
    Produce an explainable Voice Shield risk card (0–100) from any subset of signals.
    """
    base_weights = dict(DEFAULT_WEIGHTS)
    if weights:
        base_weights.update(weights)

    available: Dict[str, float] = {}
    raw_inputs: Dict[str, Any] = {}
    triggered: List[str] = []
    reasons: List[str] = []

    # ── Signal A: Synthetic / Cloned Voice Artifact Score ──
    if spoof_score is not None:
        s_val = _clamp01(float(spoof_score))
        available["spoof"] = s_val
        raw_inputs["spoof"] = round(s_val, 4)
        if s_val >= 0.50:
            triggered.append("spoof")
            reasons.append(f"Synthetic/cloned voice artifacts detected ({s_val:.0%} spoof confidence).")

    # ── Signal B: Trusted-Caller Voiceprint Mismatch ──
    speaker_risk: Optional[float] = None
    if speaker_result and speaker_result.get("status") in ("verified", "identified"):
        speaker_risk = _clamp01(float(speaker_result["risk_score"]))
        available["speaker_mismatch"] = speaker_risk
        raw_inputs["speaker_mismatch"] = {
            "contact": speaker_result.get("label") or speaker_result.get("contact_id"),
            "similarity": speaker_result.get("similarity"),
            "matched": speaker_result.get("matched"),
            "risk_score": round(speaker_risk, 4),
        }
        if not speaker_result.get("matched", True):
            triggered.append("speaker_mismatch")
            label = speaker_result.get("label") or speaker_result.get("contact_id") or "saved contact"
            sim_pct = round(float(speaker_result.get("similarity", 0.0)) * 100)
            reasons.append(
                f"Voice does not match saved voiceprint for '{label}' ({sim_pct}% similarity)."
            )

    # ── Signal C: Multilingual Scam-Script & Urgency Intent ──
    scam_score: Optional[float] = None
    if scam_result and scam_result.get("status") == "analyzed":
        scam_score = _clamp01(float(scam_result["score"]))
        available["scam_intent"] = scam_score
        raw_inputs["scam_intent"] = {
            "score": round(scam_score, 4),
            "categories": scam_result.get("categories", []),
            "matched_phrases": scam_result.get("matched_phrases", []),
            "urgency_detected": scam_result.get("urgency_detected", False),
        }
        if scam_result.get("triggered", scam_score >= 0.35):
            triggered.append("scam_intent")
            scam_reasons = scam_result.get("reasons", [])
            if scam_reasons:
                reasons.extend(scam_reasons)
            else:
                reasons.append(f"Scam/urgency language detected ({scam_score:.0%} risk).")

    # ── Renormalized Weighted Fusion ──
    effective_weights: Dict[str, float] = {}
    if available:
        weight_sum = sum(base_weights.get(k, 0.0) for k in available)
        if weight_sum > 0:
            for k in available:
                effective_weights[k] = round(base_weights.get(k, 0.0) / weight_sum, 4)
            fused_0_1 = sum(available[k] * (base_weights.get(k, 0.0) / weight_sum) for k in available)
        else:
            fused_0_1 = sum(available.values()) / len(available)
    else:
        fused_0_1 = 0.0

    risk_score = int(round(fused_0_1 * 100))

    # ── Anti-Bypass Escalation Floors ──
    escalation_rules: List[str] = []
    if spoof_score is not None and available["spoof"] >= 0.85 and risk_score < 70:
        risk_score = 70
        escalation_rules.append("high_spoof_floor")
    if scam_score is not None and scam_score >= 0.70 and risk_score < 65:
        risk_score = 65
        escalation_rules.append("high_scam_intent_floor")
    if (
        speaker_risk is not None
        and scam_score is not None
        and speaker_risk >= 0.75
        and scam_score >= 0.40
        and risk_score < 75
    ):
        risk_score = 75
        escalation_rules.append("impersonation_plus_scam_floor")

    # ── Splice-Jump Detection ──
    splice = detect_splice_jumps(
        window_scores,
        jump_threshold=splice_jump_threshold,
        hop_seconds=hop_seconds,
    )
    if splice["splice_detected"]:
        risk_score = min(100, risk_score + 10)
        ts_str = ", ".join(f"{t:.1f}s" for t in splice["timestamps_s"])
        reasons.append(
            f"Abrupt acoustic shift detected near {ts_str} (possible spliced real + fake audio)."
        )

    risk_level = _risk_level(risk_score)

    # ── Actionable Anti-Panic Guidance ──
    if risk_level == "HIGH":
        recommended_actions = [
            "Do NOT send money, share OTPs, or install remote-access apps.",
            "Hang up and call the person back using your saved phone number.",
            "If still on the call, ask your family safe word or a random liveness challenge.",
        ]
    elif risk_level == "MEDIUM":
        recommended_actions = [
            "Stay cautious before acting on any urgent request.",
            "Verify identity with a family safe word or a quick callback on a known number.",
        ]
    else:
        recommended_actions = [
            "No impersonation risk signals triggered.",
            "Still never share OTPs, UPI PINs, or bank passwords over a call.",
        ]

    return {
        "risk_score": risk_score,
        "risk_level": risk_level,
        "signals_available": list(available.keys()),
        "signals_triggered": triggered,
        "escalation_rules": escalation_rules,
        "effective_weights": effective_weights,
        "signal_breakdown": raw_inputs,
        "splice_detected": splice["splice_detected"],
        "splice_window_indices": splice["indices"],
        "splice_timestamps_s": splice["timestamps_s"],
        "reasons": reasons,
        "recommended_actions": recommended_actions,
    }
