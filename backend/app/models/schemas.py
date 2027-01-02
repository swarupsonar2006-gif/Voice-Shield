"""
Voice Shield — Pydantic v2 API Schemas
"""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


RiskLevel = Literal["LOW", "MEDIUM", "HIGH"]


class RiskCard(BaseModel):
    risk_score: int = Field(ge=0, le=100)
    risk_level: RiskLevel
    signals_available: List[str] = Field(default_factory=list)
    signals_triggered: List[str] = Field(default_factory=list)
    escalation_rules: List[str] = Field(default_factory=list)
    effective_weights: Dict[str, float] = Field(default_factory=dict)
    signal_breakdown: Dict[str, Any] = Field(default_factory=dict)
    splice_detected: bool = False
    splice_window_indices: List[int] = Field(default_factory=list)
    splice_timestamps_s: List[float] = Field(default_factory=list)
    reasons: List[str] = Field(default_factory=list)
    recommended_actions: List[str] = Field(default_factory=list)


class AlertRecord(BaseModel):
    id: int
    created_at: str
    source: str
    filename: Optional[str] = None
    risk_score: int
    risk_level: RiskLevel
    spoof_score: Optional[float] = None
    speaker_matched: Optional[bool] = None
    scam_triggered: bool = False
    splice_detected: bool = False
    signals_triggered: List[str] = Field(default_factory=list)
    reasons: List[str] = Field(default_factory=list)


class ChallengeResponse(BaseModel):
    challenge_id: str
    language: str
    challenge_type: str
    prompt: str
    instruction: str
    what_to_watch_for: str
    safe_word_tip: str


class SpeakerContact(BaseModel):
    contact_id: str
    label: str
    embedding_dim: int
