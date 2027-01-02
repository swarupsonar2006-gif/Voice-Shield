"""
Live anti-AI liveness challenge endpoint (en / hi / mr).
"""

from fastapi import APIRouter, Query

from app.models.schemas import ChallengeResponse
from app.services.challenge import generate_challenge


router = APIRouter(tags=["prevention"])


@router.get("/challenge", response_model=ChallengeResponse)
async def get_liveness_challenge(
    lang: str = Query(default="en", description="Language code: en, hi, or mr"),
):
    """Generate a random anti-AI challenge prompt to test suspected callers."""
    return generate_challenge(lang=lang)
