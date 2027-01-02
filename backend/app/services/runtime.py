"""
Voice Shield — Runtime Container & Safe Upload Helper
Initializes detector, speaker verifier, scam-intent analyzer, and alert store once.
"""

import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

from fastapi import HTTPException, Request, UploadFile, status

from app.core.config import settings
from app.services.alert_store import AlertStore


ml_scripts_dir = str(settings.ml_scripts_dir)
if ml_scripts_dir not in sys.path:
    sys.path.insert(0, ml_scripts_dir)


@dataclass
class AppRuntime:
    detector: Optional[object] = None
    speaker_verifier: Optional[object] = None
    scam_analyzer: Optional[object] = None
    alert_store: Optional[AlertStore] = None


def init_runtime() -> AppRuntime:
    """Load ML components and metadata-only alert store on API startup."""
    from inference import VoiceShieldDetector
    from scam_intent import ScamIntentAnalyzer
    from speaker_verify import SpeakerVerifier

    alert_store = AlertStore(settings.resolved_alerts_db_path)

    model_path = settings.resolved_model_path
    vad_path = settings.resolved_vad_model_path
    detector = None
    try:
        overrides = {
            "threshold": settings.DETECTION_THRESHOLD,
            "decision_strategy": settings.DECISION_STRATEGY,
            "vad_model_path": str(vad_path) if vad_path.exists() else None,
            "vad_threshold": settings.VAD_THRESHOLD,
            "min_speech_ratio": settings.VAD_MIN_SPEECH_RATIO,
            "use_vad": settings.VAD_ENABLED,
        }
        if settings.MODEL_PRESET:
            detector = VoiceShieldDetector.from_preset(
                settings.MODEL_PRESET,
                str(model_path),
                **overrides,
            )
        else:
            detector = VoiceShieldDetector(
                str(model_path),
                spoof_index=settings.SPOOF_INDEX,
                apply_zscore=settings.APPLY_ZSCORE,
                pad_mode=settings.PAD_MODE,
                **overrides,
            )
        print("🛡️  Voice Shield API ready!")
    except FileNotFoundError:
        print(f"⚠️  Model not found at {model_path}. Download via ml/scripts/download_model.py")

    speaker_verifier = SpeakerVerifier(
        model_path=settings.resolved_speaker_model_path,
        store_path=settings.resolved_voiceprints_path,
        match_threshold=settings.SPEAKER_MATCH_THRESHOLD,
    )

    scam_analyzer = ScamIntentAnalyzer(
        whisper_model_name=settings.WHISPER_MODEL.strip() or None,
    )

    return AppRuntime(
        detector=detector,
        speaker_verifier=speaker_verifier,
        scam_analyzer=scam_analyzer,
        alert_store=alert_store,
    )


def get_runtime(request: Request) -> AppRuntime:
    runtime = getattr(request.app.state, "runtime", None)
    if runtime is None:
        runtime = AppRuntime(alert_store=AlertStore(settings.resolved_alerts_db_path))
        request.app.state.runtime = runtime
    return runtime


async def save_validated_upload(upload: UploadFile) -> Tuple[str, str]:
    """
    Validate file extension & enforce MAX_UPLOAD_MB while streaming to a temp file.
    Returns (tmp_path, safe_filename). Caller MUST unlink tmp_path in a finally block.
    """
    safe_name = Path(upload.filename or "audio.wav").name or "audio.wav"
    suffix = os.path.splitext(safe_name)[1].lower()
    if suffix and suffix not in {e.lower() for e in settings.ALLOWED_AUDIO_EXTENSIONS}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported audio extension '{suffix}'. Allowed: {settings.ALLOWED_AUDIO_EXTENSIONS}",
        )
    if not suffix:
        suffix = ".wav"

    max_bytes = int(settings.MAX_UPLOAD_MB * 1024 * 1024)
    total = 0
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp_path = tmp.name
    try:
        while True:
            chunk = await upload.read(64 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"Uploaded file exceeds limit of {settings.MAX_UPLOAD_MB} MB",
                )
            tmp.write(chunk)
        tmp.close()
        if total == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded audio file is empty",
            )
        return tmp_path, safe_name
    except Exception:
        tmp.close()
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise
