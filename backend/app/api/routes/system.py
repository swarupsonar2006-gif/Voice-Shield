"""
System, health, and runtime configuration endpoints.
"""

from fastapi import APIRouter, Depends

from app.core.security import require_api_key
from app.services.runtime import AppRuntime, get_runtime


router = APIRouter(tags=["system"])


@router.get("/")
async def root(runtime: AppRuntime = Depends(get_runtime)):
    return {
        "service": "Voice Shield API",
        "status": "running",
        "model_loaded": runtime.detector is not None,
    }


@router.get("/health")
async def health(runtime: AppRuntime = Depends(get_runtime)):
    det = runtime.detector
    spk = runtime.speaker_verifier
    return {
        "status": "healthy",
        "model_loaded": det is not None,
        "vad_enabled": (det.vad is not None) if det else False,
        "speaker_verify_ready": bool(spk and spk.available),
        "threshold": det.threshold if det else None,
        "strategy": det.decision_strategy if det else None,
    }


@router.get("/config")
async def get_config(runtime: AppRuntime = Depends(get_runtime)):
    det = runtime.detector
    if det is None:
        return {"error": "Model not loaded"}
    return {
        "threshold": det.threshold,
        "decision_strategy": det.decision_strategy,
        "vad_enabled": det.vad is not None,
        "model": det.model_path.name,
        "input_shape": str(det.input_shape),
        "window_samples": getattr(det, "window_samples", None),
        "spoof_index": getattr(det, "spoof_index", None),
        "apply_zscore": getattr(det, "apply_zscore", None),
    }


@router.post("/config/threshold/{value}", dependencies=[Depends(require_api_key)])
async def set_threshold(value: float, runtime: AppRuntime = Depends(get_runtime)):
    det = runtime.detector
    if det is None:
        return {"error": "Model not loaded"}
    if not 0.0 <= value <= 1.0:
        return {"error": "Threshold must be between 0.0 and 1.0"}
    det.threshold = value
    return {"threshold": det.threshold}
