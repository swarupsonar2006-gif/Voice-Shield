"""
Trusted-caller speaker verification routes (embedding-only storage).
"""

import os
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from app.core.security import require_api_key
from app.services.runtime import AppRuntime, get_runtime, save_validated_upload


router = APIRouter(prefix="/speakers", tags=["speakers"])


def _require_verifier(runtime: AppRuntime):
    if runtime.speaker_verifier is None:
        raise HTTPException(status_code=503, detail="Speaker verifier not initialized")
    return runtime.speaker_verifier


@router.get("", dependencies=[Depends(require_api_key)])
async def list_speakers(runtime: AppRuntime = Depends(get_runtime)):
    verifier = _require_verifier(runtime)
    return {
        "available": bool(verifier.available),
        "unavailable_reason": getattr(verifier, "unavailable_reason", None),
        "contacts": verifier.store.list_contacts(),
    }


@router.post("/enroll", dependencies=[Depends(require_api_key)])
async def enroll_speaker(
    contact_id: str = Form(...),
    label: Optional[str] = Form(default=None),
    file: UploadFile = File(...),
    runtime: AppRuntime = Depends(get_runtime),
):
    verifier = _require_verifier(runtime)
    tmp_path, _ = await save_validated_upload(file)
    try:
        return verifier.enroll(contact_id, tmp_path, label=label)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


@router.post("/verify", dependencies=[Depends(require_api_key)])
async def verify_speaker(
    contact_id: str = Form(...),
    file: UploadFile = File(...),
    runtime: AppRuntime = Depends(get_runtime),
):
    verifier = _require_verifier(runtime)
    tmp_path, _ = await save_validated_upload(file)
    try:
        return verifier.verify(contact_id, tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


@router.post("/identify", dependencies=[Depends(require_api_key)])
async def identify_speaker(
    file: UploadFile = File(...),
    runtime: AppRuntime = Depends(get_runtime),
):
    verifier = _require_verifier(runtime)
    tmp_path, _ = await save_validated_upload(file)
    try:
        return verifier.identify(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


@router.delete("/{contact_id}", dependencies=[Depends(require_api_key)])
async def delete_speaker(
    contact_id: str,
    runtime: AppRuntime = Depends(get_runtime),
):
    verifier = _require_verifier(runtime)
    deleted = verifier.store.delete(contact_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Contact '{contact_id}' not found")
    return {"deleted": True, "contact_id": contact_id}
