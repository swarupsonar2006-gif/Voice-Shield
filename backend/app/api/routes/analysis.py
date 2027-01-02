"""
Audio analysis (REST + batch), metadata-only alert history, and live WebSocket stream.
"""

import os
from typing import List, Optional

import numpy as np
from fastapi import APIRouter, Depends, File, Form, Query, UploadFile, WebSocket, WebSocketDisconnect

from app.core.config import settings
from app.core.security import require_api_key, verify_ws_api_key
from app.services.runtime import AppRuntime, get_runtime, save_validated_upload


router = APIRouter(tags=["analysis"])


@router.post("/analyze", dependencies=[Depends(require_api_key)])
async def analyze_audio(
    file: UploadFile = File(...),
    transcript: Optional[str] = Form(default=None),
    contact_id: Optional[str] = Form(default=None),
    language: str = Form(default="auto"),
    runtime: AppRuntime = Depends(get_runtime),
):
    """
    Analyze an uploaded audio file with Silero VAD + deepfake detector +
    optional CAM++ speaker verification + optional multilingual scam intent.
    Returns full 3-signal explainable risk card and logs metadata only.
    """
    if runtime.detector is None:
        return {"error": "Model not loaded. Check server logs."}

    from fusion import fuse_signals
    from scam_intent import analyze_text

    tmp_path, safe_name = await save_validated_upload(file)
    try:
        spoof_res = runtime.detector.analyze_file(tmp_path)
        spoof_score = None if spoof_res["status"] == "no_speech" else float(spoof_res["confidence"])

        speaker_res = None
        if runtime.speaker_verifier is not None and runtime.speaker_verifier.available:
            speaker_res = (
                runtime.speaker_verifier.verify(contact_id, tmp_path)
                if contact_id
                else runtime.speaker_verifier.identify(tmp_path)
            )

        scam_res = None
        if transcript:
            scam_res = analyze_text(transcript, language=language)
        elif runtime.scam_analyzer is not None and runtime.scam_analyzer.transcriber is not None:
            scam_res = runtime.scam_analyzer.analyze_audio(tmp_path, language=language)

        hop_seconds = spoof_res.get("hop_samples", int(settings.SAMPLE_RATE * settings.HOP_SECONDS)) / settings.SAMPLE_RATE
        risk_card = fuse_signals(
            spoof_score=spoof_score,
            speaker_result=speaker_res,
            scam_result=scam_res,
            window_scores=spoof_res.get("window_scores"),
            hop_seconds=hop_seconds,
        )

        if runtime.alert_store is not None:
            speaker_matched = (
                speaker_res.get("matched")
                if isinstance(speaker_res, dict) and speaker_res.get("status") in ("verified", "identified")
                else None
            )
            runtime.alert_store.log_alert(
                source="upload",
                risk_card=risk_card,
                filename=safe_name,
                spoof_score=spoof_score,
                speaker_matched=speaker_matched,
            )

        result = dict(spoof_res)
        result["filename"] = safe_name
        result["risk_card"] = risk_card
        result["speaker"] = speaker_res
        result["scam_intent"] = scam_res
        return result
    except Exception as e:
        return {"error": str(e)}
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


@router.post("/analyze/batch", dependencies=[Depends(require_api_key)])
async def analyze_batch(
    files: List[UploadFile] = File(...),
    runtime: AppRuntime = Depends(get_runtime),
):
    """Analyze multiple uploaded audio files in one request."""
    if runtime.detector is None:
        return {"error": "Model not loaded"}

    results = []
    for file in files:
        try:
            tmp_path, safe_name = await save_validated_upload(file)
        except Exception as e:
            results.append({"filename": file.filename or "audio.wav", "error": str(getattr(e, "detail", e))})
            continue
        try:
            res = runtime.detector.analyze_file(tmp_path)
            res["filename"] = safe_name
            results.append(res)
        except Exception as e:
            results.append({"filename": safe_name, "error": str(e)})
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    return {"results": results, "total": len(results)}


@router.get("/alerts", dependencies=[Depends(require_api_key)])
async def list_alerts(
    limit: int = Query(default=50, ge=1, le=500),
    min_risk_level: Optional[str] = Query(default=None),
    runtime: AppRuntime = Depends(get_runtime),
):
    """Return metadata-only alert history (no raw audio is ever stored)."""
    if runtime.alert_store is None:
        return {"alerts": [], "total": 0}
    alerts = runtime.alert_store.list_alerts(limit=limit, min_risk_level=min_risk_level)
    return {"alerts": alerts, "total": len(alerts)}


@router.delete("/alerts", dependencies=[Depends(require_api_key)])
async def clear_alerts(runtime: AppRuntime = Depends(get_runtime)):
    if runtime.alert_store is None:
        return {"deleted": 0}
    return {"deleted": runtime.alert_store.clear_alerts()}


@router.websocket("/ws/stream")
async def websocket_stream(websocket: WebSocket):
    """
    Real-time audio stream analysis over WebSocket.

    Protocol:
        Client sends: raw PCM audio bytes (16-bit signed LE, 16 kHz, mono)
        Server sends: JSON per sliding window (with Silero VAD skip + live splice flag)
    """
    if not verify_ws_api_key(websocket):
        await websocket.close(code=1008)
        return

    await websocket.accept()
    runtime: Optional[AppRuntime] = getattr(websocket.app.state, "runtime", None)
    det = runtime.detector if runtime else None

    if det is None:
        await websocket.send_json({"error": "Model not loaded"})
        await websocket.close()
        return

    from fusion import detect_splice_jumps

    chunk_size = int(getattr(det, "window_samples", settings.SAMPLE_RATE * settings.WINDOW_SECONDS))
    hop_size = max(1, min(chunk_size, int(settings.SAMPLE_RATE * settings.HOP_SECONDS)))
    audio_buffer = np.array([], dtype=np.float32)
    recent_scores: List[Optional[float]] = []

    try:
        while True:
            data = await websocket.receive_bytes()
            if len(data) % 2 != 0:
                await websocket.send_json({"error": "PCM 16-bit payload must have an even byte length"})
                continue

            samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
            audio_buffer = np.concatenate([audio_buffer, samples])

            while len(audio_buffer) >= chunk_size:
                chunk = audio_buffer[:chunk_size]
                audio_buffer = audio_buffer[hop_size:]

                result = dict(det.analyze_stream(chunk))
                recent_scores.append(None if result.get("skipped") else float(result.get("score", 0.0)))
                if len(recent_scores) > 20:
                    recent_scores = recent_scores[-20:]
                splice = detect_splice_jumps(recent_scores[-3:])
                result["splice_detected"] = splice["splice_detected"]
                await websocket.send_json(result)

    except WebSocketDisconnect:
        pass
    except Exception:
        await websocket.close()
