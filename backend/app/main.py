"""
Voice Shield — FastAPI Backend
Real-time voice deepfake detection API with REST + WebSocket support.
"""

from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import numpy as np
import tempfile
import os
import json
import sys

# Add ml/scripts to path for importing our modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'ml', 'scripts'))


# ─── App Lifespan (load model once at startup) ──────────────────────
detector = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the ML model when the server starts, clean up on shutdown."""
    global detector
    from inference import VoiceShieldDetector
    
    model_path = os.environ.get(
        "MODEL_PATH",
        os.path.join(os.path.dirname(__file__), '..', '..', 'ml', 'models', 'pretrained', 'best_model.onnx')
    )
    
    try:
        detector = VoiceShieldDetector(
            model_path=model_path,
            threshold=float(os.environ.get("DETECTION_THRESHOLD", "0.5")),
            decision_strategy=os.environ.get("DECISION_STRATEGY", "average")
        )
        print("🛡️  Voice Shield API ready!")
    except FileNotFoundError:
        print("⚠️  Model not found. Run: python ml/scripts/download_model.py")
        print("    API will start but detection endpoints will fail.")
    
    yield  # Server runs here
    
    # Cleanup
    detector = None
    print("👋 Voice Shield API shutting down.")


# ─── FastAPI App ─────────────────────────────────────────────────────
app = FastAPI(
    title="Voice Shield API",
    description="AI-Powered Real-Time Detection of Voice Cloning Attacks",
    version="0.1.0",
    lifespan=lifespan
)

# CORS — allow Flutter app to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Health Check ────────────────────────────────────────────────────
@app.get("/")
async def root():
    return {
        "service": "Voice Shield API",
        "status": "running",
        "model_loaded": detector is not None
    }


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "model_loaded": detector is not None,
        "threshold": detector.threshold if detector else None,
        "strategy": detector.decision_strategy if detector else None
    }


# ─── File Upload Analysis ───────────────────────────────────────────
@app.post("/analyze")
async def analyze_audio(file: UploadFile = File(...)):
    """
    Upload an audio file for deepfake analysis.
    
    Accepts: WAV, MP3, FLAC, OGG
    Returns: Detection result with per-window scores
    """
    if detector is None:
        return {"error": "Model not loaded. Check server logs."}
    
    # Save uploaded file temporarily
    suffix = os.path.splitext(file.filename)[1] or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name
    
    try:
        result = detector.analyze_file(tmp_path)
        result['filename'] = file.filename
        return result
    except Exception as e:
        return {"error": str(e)}
    finally:
        os.unlink(tmp_path)


# ─── Real-Time WebSocket Stream ─────────────────────────────────────
@app.websocket("/ws/stream")
async def websocket_stream(websocket: WebSocket):
    """
    Real-time audio stream analysis over WebSocket.
    
    Protocol:
        Client sends: raw PCM audio bytes (16-bit, 16kHz, mono)
        Server sends: JSON with detection result for each chunk
    
    The client should send 3-second chunks (48000 samples × 2 bytes = 96000 bytes).
    Smaller chunks will be buffered until we have enough.
    """
    await websocket.accept()
    print("🔌 WebSocket client connected")
    
    if detector is None:
        await websocket.send_json({"error": "Model not loaded"})
        await websocket.close()
        return
    
    audio_buffer = np.array([], dtype=np.float32)
    CHUNK_SIZE = 48000  # 3 seconds at 16kHz
    
    try:
        while True:
            # Receive raw audio bytes
            data = await websocket.receive_bytes()
            
            # Convert bytes to float32 samples (assuming 16-bit PCM input)
            samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
            audio_buffer = np.concatenate([audio_buffer, samples])
            
            # Process when we have enough samples
            while len(audio_buffer) >= CHUNK_SIZE:
                chunk = audio_buffer[:CHUNK_SIZE]
                audio_buffer = audio_buffer[CHUNK_SIZE:]
                
                result = detector.analyze_stream(chunk)
                await websocket.send_json(result)
    
    except WebSocketDisconnect:
        print("🔌 WebSocket client disconnected")
    except Exception as e:
        print(f"❌ WebSocket error: {e}")
        await websocket.close()


# ─── Batch Analysis (multiple files) ────────────────────────────────
@app.post("/analyze/batch")
async def analyze_batch(files: list[UploadFile] = File(...)):
    """Analyze multiple audio files in one request."""
    if detector is None:
        return {"error": "Model not loaded"}
    
    results = []
    for file in files:
        suffix = os.path.splitext(file.filename)[1] or ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name
        
        try:
            result = detector.analyze_file(tmp_path)
            result['filename'] = file.filename
            results.append(result)
        except Exception as e:
            results.append({"filename": file.filename, "error": str(e)})
        finally:
            os.unlink(tmp_path)
    
    return {"results": results, "total": len(results)}


# ─── Configuration ──────────────────────────────────────────────────
@app.get("/config")
async def get_config():
    """Get current detection configuration."""
    if detector is None:
        return {"error": "Model not loaded"}
    return {
        "threshold": detector.threshold,
        "decision_strategy": detector.decision_strategy,
        "model": detector.model_path.name,
        "input_shape": str(detector.input_shape)
    }


@app.post("/config/threshold/{value}")
async def set_threshold(value: float):
    """Update detection threshold (0.0 to 1.0)."""
    if detector is None:
        return {"error": "Model not loaded"}
    if not 0.0 <= value <= 1.0:
        return {"error": "Threshold must be between 0.0 and 1.0"}
    detector.threshold = value
    return {"threshold": detector.threshold}
