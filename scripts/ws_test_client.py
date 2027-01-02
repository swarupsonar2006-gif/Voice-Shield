"""
Voice Shield — WebSocket Live Stream Test Client
Streams any audio file in 1-second 16-bit PCM chunks to ws://localhost:8000/ws/stream
and prints real-time sliding-window verdicts.
"""

import asyncio
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "ml" / "scripts"))
from preprocess import SAMPLE_RATE, load_audio


async def stream_file(audio_path: str, ws_url: str, api_key: str = "") -> None:
    import websockets

    audio = load_audio(audio_path, sr=SAMPLE_RATE)
    pcm_i16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    chunk_samples = SAMPLE_RATE  # 1 second per packet

    headers = {"X-API-Key": api_key} if api_key else None
    print(f"🔌 Connecting to {ws_url} ({len(audio) / SAMPLE_RATE:.2f}s audio)...")
    async with websockets.connect(ws_url, additional_headers=headers) as ws:
        for idx, start in enumerate(range(0, len(pcm_i16), chunk_samples)):
            packet = pcm_i16[start : start + chunk_samples].tobytes()
            await ws.send(packet)
            # Server emits once buffered audio reaches a full window (3s or ~4.04s)
            try:
                msg = await asyncio.wait_for(ws.recv(), timeout=0.6)
                data = json.loads(msg)
                print(f"  [t={idx + 1}s] {json.dumps(data)}")
            except asyncio.TimeoutError:
                print(f"  [t={idx + 1}s] buffering...")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Stream an audio file to Voice Shield WebSocket API")
    parser.add_argument("audio_path", help="Path to audio file")
    parser.add_argument("--url", default="ws://localhost:8000/ws/stream")
    parser.add_argument("--api-key", default="")
    args = parser.parse_args()

    asyncio.run(stream_file(args.audio_path, args.url, api_key=args.api_key))
