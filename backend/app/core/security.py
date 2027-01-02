"""
Voice Shield — Optional API-Key Security Helpers

Behavior:
  - When API_KEY is empty (local development default): auth is open.
  - When API_KEY is set: clients must pass matching X-API-Key header
    (or ?api_key=... on WebSocket handshake), verified in constant time.
"""

import hmac
from typing import Optional

from fastapi import Header, HTTPException, WebSocket, status

from app.core.config import settings


def require_api_key(x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")) -> None:
    expected = settings.API_KEY.strip()
    if not expected:
        return
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header",
        )


def verify_ws_api_key(websocket: WebSocket) -> bool:
    expected = settings.API_KEY.strip()
    if not expected:
        return True
    provided = websocket.headers.get("x-api-key") or websocket.query_params.get("api_key") or ""
    return bool(provided) and hmac.compare_digest(provided, expected)
