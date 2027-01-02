# Voice Shield — API Reference (Phase 5)

Base URL (local): `http://localhost:8000`  
Interactive OpenAPI docs: `http://localhost:8000/docs`

## Authentication
- When `API_KEY` in `.env` is **empty** (default local dev), endpoints are open.
- When `API_KEY` is **set**, protected REST routes require header `X-API-Key: <key>` (`401 Unauthorized` if missing/wrong) and WebSocket `/ws/stream` accepts `X-API-Key` header or `?api_key=<key>` query param (closes with code `1008` otherwise).

## System & Config

| Method | Path | Auth | Description |
|---|---|---|---|
| `GET` | `/` | No | Service status & `model_loaded` flag |
| `GET` | `/health` | No | Health check (`model_loaded`, `vad_enabled`, `speaker_verify_ready`, `threshold`, `strategy`) |
| `GET` | `/config` | No | Active model metadata (`window_samples`, `spoof_index`, `apply_zscore`, `threshold`) |
| `POST` | `/config/threshold/{value}` | Optional API Key | Updates detection threshold (`0.0–1.0`) |

## Analysis & Alerts

### `POST /analyze` *(multipart/form-data)*
- **Fields:** `file` (required audio: `.wav/.mp3/.flac/.ogg/.m4a`, max `MAX_UPLOAD_MB` default `15 MB`), `transcript` (optional text), `contact_id` (optional enrolled speaker ID), `language` (default `"auto"`).
- **Returns:** Deepfake window breakdown + `risk_card` (`risk_score`, `risk_level`, `signals_available`, `signals_triggered`, `escalation_rules`, `splice_detected`, `splice_timestamps_s`, `reasons`, `recommended_actions`) + `speaker` + `scam_intent`.
- **Errors:** `400` unsupported extension / empty upload, `413` exceeds size limit, `401` invalid API key.
- **Privacy:** Logs metadata only to SQLite (`filename` basename, scores, reasons — zero raw audio saved); temp file deleted in `finally`.

### `POST /analyze/batch` *(multipart/form-data)*
- **Fields:** `files` (multiple audio files). Returns `{ "results": [...], "total": N }`.

### `GET /alerts?limit=50&min_risk_level=LOW|MEDIUM|HIGH`
- Returns metadata-only alert history ordered newest first.

### `DELETE /alerts`
- Clears alert history table (`{ "deleted": N }`).

### `WS /ws/stream`
- **Client sends:** binary raw PCM 16-bit signed little-endian, 16 kHz, mono (even byte count required).
- **Server buffers** until `window_samples` (`64600` for `aasist-l`, `48000` for `dhwani`), evaluates, then **slides by `hop_size` (`16000` = 1s)**.
- **Server sends JSON:**
  ```json
  {
    "status": "analyzed",
    "skipped": false,
    "speech_detected": true,
    "speech_ratio": 0.78,
    "is_fake": true,
    "confidence": 0.999,
    "score": 0.999,
    "splice_detected": false
  }
  ```
  On silent windows: `status: "no_speech"`, `skipped: true`, `score: 0.0`.

## Trusted Speaker Voiceprints (`/speakers`)

| Method | Path | Description |
|---|---|---|
| `GET` | `/speakers` | Availability flag + enrolled contact metadata (no raw audio) |
| `POST` | `/speakers/enroll` | Form: `contact_id`, `label`, `file` → stores L2-normalized embedding only |
| `POST` | `/speakers/verify` | Form: `contact_id`, `file` → cosine similarity, `matched`, `risk_score` |
| `POST` | `/speakers/identify` | Form: `file` → closest enrolled trusted contact |
| `DELETE` | `/speakers/{contact_id}` | Deletes stored voiceprint (`404` if missing) |

## Live Prevention

### `GET /challenge?lang=en|hi|mr`
Returns a random anti-AI liveness challenge (`challenge_id`, `language`, `challenge_type`, `prompt`, `instruction`, `what_to_watch_for`, `safe_word_tip`).
