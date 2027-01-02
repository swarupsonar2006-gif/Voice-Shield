"""
Voice Shield — Backend Configuration
Environment variables and app settings.
"""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


# Repo root: backend/app/core/config.py -> core -> app -> backend -> repo root
REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Application settings loaded from environment variables or repo .env."""

    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",  # Ignore non-backend keys in .env (e.g. HF_TOKEN, API_BASE_URL)
    )

    # App
    APP_NAME: str = "Voice Shield API"
    APP_VERSION: str = "0.1.0"
    DEBUG: bool = True

    # Server
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # Model (default: lightweight 0.73 MB AASIST-L; switch to 'dhwani' + best_model.onnx via .env)
    MODEL_PRESET: str = "aasist-l"
    MODEL_PATH: str = str(
        REPO_ROOT / "ml" / "models" / "pretrained" / "aasist-l.onnx"
    )
    SPOOF_INDEX: int = 0
    APPLY_ZSCORE: bool = False
    PAD_MODE: str = "repeat"
    DETECTION_THRESHOLD: float = 0.5
    DECISION_STRATEGY: str = "average"  # average | max | majority

    # Silero VAD gatekeeper (filters silence before deepfake inference)
    VAD_ENABLED: bool = True
    VAD_MODEL_PATH: str = str(
        REPO_ROOT / "ml" / "models" / "pretrained" / "silero_vad.onnx"
    )
    VAD_THRESHOLD: float = 0.5
    VAD_MIN_SPEECH_RATIO: float = 0.15

    # Speaker verification (CAM++ via sherpa-onnx; embedding-only JSON store)
    SPEAKER_MODEL_PATH: str = str(
        REPO_ROOT
        / "ml"
        / "models"
        / "pretrained"
        / "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
    )
    VOICEPRINTS_PATH: str = str(
        REPO_ROOT / "ml" / "data" / "processed" / "voiceprints.json"
    )
    SPEAKER_MATCH_THRESHOLD: float = 0.50

    # Optional local Whisper ASR size (empty = disabled; e.g. 'tiny', 'base')
    WHISPER_MODEL: str = ""

    # Audio & upload hardening
    SAMPLE_RATE: int = 16000
    WINDOW_SECONDS: float = 3.0
    HOP_SECONDS: float = 1.0
    MAX_UPLOAD_MB: float = 15.0
    ALLOWED_AUDIO_EXTENSIONS: list[str] = [
        ".wav", ".mp3", ".flac", ".ogg", ".m4a", ".mp4", ".3gp", ".opus", ".aac", ".webm"
    ]

    # Security
    API_KEY: str = ""  # When non-empty, enforced via X-API-Key header
    CORS_ORIGINS: list[str] = ["*"]

    # Metadata-only SQLite alert store (no raw audio ever stored)
    ALERTS_DB_PATH: str = str(REPO_ROOT / "backend" / "voice_shield_alerts.db")
    DATABASE_URL: str = "sqlite+aiosqlite:///./voice_shield.db"

    @property
    def resolved_model_path(self) -> Path:
        """Resolve MODEL_PATH relative to the repository root if not absolute."""
        path = Path(self.MODEL_PATH)
        return path if path.is_absolute() else (REPO_ROOT / path).resolve()

    @property
    def resolved_vad_model_path(self) -> Path:
        """Resolve VAD_MODEL_PATH relative to the repository root if not absolute."""
        path = Path(self.VAD_MODEL_PATH)
        return path if path.is_absolute() else (REPO_ROOT / path).resolve()

    @property
    def resolved_speaker_model_path(self) -> Path:
        path = Path(self.SPEAKER_MODEL_PATH)
        return path if path.is_absolute() else (REPO_ROOT / path).resolve()

    @property
    def resolved_voiceprints_path(self) -> Path:
        path = Path(self.VOICEPRINTS_PATH)
        return path if path.is_absolute() else (REPO_ROOT / path).resolve()

    @property
    def resolved_alerts_db_path(self) -> Path:
        path = Path(self.ALERTS_DB_PATH)
        return path if path.is_absolute() else (REPO_ROOT / path).resolve()

    @property
    def ml_scripts_dir(self) -> Path:
        """Absolute path to ml/scripts directory."""
        return REPO_ROOT / "ml" / "scripts"


settings = Settings()
