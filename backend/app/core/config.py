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

    # Model
    MODEL_PATH: str = str(
        REPO_ROOT / "ml" / "models" / "pretrained" / "best_model.onnx"
    )
    DETECTION_THRESHOLD: float = 0.5
    DECISION_STRATEGY: str = "average"  # average | max | majority

    # Silero VAD gatekeeper (filters silence before deepfake inference)
    VAD_ENABLED: bool = True
    VAD_MODEL_PATH: str = str(
        REPO_ROOT / "ml" / "models" / "pretrained" / "silero_vad.onnx"
    )
    VAD_THRESHOLD: float = 0.5
    VAD_MIN_SPEECH_RATIO: float = 0.15

    # Audio
    SAMPLE_RATE: int = 16000
    WINDOW_SECONDS: float = 3.0
    HOP_SECONDS: float = 1.0

    # Security
    API_KEY: str = ""  # Set in production
    CORS_ORIGINS: list[str] = ["*"]

    # Database (for logging detections)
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
    def ml_scripts_dir(self) -> Path:
        """Absolute path to ml/scripts directory."""
        return REPO_ROOT / "ml" / "scripts"


settings = Settings()
