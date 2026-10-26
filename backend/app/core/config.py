"""
Voice Shield — Backend Configuration
Environment variables and app settings.
"""

from pydantic_settings import BaseSettings
from pathlib import Path
import os


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # App
    APP_NAME: str = "Voice Shield API"
    APP_VERSION: str = "0.1.0"
    DEBUG: bool = True
    
    # Server
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    
    # Model
    MODEL_PATH: str = str(
        Path(__file__).parent.parent.parent / "ml" / "models" / "pretrained" / "best_model.onnx"
    )
    DETECTION_THRESHOLD: float = 0.5
    DECISION_STRATEGY: str = "average"  # average | max | majority
    
    # Audio
    SAMPLE_RATE: int = 16000
    WINDOW_SECONDS: float = 3.0
    HOP_SECONDS: float = 1.0
    
    # Security
    API_KEY: str = ""  # Set in production
    CORS_ORIGINS: list[str] = ["*"]
    
    # Database (for logging detections)
    DATABASE_URL: str = "sqlite+aiosqlite:///./voice_shield.db"
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
