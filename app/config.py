"""App settings, read from environment variables / the .env file."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Drishti AI"
    version: str = "0.1.0"
    environment: str = "development"
    log_level: str = "INFO"

    # Comma-separated list, e.g. "http://localhost:3000,https://myapp.com" or "*"
    cors_origins: str = "*"

    # --- Vision ---
    # Path to YOLO weights. If the file doesn't exist, Ultralytics downloads it on first run.
    yolo_model: str = "models/yolo11n.pt"
    detection_confidence: float = 0.35
    # Images are shrunk so the longest side is at most this many pixels (faster, same accuracy for YOLO).
    image_max_side: int = 640
    # Intent classifier trained by `python -m ml.train_intent`. If missing, keyword rules are used.
    intent_model: str = "models/intent_classifier.joblib"

    # Set to false to skip loading AI models at startup (useful for quick tests).
    load_models: bool = True

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    """Cached so the .env file is read only once."""
    return Settings()
