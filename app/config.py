"""App settings, read from environment variables / the .env file."""

from functools import lru_cache

from pydantic import SecretStr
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
    # --- Reading text (OCR) ---
    ocr_enabled: bool = True
    # EasyOCR language codes, comma-separated. Hindi: "en,hi". Marathi: "en,mr".
    ocr_languages: str = "en"
    # Size of the still photo requested from the phone for reading. Bigger = smaller text readable,
    # but slower: on CPU, EasyOCR took ~1.8 s at 960px vs ~4 s at 1280px. With a GPU, use 1280+.
    still_max_side: int = 960
    still_timeout_s: float = 2.5

    # --- Scene description / visual questions ---
    # "local"  = free open-source model on this machine (SmolVLM2), no API key, works offline
    # "claude" = Anthropic API (smarter, paid, needs ANTHROPIC_API_KEY)
    # "none"   = object detector only
    vlm_provider: str = "local"
    vlm_timeout_s: float = 12.0

    # Local model (Hugging Face id). Downloaded once to ~/.cache/huggingface.
    local_vlm_model: str = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
    local_vlm_max_new_tokens: int = 60

    # Claude settings (only used when vlm_provider=claude)
    vlm_model: str = "claude-opus-5-5"
    # Thinking effort: low = fastest answers. Raise to "medium" if answers seem shallow.
    vlm_effort: str = "low"
    # Put ANTHROPIC_API_KEY=... in .env (never commit it).
    anthropic_api_key: SecretStr | None = None

    # --- Currency (trained by `python -m ml.currency.train`; skipped if the file is missing) ---
    currency_model: str = "models/currency_cls.pt"
    # Below this confidence the app says "I'm not sure" (chosen from ml/currency/RESULTS.md:
    # at 0.8 the model answers for 95% of notes and is right 99.1% of the time).
    currency_threshold: float = 0.8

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
