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

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    """Cached so the .env file is read only once."""
    return Settings()
