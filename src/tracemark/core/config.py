"""Central application configuration."""
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "TraceMark API"
    app_version: str = "0.2.0"
    app_version: str = "0.3.0"
    environment: str = "development"
    api_v1_prefix: str = "/v1"
    max_upload_bytes: int = 25 * 1024 * 1024
    model_checkpoint: str | None = None
    watermark_engine: str = "unconfigured"  # "unconfigured" | "dsp" | "pytorch"
    storage_root: str = "./data/objects"
    database_path: str = "./data/tracemark.db"
    api_key: str | None = None  # Optional Bearer token; enforced when set
    rate_limit_per_minute: int = 0  # 0 = disabled; >0 enforces per-IP sliding window

    model_config = SettingsConfigDict(env_prefix="TRACEMARK_", env_file=".env", extra="ignore")
    model_config = SettingsConfigDict(
        env_prefix="TRACEMARK_",
        env_file=".env",
        extra="ignore",
        protected_namespaces=("settings_",),
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
