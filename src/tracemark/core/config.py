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
    watermark_engine: str = "unconfigured"  # "unconfigured" | "dsp" | "audioseal" | "pytorch"
    deepfake_detector: str = "unconfigured"  # "unconfigured" | "hf"
    deepfake_model_id: str = "MelodyMachine/Deepfake-audio-detection-V2"
    voiceprint_engine: str = "dsp"  # "dsp" | "ecapa"
    whisper_model: str | None = None  # e.g. "openai/whisper-tiny.en" to enable auto-STT
    storage_root: str = "./data/objects"
    database_path: str = "./data/tracemark.db"
    database_url: str | None = None  # Optional Postgres DSN (uses PostgresProvenanceRepository)
    s3_bucket: str | None = None  # Optional S3/R2 bucket (uses S3ObjectStore)
    s3_endpoint_url: str | None = None
    s3_access_key_id: str | None = None
    s3_secret_access_key: str | None = None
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
