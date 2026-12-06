"""Explicit unavailable adapter until a trained, evaluated checkpoint is registered."""
from tracemark.application.ports import Detection


class UnconfiguredWatermarkEngine:
    @property
    def engine_name(self) -> str:
        return "unconfigured"

    @property
    def model_version(self) -> str | None:
        return None

    @property
    def is_ready(self) -> bool:
        return False

    def embed(self, audio: bytes, payload: bytes) -> bytes:
        raise RuntimeError("No validated watermark model is configured")

    def detect(self, audio: bytes) -> Detection:
        raise RuntimeError("No validated watermark model is configured")
