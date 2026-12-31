"""Automatic Speech-to-Text (Whisper) adapter for real-time call fraud & BEC scanning."""
from __future__ import annotations

from tracemark.ecosystem.audio_io import decode_audio_bytes


class UnconfiguredTranscriber:
    @property
    def is_ready(self) -> bool:
        return False

    @property
    def model_id(self) -> str | None:
        return None

    def transcribe(self, audio_bytes: bytes) -> str | None:
        return None


class WhisperTranscriber:
    """Hugging Face Whisper ASR pipeline (e.g. openai/whisper-tiny.en) for call transcription."""

    def __init__(self, model_id: str = "openai/whisper-tiny.en", device: str | None = None):
        import torch
        from transformers import pipeline

        self._model_id = model_id
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._pipe = pipeline("automatic-speech-recognition", model=model_id, device=dev)

    @property
    def is_ready(self) -> bool:
        return True

    @property
    def model_id(self) -> str | None:
        return self._model_id

    def transcribe(self, audio_bytes: bytes) -> str:
        mono, _ = decode_audio_bytes(audio_bytes, target_sr=16_000)
        result = self._pipe({"raw": mono, "sampling_rate": 16_000})
        return str(result.get("text", "")).strip()
