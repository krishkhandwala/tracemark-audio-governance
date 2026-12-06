"""PyTorch neural watermark engine adapter wrapping tracemark.model.TraceMarkModel."""
from __future__ import annotations

import io
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

from tracemark.application.ports import Detection
from tracemark.audio import SAMPLE_RATE, bits_to_bytes, bytes_to_bits, from_windows, to_windows
from tracemark.model import TraceMarkModel


class PyTorchWatermarkEngine:
    def __init__(self, checkpoint_path: str | Path, device: str | None = None):
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {self.checkpoint_path}")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = TraceMarkModel().to(self.device)
        state = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state["model"] if isinstance(state, dict) and "model" in state else state)
        self.model.eval()
        self._version = f"pytorch-{self.checkpoint_path.stem}"

    @property
    def engine_name(self) -> str:
        return "pytorch-neural"

    @property
    def model_version(self) -> str | None:
        return self._version

    @property
    def is_ready(self) -> bool:
        return True

    def _load_wav_bytes(self, audio: bytes) -> tuple[torch.Tensor, int]:
        data, sr = sf.read(io.BytesIO(audio), dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        x = torch.from_numpy(mono).view(1, 1, -1)
        if sr != SAMPLE_RATE:
            import torchaudio
            x = torchaudio.functional.resample(x, sr, SAMPLE_RATE)
        return x.clamp(-1, 1), SAMPLE_RATE

    def embed(self, audio: bytes, payload: bytes) -> bytes:
        x, sr = self._load_wav_bytes(audio)
        windows, orig_len = to_windows(x)
        bits = bytes_to_bits(payload).unsqueeze(0).repeat(windows.shape[0], 1).to(self.device)
        with torch.no_grad():
            marked_windows = self.model.encoder(windows.to(self.device), bits).cpu()
        marked = from_windows(marked_windows, orig_len).squeeze().numpy().astype(np.float32)
        out = io.BytesIO()
        sf.write(out, marked, sr, format="WAV", subtype="PCM_16")
        return out.getvalue()

    def detect(self, audio: bytes) -> Detection:
        x, _sr = self._load_wav_bytes(audio)
        windows, _ = to_windows(x)
        with torch.no_grad():
            logits = self.model.decoder(windows.to(self.device)).mean(dim=0)
            probs = torch.sigmoid(logits).cpu()
        confidence = float((probs - 0.5).abs().mean().item() * 2.0)
        payload = bits_to_bytes(probs)
        return Detection(
            detected=confidence >= 0.35,
            payload=payload if confidence >= 0.35 else None,
            confidence=round(confidence, 4),
            model_version=self.model_version,
        )
