"""Small message-conditioned 1-D CNN watermark model.

This is a research baseline, not a production watermarking implementation.
It operates on fixed-length mono audio windows and a 128-bit payload.
"""
from __future__ import annotations

import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=5, padding=2 * dilation, dilation=dilation),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class WatermarkEncoder(nn.Module):
    def __init__(self, payload_bits: int = 128, channels: int = 64, max_delta: float = 0.025) -> None:
        super().__init__()
        self.payload_bits = payload_bits
        self.max_delta = max_delta
        self.audio_in = nn.Conv1d(1, channels, kernel_size=9, padding=4)
        self.message = nn.Sequential(nn.Linear(payload_bits, channels), nn.GELU(), nn.Linear(channels, channels))
        self.blocks = nn.Sequential(
            ResidualBlock(channels, 1), ResidualBlock(channels, 2), ResidualBlock(channels, 4)
        )
        self.delta_out = nn.Conv1d(channels, 1, kernel_size=7, padding=3)

    def forward(self, audio: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        """Return audio plus a bounded learned residual. Shapes: [B,1,T], [B,128]."""
        h = self.audio_in(audio)
        m = self.message(message).unsqueeze(-1).expand(-1, -1, audio.shape[-1])
        h = self.blocks(h + m)
        delta = self.max_delta * torch.tanh(self.delta_out(h))
        return torch.clamp(audio + delta, -1.0, 1.0)


class WatermarkDecoder(nn.Module):
    def __init__(self, payload_bits: int = 128, channels: int = 64) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, channels, 9, padding=4), nn.GELU(),
            ResidualBlock(channels, 1), ResidualBlock(channels, 2), ResidualBlock(channels, 4),
            nn.Conv1d(channels, channels, 3, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        )
        self.head = nn.Linear(channels, payload_bits)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """Return raw bit logits [B, payload_bits]."""
        return self.head(self.features(audio))


class TraceMarkModel(nn.Module):
    def __init__(self, payload_bits: int = 128, channels: int = 64, max_delta: float = 0.025) -> None:
        super().__init__()
        self.encoder = WatermarkEncoder(payload_bits, channels, max_delta)
        self.decoder = WatermarkDecoder(payload_bits, channels)

    def forward(self, audio: torch.Tensor, message: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        marked = self.encoder(audio, message)
        logits = self.decoder(marked)
        return marked, logits
