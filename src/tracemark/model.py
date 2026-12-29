"""Small message-conditioned 1-D CNN watermark model.
"""TraceMark-Net v1: Causal multi-scale neural audio watermarking architecture.

This is a research baseline, not a production watermarking implementation.
It operates on fixed-length mono audio windows and a 128-bit payload.
Key components:
- CausalConv1d: left-padded convolutions for low-latency streaming compatibility.
- FiLMResidualBlock: dilated causal residual blocks conditioned on the 128-bit payload
  via Feature-wise Linear Modulation (gamma * h + beta).
- DualHeadLocalizedDecoder: predicts both frame-level watermark presence logits p(t)
  and attention-pooled 128-bit payload logits.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn as nn
import torch.nn.functional as F

from tracemark.audio import PAYLOAD_BITS

class ResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int = 1) -> None:

class CausalConv1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int = 1, stride: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=5, padding=2 * dilation, dilation=dilation),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, channels),
        )
        self.act = nn.GELU()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))
        return self.conv(F.pad(x, (self.pad, 0)))


class WatermarkEncoder(nn.Module):
    def __init__(self, payload_bits: int = 128, channels: int = 64, max_delta: float = 0.025) -> None:
class FiLMResidualBlock(nn.Module):
    """Dilated causal residual block with FiLM message conditioning."""

    def __init__(self, channels: int, msg_dim: int, kernel_size: int = 5, dilation: int = 1):
        super().__init__()
        self.payload_bits = payload_bits
        self.max_delta = max_delta
        self.audio_in = nn.Conv1d(1, channels, kernel_size=9, padding=4)
        self.message = nn.Sequential(nn.Linear(payload_bits, channels), nn.GELU(), nn.Linear(channels, channels))
        self.blocks = nn.Sequential(
            ResidualBlock(channels, 1), ResidualBlock(channels, 2), ResidualBlock(channels, 4)
        self.conv1 = CausalConv1d(channels, channels, kernel_size, dilation=dilation)
        self.norm1 = nn.GroupNorm(8, channels)
        self.film = nn.Linear(msg_dim, channels * 2)
        self.conv2 = CausalConv1d(channels, channels, kernel_size, dilation=1)
        self.norm2 = nn.GroupNorm(8, channels)

    def forward(self, x: torch.Tensor, msg_emb: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        gamma, beta = self.film(msg_emb).chunk(2, dim=-1)
        h = h * (1.0 + gamma.unsqueeze(-1)) + beta.unsqueeze(-1)
        h = F.silu(self.norm2(self.conv2(h)))
        return x + h


class TraceMarkEncoder(nn.Module):
    def __init__(
        self,
        payload_bits: int = PAYLOAD_BITS,
        channels: int = 64,
        msg_dim: int = 128,
        max_residual: float = 0.025,
    ):
        super().__init__()
        self.max_residual = max_residual
        self.msg_mlp = nn.Sequential(
            nn.Linear(payload_bits, msg_dim),
            nn.SiLU(),
            nn.Linear(msg_dim, msg_dim),
            nn.SiLU(),
        )
        self.delta_out = nn.Conv1d(channels, 1, kernel_size=7, padding=3)
        self.in_conv = CausalConv1d(1, channels, kernel_size=7)
        self.blocks = nn.ModuleList(
            [
                FiLMResidualBlock(channels, msg_dim, kernel_size=5, dilation=1),
                FiLMResidualBlock(channels, msg_dim, kernel_size=5, dilation=2),
                FiLMResidualBlock(channels, msg_dim, kernel_size=5, dilation=4),
                FiLMResidualBlock(channels, msg_dim, kernel_size=5, dilation=8),
            ]
        )
        self.out_conv = CausalConv1d(channels, 1, kernel_size=7)

    def forward(self, audio: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        """Return audio plus a bounded learned residual. Shapes: [B,1,T], [B,128]."""
        h = self.audio_in(audio)
        m = self.message(message).unsqueeze(-1).expand(-1, -1, audio.shape[-1])
        h = self.blocks(h + m)
        delta = self.max_delta * torch.tanh(self.delta_out(h))
        return torch.clamp(audio + delta, -1.0, 1.0)
    def forward(self, audio: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
        msg_emb = self.msg_mlp(bits)
        h = F.silu(self.in_conv(audio))
        for blk in self.blocks:
            h = blk(h, msg_emb)
        delta = torch.tanh(self.out_conv(h)) * self.max_residual
        return (audio + delta).clamp(-1.0, 1.0)


class WatermarkDecoder(nn.Module):
    def __init__(self, payload_bits: int = 128, channels: int = 64) -> None:
class TraceMarkDecoder(nn.Module):
    """Dual-head localized detector: frame-level presence + attention-pooled 128-bit message."""

    def __init__(self, payload_bits: int = PAYLOAD_BITS, channels: int = 64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, channels, 9, padding=4), nn.GELU(),
            ResidualBlock(channels, 1), ResidualBlock(channels, 2), ResidualBlock(channels, 4),
            nn.Conv1d(channels, channels, 3, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        self.stem = nn.Sequential(
            CausalConv1d(1, channels, kernel_size=7, stride=2),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            CausalConv1d(channels, channels * 2, kernel_size=5, stride=4),
            nn.GroupNorm(8, channels * 2),
            nn.SiLU(),
            CausalConv1d(channels * 2, channels * 2, kernel_size=5, stride=4),
            nn.GroupNorm(8, channels * 2),
            nn.SiLU(),
            CausalConv1d(channels * 2, channels * 4, kernel_size=3, stride=4),
            nn.GroupNorm(8, channels * 4),
            nn.SiLU(),
        )
        self.head = nn.Linear(channels, payload_bits)
        feat_dim = channels * 4
        # Head 1: frame-level watermark presence logit p(t)
        self.det_head = nn.Conv1d(feat_dim, 1, kernel_size=1)
        # Head 2: frame-level message logits pooled via detection attention
        self.msg_head = nn.Conv1d(feat_dim, payload_bits, kernel_size=1)

    def forward_localized(self, audio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feats = self.stem(audio)  # [B, C, T_frames]
        det_logits = self.det_head(feats).squeeze(1)  # [B, T_frames]
        frame_msg_logits = self.msg_head(feats)  # [B, 128, T_frames]

        # Attention-weight message logits by frame-level watermark probability
        weights = torch.softmax(det_logits, dim=-1).unsqueeze(1)  # [B, 1, T_frames]
        msg_logits = (frame_msg_logits * weights).sum(dim=-1)  # [B, 128]
        return msg_logits, det_logits

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """Return raw bit logits [B, payload_bits]."""
        return self.head(self.features(audio))
        msg_logits, _ = self.forward_localized(audio)
        return msg_logits


class TraceMarkModel(nn.Module):
    def __init__(self, payload_bits: int = 128, channels: int = 64, max_delta: float = 0.025) -> None:
    def __init__(self, payload_bits: int = PAYLOAD_BITS, channels: int = 64):
        super().__init__()
        self.encoder = WatermarkEncoder(payload_bits, channels, max_delta)
        self.decoder = WatermarkDecoder(payload_bits, channels)

    def forward(self, audio: torch.Tensor, message: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        marked = self.encoder(audio, message)
        logits = self.decoder(marked)
        return marked, logits
        self.encoder = TraceMarkEncoder(payload_bits=payload_bits, channels=channels)
        self.decoder = TraceMarkDecoder(payload_bits=payload_bits, channels=channels)
