"""TraceMark-Net v1: Causal multi-scale neural audio watermarking architecture.

Key components:
- CausalConv1d: left-padded convolutions for low-latency streaming compatibility.
- FiLMResidualBlock: dilated causal residual blocks conditioned on the 128-bit payload
  via Feature-wise Linear Modulation (gamma * h + beta).
- DualHeadLocalizedDecoder: predicts both frame-level watermark presence logits p(t)
  and attention-pooled 128-bit payload logits.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from tracemark.audio import PAYLOAD_BITS


class CausalConv1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int = 1, stride: int = 1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.pad, 0)))


class FiLMResidualBlock(nn.Module):
    """Dilated causal residual block with FiLM message conditioning."""

    def __init__(self, channels: int, msg_dim: int, kernel_size: int = 5, dilation: int = 1):
        super().__init__()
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

    def forward(self, audio: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
        msg_emb = self.msg_mlp(bits)
        h = F.silu(self.in_conv(audio))
        for blk in self.blocks:
            h = blk(h, msg_emb)
        delta = torch.tanh(self.out_conv(h)) * self.max_residual
        return (audio + delta).clamp(-1.0, 1.0)


class TraceMarkDecoder(nn.Module):
    """Dual-head localized detector: frame-level presence + attention-pooled 128-bit message."""

    def __init__(self, payload_bits: int = PAYLOAD_BITS, channels: int = 64):
        super().__init__()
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
        msg_logits, _ = self.forward_localized(audio)
        return msg_logits


class TraceMarkModel(nn.Module):
    def __init__(self, payload_bits: int = PAYLOAD_BITS, channels: int = 64):
        super().__init__()
        self.encoder = TraceMarkEncoder(payload_bits=payload_bits, channels=channels)
        self.decoder = TraceMarkDecoder(payload_bits=payload_bits, channels=channels)
