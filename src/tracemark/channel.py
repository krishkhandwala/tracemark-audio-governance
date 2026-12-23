"""Differentiable torture channel for training codec- and air-gap-resilient watermarks.

Applies randomized differentiable audio distortions during training:
- Additive Gaussian noise
- Random gain scaling
- Differentiable sinc low-pass filtering (simulates telephony / codec band-limiting)
- Random circular time-shift (forces shift-invariant synchronization)
- Synthetic exponential-decay room impulse response (simulates air-gap reverberation)
- Short packet-loss dropout
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class DifferentiableChannel(nn.Module):
    def __init__(self, sample_rate: int = 16_000):
        super().__init__()
        self.sample_rate = sample_rate

    def _lowpass(self, x: torch.Tensor, cutoff_hz: float, kernel_size: int = 31) -> torch.Tensor:
        device, dtype = x.device, x.dtype
        fc = cutoff_hz / self.sample_rate
        n = torch.arange(kernel_size, device=device, dtype=dtype) - (kernel_size - 1) / 2.0
        sinc = torch.where(n == 0, torch.ones_like(n), torch.sin(2.0 * math.pi * fc * n) / (math.pi * n))
        window = torch.hann_window(kernel_size, device=device, dtype=dtype)
        kernel = (sinc * window)
        kernel = (kernel / (kernel.sum() + 1e-8)).view(1, 1, -1)
        return F.conv1d(x, kernel, padding=kernel_size // 2)

    def _reverb(self, x: torch.Tensor, rt60: float = 0.15) -> torch.Tensor:
        rir_len = min(int(rt60 * self.sample_rate), 1024)
        t = torch.arange(rir_len, device=x.device, dtype=x.dtype) / self.sample_rate
        decay = torch.exp(-6.9 * t / max(rt60, 0.05))
        rir = torch.randn(rir_len, device=x.device, dtype=x.dtype) * decay * 0.25
        rir[0] = 1.0
        rir = rir / (torch.norm(rir) + 1e-8)
        # Flip kernel for causal convolution
        kernel = torch.flip(rir, dims=[0]).view(1, 1, -1)
        padded = F.pad(x, (rir_len - 1, 0))
        return F.conv1d(padded, kernel)

    def forward(self, x: torch.Tensor, difficulty: float = 1.0) -> torch.Tensor:
        """Apply differentiable distortions scaled by curriculum `difficulty` in [0, 1]."""
        d = max(0.0, min(1.0, float(difficulty)))
        y = x
        # 1. Random gain
        if torch.rand(()) < 0.8:
            gain = torch.empty((x.shape[0], 1, 1), device=x.device, dtype=x.dtype).uniform_(
                1.0 - 0.5 * d, 1.0 + 0.3 * d
            )
            y = y * gain
        # 2. Additive noise
        if torch.rand(()) < 0.8:
            noise_std = torch.empty((x.shape[0], 1, 1), device=x.device, dtype=x.dtype).uniform_(
                0.0002, 0.002 + 0.010 * d
            )
            y = y + torch.randn_like(y) * noise_std
        # 3. Differentiable low-pass filter (enabled as difficulty ramps up)
        if d >= 0.3 and torch.rand(()) < 0.5 * d:
            cutoff = float(torch.empty(()).uniform_(3000.0, 7000.0))
            y = self._lowpass(y, cutoff)
        # 4. Synthetic room reverberation
        if d >= 0.4 and torch.rand(()) < 0.35 * d:
            rt60 = float(torch.empty(()).uniform_(0.08, 0.25))
            y = self._reverb(y, rt60=rt60)
        # 5. Random time shift (breaks grid-aligned shortcuts!)
        if d >= 0.3 and torch.rand(()) < 0.5 * d:
            max_shift = max(1, int(4000 * d))
            shift = int(torch.randint(-max_shift, max_shift + 1, ()))
            y = torch.roll(y, shifts=shift, dims=-1)
        # 6. Short packet-loss dropout
        if d >= 0.5 and torch.rand(()) < 0.25 * d:
            length = y.shape[-1]
            width = max(1, int(length * float(torch.empty(()).uniform_(0.01, 0.06))))
            start = int(torch.randint(0, max(1, length - width + 1), ()))
            mask = torch.ones_like(y)
            mask[..., start : start + width] = 0.1
            y = y * mask
        return y.clamp(-1.0, 1.0)
