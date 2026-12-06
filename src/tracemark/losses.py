"""Perceptual and watermarking loss functions for TraceMark-Net v1.

Replaces plain waveform MSE with Multi-Resolution STFT (MR-STFT) perceptual loss
so the neural encoder hides watermark energy in psychoacoustically masked regions.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiResolutionSTFTLoss(nn.Module):
    """Multi-resolution spectral convergence + log STFT magnitude loss."""

    def __init__(
        self,
        fft_sizes: tuple[int, ...] = (256, 512, 1024),
        hop_sizes: tuple[int, ...] = (64, 128, 256),
        win_lengths: tuple[int, ...] = (256, 512, 1024),
    ):
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_lengths = win_lengths

    def _stft_mag(self, x: torch.Tensor, n_fft: int, hop: int, win: int) -> torch.Tensor:
        window = torch.hann_window(win, device=x.device, dtype=x.dtype)
        spec = torch.stft(
            x.squeeze(1),
            n_fft=n_fft,
            hop_length=hop,
            win_length=win,
            window=window,
            return_complex=True,
        )
        return torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-7)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        total = pred.new_tensor(0.0)
        for n_fft, hop, win in zip(self.fft_sizes, self.hop_sizes, self.win_lengths):
            if pred.shape[-1] < n_fft:
                continue
            p_mag = self._stft_mag(pred, n_fft, hop, win)
            t_mag = self._stft_mag(target, n_fft, hop, win)
            sc = torch.norm(t_mag - p_mag, p="fro") / (torch.norm(t_mag, p="fro") + 1e-7)
            log_l1 = F.l1_loss(torch.log(p_mag + 1e-7), torch.log(t_mag + 1e-7))
            total = total + sc + log_l1
        return total / max(1, len(self.fft_sizes))


class TraceMarkLoss(nn.Module):
    """Composite loss: message BCE + localized detection BCE + MR-STFT + waveform L1."""

    def __init__(
        self,
        msg_weight: float = 1.0,
        det_weight: float = 0.5,
        stft_weight: float = 2.0,
        l1_weight: float = 5.0,
    ):
        super().__init__()
        self.msg_weight = msg_weight
        self.det_weight = det_weight
        self.stft_weight = stft_weight
        self.l1_weight = l1_weight
        self.mr_stft = MultiResolutionSTFTLoss()

    def forward(
        self,
        clean: torch.Tensor,
        marked: torch.Tensor,
        msg_logits: torch.Tensor,
        msg_targets: torch.Tensor,
        det_logits: torch.Tensor,
        det_targets: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        loss_msg = F.binary_cross_entropy_with_logits(msg_logits, msg_targets)
        loss_det = F.binary_cross_entropy_with_logits(det_logits, det_targets)
        loss_stft = self.mr_stft(marked, clean)
        loss_l1 = F.l1_loss(marked, clean)
        total = (
            self.msg_weight * loss_msg
            + self.det_weight * loss_det
            + self.stft_weight * loss_stft
            + self.l1_weight * loss_l1
        )
        metrics = {
            "total": float(total.detach().item()),
            "msg_bce": float(loss_msg.detach().item()),
            "det_bce": float(loss_det.detach().item()),
            "mr_stft": float(loss_stft.detach().item()),
            "l1": float(loss_l1.detach().item()),
        }
        return total, metrics
