from __future__ import annotations
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

SAMPLE_RATE = 16_000
WINDOW_SECONDS = 3.0
WINDOW_SAMPLES = int(SAMPLE_RATE * WINDOW_SECONDS)
PAYLOAD_BITS = 128


def load_audio(path: str, sample_rate: int = SAMPLE_RATE) -> torch.Tensor:
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    x = torch.from_numpy(mono).view(1, 1, -1)
    if sr != sample_rate:
        # torchaudio resampling is used at runtime to preserve proper band-limited resampling.
        import torchaudio
        x = torchaudio.functional.resample(x, sr, sample_rate)
    return x.clamp(-1, 1)


def save_audio(path: str, audio: torch.Tensor, sample_rate: int = SAMPLE_RATE) -> None:
    x = audio.detach().cpu().squeeze().numpy().astype(np.float32)
    sf.write(path, x, sample_rate)


def to_windows(audio: torch.Tensor, window_samples: int = WINDOW_SAMPLES) -> tuple[torch.Tensor, int]:
    """Pad one mono clip and split into fixed windows; return windows and original length."""
    original_length = audio.shape[-1]
    if original_length == 0:
        raise ValueError("Audio file is empty")
    count = (original_length + window_samples - 1) // window_samples
    padded = F.pad(audio, (0, count * window_samples - original_length))
    return padded.reshape(count, 1, window_samples), original_length


def from_windows(windows: torch.Tensor, original_length: int) -> torch.Tensor:
    return windows.reshape(1, 1, -1)[..., :original_length]


def bytes_to_bits(payload: bytes) -> torch.Tensor:
    if len(payload) != PAYLOAD_BITS // 8:
        raise ValueError(f"Payload must be exactly {PAYLOAD_BITS // 8} bytes")
    bits = [(byte >> shift) & 1 for byte in payload for shift in range(7, -1, -1)]
    return torch.tensor(bits, dtype=torch.float32)


def bits_to_bytes(bits: torch.Tensor) -> bytes:
    values = (bits.detach().cpu().flatten() >= 0.5).to(torch.uint8).tolist()
    return bytes(sum(values[i + j] << (7 - j) for j in range(8)) for i in range(0, len(values), 8))


def distort(audio: torch.Tensor) -> torch.Tensor:
    """Differentiable training-time channel simulation (not a full codec simulator)."""
    x = audio
    if torch.rand(()) < 0.8:
        noise_std = torch.empty((), device=x.device).uniform_(0.0002, 0.008)
        x = x + torch.randn_like(x) * noise_std
    if torch.rand(()) < 0.8:
        gain = torch.empty((), device=x.device).uniform_(0.65, 1.25)
        x = x * gain
    if torch.rand(()) < 0.25:
        # Randomly attenuate a short region to simulate packet loss/dropout.
        length = x.shape[-1]
        width = max(1, int(length * float(torch.empty(()).uniform_(0.01, 0.08))))
        start = int(torch.randint(0, max(1, length - width + 1), ()))
        mask = torch.ones_like(x)
        mask[..., start:start + width] = 0.15
        x = x * mask
    return x.clamp(-1, 1)
