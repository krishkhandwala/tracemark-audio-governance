from __future__ import annotations
from pathlib import Path
import random
import soundfile as sf
import numpy as np
import torch
from torch.utils.data import Dataset
from .audio import SAMPLE_RATE, WINDOW_SAMPLES


class SpeechWindows(Dataset):
    """Loads WAV files from a directory and samples fixed-length mono windows."""
    def __init__(self, root: str, sample_rate: int = SAMPLE_RATE, window_samples: int = WINDOW_SAMPLES):
        self.files = sorted(Path(root).rglob("*.wav"))
        if not self.files:
            raise FileNotFoundError(f"No .wav files found under {root}")
        self.sample_rate = sample_rate
        self.window_samples = window_samples

    def __len__(self) -> int:
        return max(1000, len(self.files) * 10)

    def __getitem__(self, index: int) -> torch.Tensor:
        path = self.files[index % len(self.files)]
        audio, sr = sf.read(path, dtype="float32", always_2d=True)
        x = audio.mean(axis=1)
        if sr != self.sample_rate:
            # Keep dataset preprocessing simple and deterministic using scipy polyphase resampling.
            from scipy.signal import resample_poly
            from math import gcd
            g = gcd(sr, self.sample_rate)
            x = resample_poly(x, self.sample_rate // g, sr // g).astype(np.float32)
        if len(x) == 0:
            return self.__getitem__((index + 1) % len(self))
        if len(x) < self.window_samples:
            x = np.pad(x, (0, self.window_samples - len(x)))
        else:
            start = random.randint(0, len(x) - self.window_samples)
            x = x[start:start + self.window_samples]
        return torch.from_numpy(np.clip(x, -1, 1).copy()).unsqueeze(0)
