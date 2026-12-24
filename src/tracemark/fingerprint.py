"""Compact perceptual acoustic fingerprint for anti-transplant provenance binding.

Computes a 64-bit log-band-energy sign hash over a WAV clip. Comparing fingerprints
between the original signed provenance record and a verified clip helps detect
watermark copy/transplant attacks (pasting a watermark onto unrelated speech).
"""
from __future__ import annotations

import io
import numpy as np
import soundfile as sf


def compute_acoustic_fingerprint(audio_bytes: bytes, n_bands: int = 8, n_frames: int = 8) -> str:
    """Return a 16-char hex (64-bit) perceptual fingerprint of a WAV clip."""
    data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if len(mono) < 256:
        mono = np.pad(mono, (0, 256 - len(mono)))

    # Split into `n_frames` equal time segments and compute log-spaced speech-band energies (80-3400 Hz)
    seg_len = len(mono) // n_frames
    freqs = np.fft.rfftfreq(seg_len, d=1.0 / sr)
    edges = np.geomspace(80.0, min(3400.0, sr / 2.0 - 1.0), n_bands + 1)
    energies = np.zeros((n_frames, n_bands), dtype=np.float64)
    for i in range(n_frames):
        seg = mono[i * seg_len : (i + 1) * seg_len]
        spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
        for b in range(n_bands):
            mask = (freqs >= edges[b]) & (freqs < edges[b + 1])
            energies[i, b] = np.log1p(float(np.mean(spec[mask])) if np.any(mask) else 0.0)

    # Compare each frame-band against median band energy -> 64 bits
    medians = np.median(energies, axis=0, keepdims=True)
    bits = (energies >= medians).astype(np.uint8).flatten()
    packed = np.packbits(bits)
    return packed.tobytes().hex()


def fingerprint_similarity(fp_a: str, fp_b: str) -> float:
    """Return normalized bit similarity in [0.0, 1.0] between two hex fingerprints."""
    ba, bb = bytes.fromhex(fp_a), bytes.fromhex(fp_b)
    if len(ba) != len(bb) or not ba:
        return 0.0
    total_bits = len(ba) * 8
    diff_bits = sum(bin(x ^ y).count("1") for x, y in zip(ba, bb))
    return round(1.0 - diff_bits / total_bits, 4)
