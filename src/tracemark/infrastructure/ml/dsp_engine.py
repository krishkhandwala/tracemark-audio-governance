"""Spread-spectrum DSP watermark engine for end-to-end development and pilot demos.

Embeds a 16-bit sync preamble + 128-bit opaque payload + 16-bit CRC-16 (160 bits)
using deterministic zero-mean pseudo-random spreading sequences at low amplitude.
"""
from __future__ import annotations

import io
import zlib
import numpy as np
import soundfile as sf
from tracemark.application.ports import Detection

SYNC_PREAMBLE = b"\xa5\x5a"  # 16-bit sync marker
PAYLOAD_BYTES = 16  # 128-bit opaque asset reference
CRC_BYTES = 2  # 16-bit CRC
TOTAL_BITS = (len(SYNC_PREAMBLE) + PAYLOAD_BYTES + CRC_BYTES) * 8  # 160 bits
CHIPS_PER_BIT = 128  # 160 * 128 = 20,480 samples (~1.28s at 16 kHz, ~0.46s at 44.1 kHz)
FRAME_SAMPLES = TOTAL_BITS * CHIPS_PER_BIT


def _crc16(data: bytes) -> bytes:
    return (zlib.crc32(data) & 0xFFFF).to_bytes(2, "big")


def _bytes_to_bipolar(data: bytes) -> np.ndarray:
    bits = []
    for b in data:
        for shift in range(7, -1, -1):
            bits.append(1.0 if ((b >> shift) & 1) else -1.0)
    return np.array(bits, dtype=np.float32)


def _bits_to_bytes(bits: list[int]) -> bytes:
    out = bytearray()
    for i in range(0, len(bits), 8):
        val = 0
        for j in range(8):
            val = (val << 1) | bits[i + j]
        out.append(val)
    return bytes(out)


class SpreadSpectrumWatermarkEngine:
    """Deterministic spread-spectrum audio watermarker (WAV in / WAV out)."""

    def __init__(self, strength: float = 0.005, seed: int = 20260402):
        self._strength = strength
        rng = np.random.default_rng(seed)
        # Generate zero-mean +/-1 spreading chips for each bit position
        chips = rng.choice([-1.0, 1.0], size=(TOTAL_BITS, CHIPS_PER_BIT)).astype(np.float32)
        chips -= chips.mean(axis=1, keepdims=True)
        self._chips = chips

    @property
    def engine_name(self) -> str:
        return "dsp-spread-spectrum"

    @property
    def model_version(self) -> str | None:
        return "dsp-ss-v1.0"

    @property
    def is_ready(self) -> bool:
        return True

    def embed(self, audio: bytes, payload: bytes) -> bytes:
        if len(payload) != PAYLOAD_BYTES:
            raise ValueError(f"Payload must be exactly {PAYLOAD_BYTES} bytes (128 bits)")

        data, sr = sf.read(io.BytesIO(audio), dtype="float32", always_2d=True)
        if data.shape[0] < FRAME_SAMPLES:
            # Pad short clips minimally with silence so a full frame fits
            pad_len = FRAME_SAMPLES - data.shape[0]
            data = np.pad(data, ((0, pad_len), (0, 0)), mode="constant")

        frame_bytes = SYNC_PREAMBLE + payload + _crc16(payload)
        bipolar = _bytes_to_bipolar(frame_bytes)  # shape: (TOTAL_BITS,)
        # Build one watermark frame of length FRAME_SAMPLES
        wm_frame = (bipolar[:, None] * self._chips).reshape(-1) * self._strength

        num_samples = data.shape[0]
        repeats = (num_samples + FRAME_SAMPLES - 1) // FRAME_SAMPLES
        wm_signal = np.tile(wm_frame, repeats)[:num_samples]

        # Add watermark to all channels identically
        marked = np.clip(data + wm_signal[:, None], -1.0, 1.0)

        out = io.BytesIO()
        sf.write(out, marked, sr, format="WAV", subtype="PCM_16")
        return out.getvalue()

    def detect(self, audio: bytes) -> Detection:
        data, _sr = sf.read(io.BytesIO(audio), dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        if mono.shape[0] < FRAME_SAMPLES:
            return Detection(detected=False, payload=None, confidence=0.0, model_version=self.model_version)

        # Fold full frames together to boost SNR against speech and noise
        num_frames = mono.shape[0] // FRAME_SAMPLES
        folded = mono[: num_frames * FRAME_SAMPLES].reshape(num_frames, FRAME_SAMPLES).mean(axis=0)
        blocks = folded.reshape(TOTAL_BITS, CHIPS_PER_BIT)

        # 2nd-order finite-difference pre-whitening suppresses smooth host audio/speech
        # by >40 dB while preserving high-frequency spreading chips.
        w_blocks = blocks[:, 2:] - 2.0 * blocks[:, 1:-1] + blocks[:, :-2]
        w_chips = self._chips[:, 2:] - 2.0 * self._chips[:, 1:-1] + self._chips[:, :-2]

        # Normalized correlation per bit
        norms = np.linalg.norm(w_blocks, axis=1) * np.linalg.norm(w_chips, axis=1) + 1e-8
        corrs = (w_blocks * w_chips).sum(axis=1) / norms

        recovered_bits = [1 if c >= 0.0 else 0 for c in corrs]
        recovered_bytes = _bits_to_bytes(recovered_bits)

        preamble = recovered_bytes[:2]
        payload = recovered_bytes[2 : 2 + PAYLOAD_BYTES]
        crc = recovered_bytes[2 + PAYLOAD_BYTES :]

        # Confidence based on mean absolute correlation scaled to [0, 1]
        mean_abs_corr = float(np.mean(np.abs(corrs)))
        confidence = float(np.clip(mean_abs_corr * 4.0, 0.0, 1.0))

        if preamble == SYNC_PREAMBLE and crc == _crc16(payload):
            return Detection(
                detected=True,
                payload=payload,
                confidence=round(confidence, 4),
                model_version=self.model_version,
            )

        return Detection(
            detected=False,
            payload=None,
            confidence=round(min(confidence, 0.25), 4),
            model_version=self.model_version,
        )
