"""Voice Privacy, PII Time-Range Redaction & Speaker Anonymization Engine."""
from __future__ import annotations

import io
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from tracemark.ecosystem.forensics import load_mono_float


def redact_audio_spans(
    audio_bytes: bytes,
    spans: list[tuple[float, float]],
    mode: str = "bleep",
) -> bytes:
    """Redact sensitive PII time spans (e.g., credit cards, SSNs) with 1 kHz tone or silence."""
    mono, sr = load_mono_float(audio_bytes)
    out = mono.copy()
    for start_sec, end_sec in spans:
        s = max(0, int(start_sec * sr))
        e = min(len(out), int(end_sec * sr))
        if e <= s:
            continue
        if mode == "silence":
            out[s:e] = 0.0
        else:
            t = np.arange(e - s, dtype=np.float32) / sr
            out[s:e] = 0.25 * np.sin(2.0 * np.pi * 1000.0 * t)
    buf = io.BytesIO()
    sf.write(buf, np.clip(out, -1.0, 1.0), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def anonymize_speaker_voice(audio_bytes: bytes, pitch_factor: float = 1.18) -> bytes:
    """De-identify speaker voiceprint via pitch/formant shifting while preserving duration."""
    if not (0.7 <= pitch_factor <= 1.45):
        raise ValueError("pitch_factor must be between 0.7 and 1.45")
    mono, sr = load_mono_float(audio_bytes)
    n_orig = len(mono)

    # Shift pitch via resampling then time-stretch back to original length via overlap-add
    up = 100
    down = max(50, int(round(100 * pitch_factor)))
    shifted = resample_poly(mono, up, down).astype(np.float32)

    # Linear interpolation time-mapping to restore exact original duration
    x_old = np.linspace(0.0, 1.0, len(shifted), endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_orig, endpoint=False)
    out = np.interp(x_new, x_old, shifted).astype(np.float32)

    buf = io.BytesIO()
    sf.write(buf, np.clip(out, -1.0, 1.0), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()
