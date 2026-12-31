"""Universal audio decoding supporting WAV, FLAC, OGG, MP3, M4A, WebM, and WhatsApp Opus."""
from __future__ import annotations

import io
from math import gcd
import shutil
import subprocess
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def decode_audio_bytes(audio_bytes: bytes, target_sr: int | None = None) -> tuple[np.ndarray, int]:
    """Decode any common audio format (WAV/FLAC/OGG/MP3/M4A/WebM) to mono float32."""
    # Fast path: soundfile handles WAV, FLAC, OGG natively in memory
    try:
        data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        if target_sr and sr != target_sr:
            g = gcd(sr, target_sr)
            mono = resample_poly(mono, target_sr // g, sr // g).astype(np.float32)
            sr = target_sr
        return mono, sr
    except Exception:
        pass

    # Universal fallback: ffmpeg subprocess decodes MP3, M4A, AAC, WebM, WhatsApp Opus
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        out_sr = target_sr or 16_000
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                "pipe:0",
                "-ac",
                "1",
                "-ar",
                str(out_sr),
                "-f",
                "f32le",
                "pipe:1",
            ],
            input=audio_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            mono = np.frombuffer(proc.stdout, dtype=np.float32).copy()
            return mono, out_sr

    raise ValueError(
        "Unsupported audio format. Install ffmpeg to decode MP3/M4A/WebM/AAC, or upload WAV/FLAC/OGG."
    )
