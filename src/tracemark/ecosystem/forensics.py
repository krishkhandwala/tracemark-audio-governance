"""Deep Audio Signal Forensics & Tamper / Splice / Replay Analysis."""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from math import gcd
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


TARGET_SR = 16_000


@dataclass(frozen=True)
class ForensicsReport:
    duration_sec: float
    sample_rate: int
    estimated_snr_db: float
    clipping_ratio: float
    effective_bandwidth_hz: float
    channel_profile: str  # "telephony_8k" | "voip_16k" | "wideband_studio"
    spectral_flatness: float
    spectral_centroid_hz: float
    replay_risk_score: float  # 0.0 - 1.0
    splice_anomalies: list[dict[str, float]] = field(default_factory=list)
    tamper_risk_score: float = 0.0  # 0.0 - 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "duration_sec": self.duration_sec,
            "sample_rate": self.sample_rate,
            "estimated_snr_db": self.estimated_snr_db,
            "clipping_ratio": self.clipping_ratio,
            "effective_bandwidth_hz": self.effective_bandwidth_hz,
            "channel_profile": self.channel_profile,
            "spectral_flatness": self.spectral_flatness,
            "spectral_centroid_hz": self.spectral_centroid_hz,
            "replay_risk_score": self.replay_risk_score,
            "splice_anomalies": self.splice_anomalies,
            "tamper_risk_score": self.tamper_risk_score,
        }


def load_mono_float(audio_bytes: bytes, target_sr: int | None = None) -> tuple[np.ndarray, int]:
    data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if target_sr and sr != target_sr:
        g = gcd(sr, target_sr)
        mono = resample_poly(mono, target_sr // g, sr // g).astype(np.float32)
        sr = target_sr
    return mono, sr


def analyze_audio_forensics(audio_bytes: bytes) -> ForensicsReport:
    """Compute acoustic quality, bandwidth profile, replay risk, and splice discontinuities."""
    mono_orig, orig_sr = load_mono_float(audio_bytes)
    duration_sec = round(len(mono_orig) / max(1, orig_sr), 3)
    clipping_ratio = round(float(np.mean(np.abs(mono_orig) >= 0.99)), 5)

    # Analyze at 16 kHz for consistent spectral features
    if orig_sr != TARGET_SR:
        g = gcd(orig_sr, TARGET_SR)
        mono = resample_poly(mono_orig, TARGET_SR // g, orig_sr // g).astype(np.float32)
        sr = TARGET_SR
    else:
        mono = mono_orig
        sr = orig_sr

    frame_len = int(sr * 0.05)  # 50 ms frames
    hop = int(sr * 0.025)       # 25 ms hop
    if len(mono) < frame_len:
        mono = np.pad(mono, (0, frame_len - len(mono)))

    n_frames = max(1, 1 + (len(mono) - frame_len) // hop)
    frame_rms = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        seg = mono[i * hop : i * hop + frame_len]
        frame_rms[i] = float(np.sqrt(np.mean(seg ** 2)) + 1e-9)

    # Estimate SNR from 15th percentile (noise floor) vs 90th percentile (speech peaks)
    noise_floor = float(np.percentile(frame_rms, 15))
    signal_peak = float(np.percentile(frame_rms, 90))
    snr_db = round(float(20.0 * np.log10((signal_peak + 1e-9) / (noise_floor + 1e-9))), 2)

    # Global spectrum analysis
    window = np.hanning(len(mono))
    spec = np.abs(np.fft.rfft(mono * window)) + 1e-12
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / sr)
    power = spec ** 2
    cum_power = np.cumsum(power) / np.sum(power)
    bw_idx = int(np.searchsorted(cum_power, 0.95))
    effective_bw = round(float(freqs[min(bw_idx, len(freqs) - 1)]), 1)

    if effective_bw <= 3600.0 or orig_sr <= 8000:
        channel_profile = "telephony_8k"
    elif effective_bw <= 7200.0 or orig_sr <= 16000:
        channel_profile = "voip_16k"
    else:
        channel_profile = "wideband_studio"

    # Spectral flatness (geometric mean / arithmetic mean) & centroid
    geo_mean = float(np.exp(np.mean(np.log(spec))))
    arith_mean = float(np.mean(spec))
    spectral_flatness = round(min(1.0, max(0.0, geo_mean / max(1e-12, arith_mean))), 4)
    spectral_centroid = round(float(np.sum(freqs * spec) / np.sum(spec)), 1)

    # Splice / copy-paste discontinuity detection via sudden local noise-floor / energy jumps
    splice_anomalies: list[dict[str, float]] = []
    if n_frames >= 20:
        log_rms = np.log10(frame_rms + 1e-8)
        diffs = np.abs(np.diff(log_rms))
        med = float(np.median(diffs))
        mad = float(np.median(np.abs(diffs - med)) + 1e-6)
        z_scores = (diffs - med) / (1.4826 * mad)
        # Keep top sharp anomalies > 6 sigma spaced at least 0.5s apart
        last_t = -1.0
        for idx in np.where(z_scores > 6.5)[0]:
            t_sec = round(float(idx * hop / sr), 2)
            if t_sec - last_t >= 0.5:
                splice_anomalies.append(
                    {
                        "timestamp_sec": t_sec,
                        "severity": round(min(1.0, float(z_scores[idx]) / 15.0), 3),
                    }
                )
                last_t = t_sec

    # Replay attack heuristic: low bandwidth + high clipping or flat spectrum + low SNR
    replay_score = 0.0
    if channel_profile == "telephony_8k":
        replay_score += 0.25
    if snr_db < 14.0:
        replay_score += 0.25
    if clipping_ratio > 0.01:
        replay_score += 0.25
    if spectral_flatness > 0.35:
        replay_score += 0.25
    replay_risk = round(min(1.0, replay_score), 3)

    tamper_risk = round(min(1.0, len(splice_anomalies) * 0.22 + clipping_ratio * 2.0), 3)

    return ForensicsReport(
        duration_sec=duration_sec,
        sample_rate=orig_sr,
        estimated_snr_db=snr_db,
        clipping_ratio=clipping_ratio,
        effective_bandwidth_hz=effective_bw,
        channel_profile=channel_profile,
        spectral_flatness=spectral_flatness,
        spectral_centroid_hz=spectral_centroid,
        replay_risk_score=replay_risk,
        splice_anomalies=splice_anomalies[:10],
        tamper_risk_score=tamper_risk,
    )
