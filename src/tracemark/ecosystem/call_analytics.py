"""Real-Time Call Analytics: VAD, Prosody/Cadence Dynamics & Social Engineering Risk Scanner."""
from __future__ import annotations

import re
from typing import Any
import numpy as np

from tracemark.ecosystem.forensics import TARGET_SR, load_mono_float


FRAUD_PATTERNS: list[tuple[str, str, int]] = [
    ("URGENT_WIRE", r"\b(wire transfer|urgent transfer|send funds|swift code|routing number|crypto wallet)\b", 35),
    ("OTP_HARVESTING", r"\b(one[- ]time (code|password)|otp|verification code|read me the code|2fa|mfa code)\b", 40),
    ("SECRECY_PRESSURE", r"\b(do not tell|keep this confidential|strictly confidential|don't mention|bypass approval)\b", 30),
    ("EXECUTIVE_IMPERSONATION", r"\b(this is the ceo|speaking as the cfo|board approval|acquisition deal|override policy)\b", 25),
    ("DEADLINE_COERCION", r"\b(within (10|15|30) minutes|right now|immediately|before close of business)\b", 20),
]


def analyze_call_dynamics(audio_bytes: bytes, transcript: str | None = None) -> dict[str, Any]:
    """Analyze Voice Activity Detection (VAD), speaking cadence, prosody flatness, and transcript fraud risk."""
    mono, sr = load_mono_float(audio_bytes, target_sr=TARGET_SR)
    frame_len = int(sr * 0.03)  # 30 ms frames
    hop = int(sr * 0.015)       # 15 ms hop
    if len(mono) < frame_len:
        mono = np.pad(mono, (0, frame_len - len(mono)))

    n_frames = 1 + (len(mono) - frame_len) // hop
    energies = np.empty(n_frames, dtype=np.float32)
    zcr = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        seg = mono[i * hop : i * hop + frame_len]
        energies[i] = float(np.sqrt(np.mean(seg ** 2)) + 1e-9)
        zcr[i] = float(np.mean(np.abs(np.diff(np.signbit(seg).astype(np.float32)))))

    # Adaptive VAD threshold
    thresh = max(0.01, float(np.percentile(energies, 25)) * 2.2)
    active = energies > thresh
    speech_ratio = round(float(np.mean(active)), 3)

    # Count speech bursts / pauses
    transitions = np.diff(active.astype(int))
    speech_segments = int(np.sum(transitions == 1)) + (1 if active[0] else 0)
    duration_sec = round(len(mono) / sr, 2)

    # Energy dynamic range on active frames (flat energy = suspicious robotic/TTS cadence)
    active_e = energies[active]
    if len(active_e) > 5:
        energy_cv = round(float(np.std(active_e) / (np.mean(active_e) + 1e-8)), 3)
    else:
        energy_cv = 0.0

    # Transcript social engineering & BEC fraud scanner
    fraud_signals: list[dict[str, Any]] = []
    fraud_score = 0
    if transcript:
        low = transcript.lower()
        for rule_id, pattern, weight in FRAUD_PATTERNS:
            m = re.search(pattern, low)
            if m:
                fraud_score += weight
                fraud_signals.append({"rule": rule_id, "matched_phrase": m.group(0), "weight": weight})
    fraud_score = min(100, fraud_score)

    return {
        "duration_sec": duration_sec,
        "speech_ratio": speech_ratio,
        "silence_ratio": round(1.0 - speech_ratio, 3),
        "speech_bursts": speech_segments,
        "energy_variability": energy_cv,
        "avg_zero_crossing_rate": round(float(np.mean(zcr)), 4),
        "social_engineering_risk_score": fraud_score,
        "fraud_signals": fraud_signals,
    }
