"""Robustness, quality, and false-positive evaluation harness for TraceMark engines.

Benchmarks any WatermarkEngine (dsp, audioseal, pytorch) across:
- Signal quality: SNR (dB) and SI-SDR (dB)
- Clean false-positive rate (FPR) on unwatermarked audio
- Attack matrix: additive noise, gain, telephony resampling, low-pass filtering,
  non-grid-aligned cropping, room reverberation, and optional FFmpeg MP3/Opus codecs.

Run via CLI:
    python -m tracemark.eval --engine dsp --clips 5 --output eval_report.json
    python -m tracemark.eval --engine audioseal --data data/raw/test --output eval_audioseal.json
"""
from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt

from tracemark.application.ports import WatermarkEngine


# ---------------------------------------------------------------------------
# Audio helpers & quality metrics
# ---------------------------------------------------------------------------

def _read_wav(audio: bytes) -> tuple[np.ndarray, int]:
    data, sr = sf.read(io.BytesIO(audio), dtype="float32", always_2d=True)
    return data.mean(axis=1), sr


def _write_wav(x: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.clip(x, -1.0, 1.0).astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def compute_snr_db(ref: np.ndarray, est: np.ndarray) -> float:
    n = min(len(ref), len(est))
    r, e = ref[:n].astype(np.float64), est[:n].astype(np.float64)
    noise = e - r
    p_sig = float(np.mean(r ** 2)) + 1e-12
    p_noise = float(np.mean(noise ** 2)) + 1e-12
    return round(10.0 * np.log10(p_sig / p_noise), 2)


def compute_sisdr_db(ref: np.ndarray, est: np.ndarray) -> float:
    n = min(len(ref), len(est))
    r = ref[:n].astype(np.float64) - np.mean(ref[:n])
    e = est[:n].astype(np.float64) - np.mean(est[:n])
    proj = (np.dot(e, r) / (np.dot(r, r) + 1e-12)) * r
    noise = e - proj
    return round(10.0 * np.log10((np.dot(proj, proj) + 1e-12) / (np.dot(noise, noise) + 1e-12)), 2)


def bit_error_rate(expected: bytes, actual: bytes) -> float:
    if len(expected) != len(actual):
        return 1.0
    diff_bits = sum(bin(a ^ b).count("1") for a, b in zip(expected, actual))
    return diff_bits / (len(expected) * 8)


def generate_synthetic_clip(seed: int, seconds: float = 20.0, sr: int = 16_000) -> bytes:
    """Generate a speech-like modulated harmonic test clip when no real WAV dataset is provided."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr), dtype=np.float32) / sr
    f0 = rng.uniform(110.0, 220.0)
    x = np.zeros_like(t)
    for k in range(1, 7):
        mod = 0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(1.5, 5.5) * t + rng.uniform(0, 6.28))
        x += (0.12 / k) * mod * np.sin(2 * np.pi * (f0 * k) * t)
    x += rng.normal(0.0, 0.002, size=len(t)).astype(np.float32)
    return _write_wav(x, sr)


# ---------------------------------------------------------------------------
# Attack transforms (WAV bytes -> WAV bytes)
# ---------------------------------------------------------------------------

def attack_clean(audio: bytes) -> bytes:
    return audio


def attack_noise(snr_db: float, seed: int = 42) -> Callable[[bytes], bytes]:
    def _fn(audio: bytes) -> bytes:
        x, sr = _read_wav(audio)
        rng = np.random.default_rng(seed)
        sig_power = float(np.mean(x ** 2)) + 1e-12
        noise_power = sig_power / (10.0 ** (snr_db / 10.0))
        noise = rng.normal(0.0, np.sqrt(noise_power), size=len(x)).astype(np.float32)
        return _write_wav(x + noise, sr)
    return _fn


def attack_gain(factor: float) -> Callable[[bytes], bytes]:
    def _fn(audio: bytes) -> bytes:
        x, sr = _read_wav(audio)
        return _write_wav(x * factor, sr)
    return _fn


def attack_resample_8khz(audio: bytes) -> bytes:
    x, sr = _read_wav(audio)
    down = resample_poly(x, 8000, sr)
    up = resample_poly(down, sr, 8000)[: len(x)]
    return _write_wav(up, sr)


def attack_lowpass(cutoff_hz: float = 3400.0) -> Callable[[bytes], bytes]:
    def _fn(audio: bytes) -> bytes:
        x, sr = _read_wav(audio)
        nyq = sr / 2.0
        if cutoff_hz >= nyq:
            return audio
        sos = butter(6, cutoff_hz / nyq, btype="low", output="sos")
        y = sosfilt(sos, x)
        return _write_wav(y, sr)
    return _fn


def attack_crop_shift(shift_seconds: float = 0.25) -> Callable[[bytes], bytes]:
    """Drop the first `shift_seconds` to test non-grid-aligned synchronization."""
    def _fn(audio: bytes) -> bytes:
        x, sr = _read_wav(audio)
        cut = int(shift_seconds * sr)
        if cut >= len(x):
            return audio
        return _write_wav(x[cut:], sr)
    return _fn


def attack_reverb(rt60: float = 0.25) -> Callable[[bytes], bytes]:
    """Convolve with a synthetic exponential-decay room impulse response."""
    def _fn(audio: bytes) -> bytes:
        x, sr = _read_wav(audio)
        rng = np.random.default_rng(123)
        rir_len = int(rt60 * sr)
        t = np.arange(rir_len, dtype=np.float32) / sr
        decay = np.exp(-6.9 * t / rt60)
        rir = rng.normal(0.0, 1.0, size=rir_len).astype(np.float32) * decay
        rir[0] = 1.0
        rir /= np.linalg.norm(rir) + 1e-8
        y = fftconvolve(x, rir, mode="full")[: len(x)]
        return _write_wav(y, sr)
    return _fn


def _ffmpeg_transcode(audio: bytes, codec: str, bitrate: str, ext: str) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        inp = Path(tmp) / "in.wav"
        mid = Path(tmp) / f"mid.{ext}"
        out = Path(tmp) / "out.wav"
        inp.write_bytes(audio)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(inp), "-c:a", codec, "-b:a", bitrate, str(mid)],
            check=True,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(mid), str(out)],
            check=True,
        )
        return out.read_bytes()


def build_default_attacks(include_ffmpeg: bool = True) -> dict[str, Callable[[bytes], bytes]]:
    attacks: dict[str, Callable[[bytes], bytes]] = {
        "clean": attack_clean,
        "noise_20db": attack_noise(20.0),
        "noise_10db": attack_noise(10.0),
        "gain_0.5x": attack_gain(0.5),
        "resample_8khz": attack_resample_8khz,
        "lowpass_3400hz": attack_lowpass(3400.0),
        "crop_shift_0.25s": attack_crop_shift(0.25),
        "reverb_room": attack_reverb(0.25),
    }
    if include_ffmpeg and shutil.which("ffmpeg"):
        attacks["mp3_64k"] = lambda a: _ffmpeg_transcode(a, "libmp3lame", "64k", "mp3")
        attacks["opus_16k"] = lambda a: _ffmpeg_transcode(a, "libopus", "16k", "ogg")
    return attacks


# ---------------------------------------------------------------------------
# Evaluation runner
# ---------------------------------------------------------------------------

@dataclass
class AttackMetrics:
    attack: str
    clips: int
    detection_rate: float
    exact_payload_rate: float
    mean_ber_when_detected: float | None
    mean_confidence: float


@dataclass
class EvalReport:
    engine_name: str
    model_version: str | None
    evaluated_at: str
    num_clips: int
    mean_snr_db: float
    mean_sisdr_db: float
    clean_false_positive_rate: float
    attacks: list[AttackMetrics]


def evaluate_engine(
    engine: WatermarkEngine,
    clips: list[bytes],
    attacks: dict[str, Callable[[bytes], bytes]] | None = None,
) -> EvalReport:
    if not clips:
        raise ValueError("At least one audio clip is required for evaluation")
    attacks = attacks or build_default_attacks()

    # 1. Clean false-positive rate
    clean_fps = 0
    for clip in clips:
        det = engine.detect(clip)
        if det.detected:
            clean_fps += 1
    fpr = clean_fps / len(clips)

    # 2. Embed all clips and measure signal quality
    marked_pairs: list[tuple[bytes, bytes]] = []  # (marked_wav, payload)
    snrs: list[float] = []
    sisdrs: list[float] = []
    for clip in clips:
        payload = os.urandom(16)
        marked = engine.embed(clip, payload)
        ref_x, _ = _read_wav(clip)
        est_x, _ = _read_wav(marked)
        snrs.append(compute_snr_db(ref_x, est_x))
        sisdrs.append(compute_sisdr_db(ref_x, est_x))
        marked_pairs.append((marked, payload))

    # 3. Run attack matrix
    attack_results: list[AttackMetrics] = []
    for name, fn in attacks.items():
        detected_count = 0
        exact_count = 0
        bers: list[float] = []
        confs: list[float] = []
        for marked, payload in marked_pairs:
            attacked = fn(marked)
            det = engine.detect(attacked)
            confs.append(det.confidence or 0.0)
            if det.detected:
                detected_count += 1
                if det.payload == payload:
                    exact_count += 1
                if det.payload is not None:
                    bers.append(bit_error_rate(payload, det.payload))
        attack_results.append(
            AttackMetrics(
                attack=name,
                clips=len(clips),
                detection_rate=round(detected_count / len(clips), 4),
                exact_payload_rate=round(exact_count / len(clips), 4),
                mean_ber_when_detected=round(float(np.mean(bers)), 4) if bers else None,
                mean_confidence=round(float(np.mean(confs)), 4),
            )
        )

    return EvalReport(
        engine_name=engine.engine_name,
        model_version=engine.model_version,
        evaluated_at=datetime.now(timezone.utc).isoformat(),
        num_clips=len(clips),
        mean_snr_db=round(float(np.mean(snrs)), 2),
        mean_sisdr_db=round(float(np.mean(sisdrs)), 2),
        clean_false_positive_rate=round(fpr, 4),
        attacks=attack_results,
    )


def format_markdown_report(report: EvalReport) -> str:
    lines = [
        f"## TraceMark Evaluation Report — `{report.engine_name}` ({report.model_version})",
        f"- **Clips:** {report.num_clips} | **Mean SNR:** {report.mean_snr_db} dB | **Mean SI-SDR:** {report.mean_sisdr_db} dB | **Clean FPR:** {report.clean_false_positive_rate * 100:.2f}%",
        "",
        "| Attack | Detection Rate | Exact 128-bit Match | Mean BER (when detected) | Mean Confidence |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for a in report.attacks:
        ber_str = f"{a.mean_ber_when_detected:.4f}" if a.mean_ber_when_detected is not None else "—"
        lines.append(
            f"| `{a.attack}` | {a.detection_rate * 100:.1f}% | {a.exact_payload_rate * 100:.1f}% | {ber_str} | {a.mean_confidence:.3f} |"
        )
    return "\n".join(lines)


def _load_engine(name: str, checkpoint: str | None = None) -> WatermarkEngine:
    if name == "dsp":
        from tracemark.infrastructure.ml.dsp_engine import SpreadSpectrumWatermarkEngine
        return SpreadSpectrumWatermarkEngine()
    if name == "audioseal":
        from tracemark.infrastructure.ml.audioseal_engine import AudioSealWatermarkEngine
        return AudioSealWatermarkEngine()
    if name == "pytorch":
        if not checkpoint:
            raise ValueError("--checkpoint is required for --engine pytorch")
        from tracemark.infrastructure.ml.pytorch_engine import PyTorchWatermarkEngine
        return PyTorchWatermarkEngine(checkpoint)
    raise ValueError(f"Unknown engine: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a TraceMark watermark engine")
    parser.add_argument("--engine", choices=["dsp", "audioseal", "pytorch"], default="dsp")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--data", type=str, default=None, help="Directory of WAV files to evaluate")
    parser.add_argument("--clips", type=int, default=3, help="Number of synthetic clips if --data is omitted")
    parser.add_argument("--seconds", type=float, default=20.0, help="Duration of each synthetic clip")
    parser.add_argument("--output", type=str, default=None, help="Optional path to write JSON report")
    args = parser.parse_args()

    engine = _load_engine(args.engine, args.checkpoint)
    if args.data:
        wav_paths = sorted(Path(args.data).rglob("*.wav"))[: args.clips]
        clips = [p.read_bytes() for p in wav_paths]
    else:
        clips = [generate_synthetic_clip(seed=i, seconds=args.seconds) for i in range(args.clips)]

    report = evaluate_engine(engine, clips)
    print(format_markdown_report(report))

    if args.output:
        Path(args.output).write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {args.output}")


if __name__ == "__main__":
    main()
