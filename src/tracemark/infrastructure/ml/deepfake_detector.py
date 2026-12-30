"""Passive AI voice / deepfake detection adapters (Layer 2 verification).

Unlike active watermarking (which proves provenance for audio signed at creation),
passive deepfake detection analyzes raw acoustic artifacts using a trained neural
classifier (e.g. fine-tuned Wav2Vec2 / WavLM) to flag synthetic or cloned voices
even when no watermark is present.
"""
from __future__ import annotations

import io
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from tracemark.application.ports import DeepfakeResult

SPOOF_KEYWORDS = ("fake", "spoof", "synthetic", "ai", "generated", "deepfake", "clone")
HUMAN_KEYWORDS = ("real", "bonafide", "human", "authentic", "genuine")


class UnconfiguredDeepfakeDetector:
    @property
    def is_ready(self) -> bool:
        return False

    @property
    def model_id(self) -> str | None:
        return None

    def analyze(self, audio: bytes) -> DeepfakeResult:
        raise RuntimeError(
            "Passive deepfake detector is not configured. "
            "Set TRACEMARK_DEEPFAKE_DETECTOR=hf (and install transformers + torch) to enable."
        )


class HuggingFaceDeepfakeDetector:
    """Pretrained or fine-tuned Hugging Face audio classification model (Wav2Vec2 / WavLM)."""

    TARGET_SR = 16_000
    MAX_SECONDS = 30

    def __init__(
        self,
        model_id: str = "MelodyMachine/Deepfake-audio-detection-V2",
        device: str | None = None,
        spoof_threshold: float = 0.60,
        human_threshold: float = 0.40,
    ):
        import torch
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

        self._model_id = model_id
        self.spoof_threshold = spoof_threshold
        self.human_threshold = human_threshold
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_id)
        self.model = AutoModelForAudioClassification.from_pretrained(model_id).to(self.device).eval()

    @property
    def is_ready(self) -> bool:
        return True

    @property
    def model_id(self) -> str | None:
        return self._model_id

    @staticmethod
    def _load_16k_mono(audio: bytes) -> np.ndarray:
        data, sr = sf.read(io.BytesIO(audio), dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        if sr != HuggingFaceDeepfakeDetector.TARGET_SR:
            g = gcd(sr, HuggingFaceDeepfakeDetector.TARGET_SR)
            mono = resample_poly(
                mono,
                HuggingFaceDeepfakeDetector.TARGET_SR // g,
                sr // g,
            ).astype(np.float32)
        max_samples = HuggingFaceDeepfakeDetector.TARGET_SR * HuggingFaceDeepfakeDetector.MAX_SECONDS
        if len(mono) > max_samples:
            mono = mono[:max_samples]
        return mono

    def _score_waveform(self, waveform: np.ndarray) -> tuple[float, dict[str, float]]:
        import torch

        inputs = self.feature_extractor(
            waveform,
            sampling_rate=self.TARGET_SR,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        id2label = getattr(self.model.config, "id2label", None) or {i: str(i) for i in range(len(probs))}
        raw_scores: dict[str, float] = {}
        spoof_prob: float | None = None
        human_prob: float | None = None

        for idx, p in enumerate(probs):
            label = str(id2label.get(idx, idx))
            prob_val = round(float(p), 4)
            raw_scores[label] = prob_val
            low = label.lower()
            if any(k in low for k in SPOOF_KEYWORDS):
                spoof_prob = prob_val if spoof_prob is None else max(spoof_prob, prob_val)
            elif any(k in low for k in HUMAN_KEYWORDS):
                human_prob = prob_val if human_prob is None else max(human_prob, prob_val)

        if spoof_prob is None and human_prob is not None:
            spoof_prob = round(1.0 - human_prob, 4)
        elif spoof_prob is None:
            spoof_prob = round(float(probs[1]) if len(probs) > 1 else float(probs[0]), 4)

        return spoof_prob, raw_scores

    def analyze(self, audio: bytes) -> DeepfakeResult:
        waveform = self._load_16k_mono(audio)
        spoof_prob, raw_scores = self._score_waveform(waveform)

        # Temporal sliding-window localization (2.0s windows, 1.5s hop) to pinpoint spliced deepfakes
        win = int(self.TARGET_SR * 2.0)
        hop = int(self.TARGET_SR * 1.5)
        timeline: list[dict[str, float]] = []
        if len(waveform) >= win:
            for start in range(0, len(waveform) - win + 1, hop):
                seg = waveform[start : start + win]
                seg_spoof, _ = self._score_waveform(seg)
                timeline.append(
                    {
                        "start_sec": round(start / self.TARGET_SR, 2),
                        "end_sec": round((start + win) / self.TARGET_SR, 2),
                        "spoof_probability": seg_spoof,
                    }
                )
        else:
            timeline.append(
                {
                    "start_sec": 0.0,
                    "end_sec": round(len(waveform) / self.TARGET_SR, 2),
                    "spoof_probability": spoof_prob,
                }
            )

        authenticity = round(max(0.0, min(1.0, 1.0 - spoof_prob)), 4)
        if spoof_prob >= self.spoof_threshold:
            verdict = "likely_synthetic"
        elif spoof_prob <= self.human_threshold:
            verdict = "likely_human"
        else:
            verdict = "uncertain"

        return DeepfakeResult(
            verdict=verdict,
            spoof_probability=spoof_prob,
            authenticity_score=authenticity,
            model_id=self._model_id,
            raw_scores=raw_scores,
            timeline=timeline,
        )
