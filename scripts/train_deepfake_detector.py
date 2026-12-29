"""Fine-tune a pretrained WavLM / Wav2Vec2-XLS-R model for passive AI voice / deepfake detection.

Expected directory layout:
    data/deepfake/
      train/
        bonafide/*.wav   # Real human speech
        spoof/*.wav      # AI-generated / cloned speech (ASVspoof, ElevenLabs, XTTS, etc.)
      val/
        bonafide/*.wav
        spoof/*.wav

Usage:
    python scripts/train_deepfake_detector.py \
        --data-dir data/deepfake \
        --base-model microsoft/wavlm-base-plus \
        --output-dir checkpoints/tracemark-deepfake-v1 \
        --epochs 5 --batch-size 8

Once trained, point TraceMark directly at the saved checkpoint:
    TRACEMARK_DEEPFAKE_DETECTOR=hf
    TRACEMARK_DEEPFAKE_MODEL_ID=./checkpoints/tracemark-deepfake-v1
"""
from __future__ import annotations

import argparse
from math import gcd
from pathlib import Path
import random

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

TARGET_SR = 16_000
LABEL2ID = {"bonafide": 0, "spoof": 1}
ID2LABEL = {0: "bonafide", 1: "spoof"}


def load_clip(path: Path, max_seconds: float = 4.0, augment: bool = False) -> np.ndarray:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != TARGET_SR:
        g = gcd(sr, TARGET_SR)
        mono = resample_poly(mono, TARGET_SR // g, sr // g).astype(np.float32)

    target_len = int(TARGET_SR * max_seconds)
    if len(mono) > target_len:
        start = random.randint(0, len(mono) - target_len) if augment else 0
        mono = mono[start : start + target_len]
    elif len(mono) < target_len:
        mono = np.pad(mono, (0, target_len - len(mono)))

    if augment:
        # Random gain (-6 dB to +3 dB)
        mono = mono * (10.0 ** (random.uniform(-6.0, 3.0) / 20.0))
        # Random additive Gaussian noise (15-35 dB SNR) with 50% probability
        if random.random() < 0.5:
            rms = float(np.sqrt(np.mean(mono ** 2)) + 1e-8)
            snr_db = random.uniform(15.0, 35.0)
            noise_std = rms / (10.0 ** (snr_db / 20.0))
            mono = mono + np.random.normal(0.0, noise_std, size=mono.shape).astype(np.float32)
        mono = np.clip(mono, -1.0, 1.0)
    return mono


class DeepfakeAudioDataset(Dataset):
    def __init__(self, split_dir: Path, max_seconds: float = 4.0, augment: bool = False):
        self.samples: list[tuple[Path, int]] = []
        for label_name, label_id in LABEL2ID.items():
            folder = split_dir / label_name
            if not folder.exists():
                continue
            for ext in ("*.wav", "*.flac", "*.ogg"):
                for p in sorted(folder.glob(ext)):
                    self.samples.append((p, label_id))
        if not self.samples:
            raise ValueError(f"No audio files found under {split_dir}/(bonafide|spoof)")
        self.max_seconds = max_seconds
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, int]:
        path, label = self.samples[idx]
        return load_clip(path, max_seconds=self.max_seconds, augment=self.augment), label


def compute_eer(labels: np.ndarray, scores: np.ndarray) -> float:
    """Compute Equal Error Rate (EER) where FAR == FRR."""
    thresholds = np.linspace(0.0, 1.0, 501)
    best_diff = 1.0
    eer = 0.5
    pos = labels == 1
    neg = labels == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return 0.0
    for t in thresholds:
        preds = scores >= t
        far = float((preds & neg).sum() / neg.sum())
        frr = float(((~preds) & pos).sum() / pos.sum())
        diff = abs(far - frr)
        if diff < best_diff:
            best_diff = diff
            eer = 0.5 * (far + frr)
    return eer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TraceMark passive deepfake detector")
    parser.add_argument("--data-dir", type=Path, required=True, help="Root folder containing train/ and val/")
    parser.add_argument("--base-model", type=str, default="microsoft/wavlm-base-plus")
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/tracemark-deepfake-v1"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-seconds", type=float, default=4.0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training passive deepfake detector on {device} using {args.base_model}")

    feature_extractor = AutoFeatureExtractor.from_pretrained(args.base_model)
    model = AutoModelForAudioClassification.from_pretrained(
        args.base_model,
        num_labels=2,
        label2id=LABEL2ID,
        id2label=ID2LABEL,
        ignore_mismatched_sizes=True,
    ).to(device)

    train_ds = DeepfakeAudioDataset(args.data_dir / "train", max_seconds=args.max_seconds, augment=True)
    val_ds = DeepfakeAudioDataset(args.data_dir / "val", max_seconds=args.max_seconds, augment=False)

    def collate(batch):
        waves = [b[0] for b in batch]
        labels = torch.tensor([b[1] for b in batch], dtype=torch.long)
        inputs = feature_extractor(waves, sampling_rate=TARGET_SR, return_tensors="pt", padding=True)
        return inputs, labels

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    best_eer = 1.0
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for inputs, labels in train_loader:
            inputs = {k: v.to(device) for k, v in inputs.items()}
            labels = labels.to(device)
            optimizer.zero_grad()
            out = model(**inputs, labels=labels)
            out.loss.backward()
            optimizer.step()
            total_loss += float(out.loss.item())

        model.eval()
        val_labels, val_scores = [], []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = {k: v.to(device) for k, v in inputs.items()}
                probs = torch.softmax(model(**inputs).logits, dim=-1)[:, 1].cpu().numpy()
                val_scores.extend(probs.tolist())
                val_labels.extend(labels.numpy().tolist())

        eer = compute_eer(np.array(val_labels), np.array(val_scores))
        avg_loss = total_loss / max(1, len(train_loader))
        print(f"Epoch {epoch}/{args.epochs} | train_loss={avg_loss:.4f} | val_EER={eer * 100:.2f}%")

        if eer <= best_eer:
            best_eer = eer
            model.save_pretrained(args.output_dir)
            feature_extractor.save_pretrained(args.output_dir)
            print(f"  -> Saved new best checkpoint to {args.output_dir} (EER={eer * 100:.2f}%)")


if __name__ == "__main__":
    main()
