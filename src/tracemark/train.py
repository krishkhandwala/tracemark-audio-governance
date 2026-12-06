"""Training script for TraceMark-Net v1 (local sanity-check & cloud GPU ready).

Trains the causal encoder + dual-head localized detector jointly through the
DifferentiableChannel using Multi-Resolution STFT perceptual loss + message/detection BCE.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from tracemark.audio import PAYLOAD_BITS, WINDOW_SAMPLES
from tracemark.channel import DifferentiableChannel
from tracemark.data import SpeechWindowDataset
from tracemark.losses import TraceMarkLoss
from tracemark.model import TraceMarkModel


def train_epoch(
    model: TraceMarkModel,
    channel: DifferentiableChannel,
    criterion: TraceMarkLoss,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    steps_per_epoch: int,
) -> dict[str, float]:
    model.train()
    totals = {"total": 0.0, "msg_bce": 0.0, "det_bce": 0.0, "mr_stft": 0.0, "bit_acc": 0.0}
    steps = 0

    for step, audio in enumerate(loader):
        if step >= steps_per_epoch:
            break
        audio = audio.to(device)  # [B, 1, T]
        bsz = audio.shape[0]
        bits = torch.randint(0, 2, (bsz, PAYLOAD_BITS), device=device, dtype=torch.float32)

        marked = model.encoder(audio, bits)
        distorted_marked = channel(marked)
        distorted_clean = channel(audio)

        # Positive (watermarked) forward
        msg_logits, det_pos = model.decoder.forward_localized(distorted_marked)
        # Negative (clean) forward to keep clean False Positive Rate low
        _, det_neg = model.decoder.forward_localized(distorted_clean)

        det_logits = torch.cat([det_pos, det_neg], dim=0)
        det_targets = torch.cat([torch.ones_like(det_pos), torch.zeros_like(det_neg)], dim=0)

        loss, metrics = criterion(audio, marked, msg_logits, bits, det_logits, det_targets)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()

        bit_acc = float(((torch.sigmoid(msg_logits) >= 0.5) == (bits >= 0.5)).float().mean().item())
        for k in ("total", "msg_bce", "det_bce", "mr_stft"):
            totals[k] += metrics[k]
        totals["bit_acc"] += bit_acc
        steps += 1

    return {k: round(v / max(1, steps), 4) for k, v in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TraceMark-Net v1")
    parser.add_argument("--data", type=str, required=True, help="Directory of training WAV files")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--steps-per-epoch", type=int, default=50)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--output", type=str, default="checkpoints/tracemark_v1.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = SpeechWindowDataset(args.data, window_samples=WINDOW_SAMPLES)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)

    model = TraceMarkModel(payload_bits=PAYLOAD_BITS, channels=args.channels).to(device)
    channel = DifferentiableChannel().to(device)
    criterion = TraceMarkLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history = []
    for epoch in range(1, args.epochs + 1):
        stats = train_epoch(model, channel, criterion, loader, optimizer, device, args.steps_per_epoch)
        scheduler.step()
        history.append({"epoch": epoch, **stats})
        print(f"Epoch {epoch:03d}/{args.epochs:03d} | " + " | ".join(f"{k}={v:.4f}" for k, v in stats.items()))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "architecture": "tracemark-net-v1",
            "channels": args.channels,
            "payload_bits": PAYLOAD_BITS,
            "history": history,
        },
        out_path,
    )
    meta_path = out_path.with_suffix(".json")
    meta_path.write_text(json.dumps({"architecture": "tracemark-net-v1", "history": history}, indent=2))
    print(f"Saved checkpoint to {out_path}")


if __name__ == "__main__":
    main()
