"""Training script for TraceMark-Net v1 (local sanity-check & cloud GPU ready).

Trains the causal encoder + dual-head localized detector jointly through the
DifferentiableChannel using Multi-Resolution STFT perceptual loss + message/detection BCE.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from .audio import PAYLOAD_BITS, distort
from .data import SpeechWindows
from .model import TraceMarkModel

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
    difficulty: float = 1.0,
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
        distorted_marked = channel(marked, difficulty=difficulty)
        distorted_clean = channel(audio, difficulty=difficulty)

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
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw/train")
    parser.add_argument("--output", default="checkpoints/tracemark.pt")
    parser = argparse.ArgumentParser(description="Train TraceMark-Net v1")
    parser.add_argument("--data", type=str, required=True, help="Directory of training WAV files")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--steps-per-epoch", type=int, default=100)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--steps-per-epoch", type=int, default=50)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--warmup-epochs", type=int, default=5, help="Epochs to ramp channel difficulty 0.2 -> 1.0")
    parser.add_argument("--output", type=str, default="checkpoints/tracemark_v1.pt")
    args = parser.parse_args()

    device = torch.device(args.device)
    dataset = SpeechWindows(args.data)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    model = TraceMarkModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = SpeechWindowDataset(args.data, window_samples=WINDOW_SAMPLES)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)

    for epoch in range(args.epochs):
        model.train()
        totals = {"loss": 0.0, "bit_acc": 0.0, "audio_mse": 0.0}
        for step, clean in enumerate(loader):
            if step >= args.steps_per_epoch:
                break
            clean = clean.to(device)
            message = torch.randint(0, 2, (clean.shape[0], PAYLOAD_BITS), device=device).float()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                marked = model.encoder(clean, message)
                channel = distort(marked)
                logits = model.decoder(channel)
                message_loss = F.binary_cross_entropy_with_logits(logits, message)
                audio_loss = F.mse_loss(marked, clean)
                # Keep the watermark subtle while prioritizing reliable bit recovery.
                loss = message_loss + 8.0 * audio_loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            with torch.no_grad():
                acc = ((logits >= 0) == (message >= 0.5)).float().mean().item()
            totals["loss"] += loss.item()
            totals["bit_acc"] += acc
            totals["audio_mse"] += audio_loss.item()
    model = TraceMarkModel(payload_bits=PAYLOAD_BITS, channels=args.channels).to(device)
    channel = DifferentiableChannel().to(device)
    criterion = TraceMarkLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

        denom = min(len(loader), args.steps_per_epoch)
        print(f"epoch={epoch+1} loss={totals['loss']/denom:.4f} bit_acc={totals['bit_acc']/denom:.4f} audio_mse={totals['audio_mse']/denom:.6f}")
        torch.save({"model": model.state_dict(), "epoch": epoch + 1, "payload_bits": PAYLOAD_BITS}, output)
    print(f"Saved checkpoint: {output}")
    history = []
    for epoch in range(1, args.epochs + 1):
        difficulty = min(1.0, 0.2 + 0.8 * (epoch - 1) / max(1, args.warmup_epochs))
        stats = train_epoch(
            model, channel, criterion, loader, optimizer, device, args.steps_per_epoch, difficulty=difficulty
        )
        scheduler.step()
        history.append({"epoch": epoch, "difficulty": round(difficulty, 2), **stats})
        print(
            f"Epoch {epoch:03d}/{args.epochs:03d} (diff={difficulty:.2f}) | "
            + " | ".join(f"{k}={v:.4f}" for k, v in stats.items())
        )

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
