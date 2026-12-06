from __future__ import annotations
import argparse
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from .audio import PAYLOAD_BITS, distort
from .data import SpeechWindows
from .model import TraceMarkModel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw/train")
    parser.add_argument("--output", default="checkpoints/tracemark.pt")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--steps-per-epoch", type=int, default=100)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    dataset = SpeechWindows(args.data)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    model = TraceMarkModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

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

        denom = min(len(loader), args.steps_per_epoch)
        print(f"epoch={epoch+1} loss={totals['loss']/denom:.4f} bit_acc={totals['bit_acc']/denom:.4f} audio_mse={totals['audio_mse']/denom:.6f}")
        torch.save({"model": model.state_dict(), "epoch": epoch + 1, "payload_bits": PAYLOAD_BITS}, output)
    print(f"Saved checkpoint: {output}")

if __name__ == "__main__":
    main()
