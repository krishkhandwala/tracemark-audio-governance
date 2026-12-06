from __future__ import annotations
import json
import secrets
from pathlib import Path
import typer
import torch
from .audio import load_audio, save_audio, to_windows, from_windows, bytes_to_bits, bits_to_bytes, PAYLOAD_BITS
from .model import TraceMarkModel

app = typer.Typer(help="TraceMark neural audio watermarking research prototype")


def load_model(checkpoint: str, device: str) -> TraceMarkModel:
    path = Path(checkpoint)
    if not path.exists():
        raise typer.BadParameter(f"Checkpoint not found: {checkpoint}. Train the model first.")
    model = TraceMarkModel().to(device)
    state = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()
    return model


@app.command()
def embed(audio: str, output: str = "marked.wav", checkpoint: str = "checkpoints/tracemark.pt", payload_hex: str = "", device: str = "cpu"):
    """Embed a 128-bit hexadecimal payload into a WAV file."""
    model = load_model(checkpoint, device)
    payload_hex = payload_hex or secrets.token_hex(PAYLOAD_BITS // 8)
    try:
        payload = bytes.fromhex(payload_hex)
    except ValueError as exc:
        raise typer.BadParameter("payload-hex must be valid hexadecimal") from exc
    if len(payload) != PAYLOAD_BITS // 8:
        raise typer.BadParameter("payload-hex must encode exactly 16 bytes / 32 hex characters")
    x = load_audio(audio).to(device)
    windows, original_length = to_windows(x)
    message = bytes_to_bits(payload).to(device).unsqueeze(0).expand(windows.shape[0], -1)
    with torch.no_grad():
        marked = model.encoder(windows.to(device), message)
    result = from_windows(marked.cpu(), original_length)
    save_audio(output, result)
    Path(output + ".json").write_text(json.dumps({"payload_hex": payload_hex, "sample_rate": 16000}, indent=2))
    typer.echo(f"Wrote {output}; payload id: {payload_hex}")


@app.command()
def detect(audio: str, checkpoint: str = "checkpoints/tracemark.pt", device: str = "cpu"):
    """Attempt to recover a 128-bit watermark from a WAV file."""
    model = load_model(checkpoint, device)
    x = load_audio(audio).to(device)
    windows, _ = to_windows(x)
    with torch.no_grad():
        logits = model.decoder(windows.to(device))
        # Average logits across windows for a clip-level estimate.
        probs = torch.sigmoid(logits).mean(dim=0)
        bits = (probs >= 0.5).float()
        confidence = torch.maximum(probs, 1 - probs).mean().item()
    payload = bits_to_bytes(bits)
    typer.echo(json.dumps({
        "watermark_candidate_hex": payload.hex(),
        "mean_bit_confidence": round(confidence, 4),
        "windows_examined": int(windows.shape[0]),
        "warning": "Candidate only. A trained model, calibrated threshold and signed identity registry are required before claiming detection or authenticity."
    }, indent=2))

if __name__ == "__main__":
    app()
