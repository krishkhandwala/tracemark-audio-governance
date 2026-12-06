import torch

from tracemark.channel import DifferentiableChannel
from tracemark.losses import TraceMarkLoss
from tracemark.model import TraceMarkModel


def test_tracemark_net_forward_and_backward():
    model = TraceMarkModel(payload_bits=128, channels=16)
    channel = DifferentiableChannel()
    criterion = TraceMarkLoss()

    audio = torch.randn(2, 1, 8000) * 0.2
    bits = torch.randint(0, 2, (2, 128), dtype=torch.float32)

    marked = model.encoder(audio, bits)
    assert marked.shape == audio.shape
    assert torch.all(marked >= -1.0) and torch.all(marked <= 1.0)

    distorted = channel(marked)
    msg_logits, det_logits = model.decoder.forward_localized(distorted)
    assert msg_logits.shape == (2, 128)
    assert det_logits.ndim == 2 and det_logits.shape[0] == 2

    loss, metrics = criterion(audio, marked, msg_logits, bits, det_logits, torch.ones_like(det_logits))
    assert torch.isfinite(loss)
    loss.backward()

    # Verify gradients flow all the way back to the message MLP in the encoder
    grad = model.encoder.msg_mlp[0].weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
