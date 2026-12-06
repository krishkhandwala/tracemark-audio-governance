import torch
from tracemark.audio import bytes_to_bits, bits_to_bytes


def test_payload_roundtrip():
    payload = bytes(range(16))
    bits = bytes_to_bits(payload)
    assert bits.shape == (128,)
    assert bits_to_bytes(bits) == payload
