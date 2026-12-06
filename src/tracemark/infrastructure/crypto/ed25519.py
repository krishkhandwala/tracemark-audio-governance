"""Ed25519 signing helpers for provenance records (not watermark payloads)."""
from __future__ import annotations

import json
from typing import Any
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey


def canonicalize_record(record: dict[str, Any]) -> bytes:
    """Produce deterministic UTF-8 JSON bytes for cryptographic signing."""
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


class Ed25519RecordSigner:
    def __init__(self, private_key: Ed25519PrivateKey):
        self._private_key = private_key

    @classmethod
    def generate(cls) -> "Ed25519RecordSigner":
        return cls(Ed25519PrivateKey.generate())

    @classmethod
    def from_private_bytes(cls, private_bytes: bytes) -> "Ed25519RecordSigner":
        return cls(Ed25519PrivateKey.from_private_bytes(private_bytes))

    def sign(self, canonical_record: bytes) -> bytes:
        return self._private_key.sign(canonical_record)

    def private_key_bytes(self) -> bytes:
        return self._private_key.private_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PrivateFormat.Raw,
            encryption_algorithm=serialization.NoEncryption(),
        )

    def public_key_bytes(self) -> bytes:
        return self._private_key.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )

    @staticmethod
    def verify(canonical_record: bytes, signature: bytes, public_key: bytes) -> bool:
        try:
            Ed25519PublicKey.from_public_bytes(public_key).verify(signature, canonical_record)
            return True
        except (InvalidSignature, ValueError):
            return False
