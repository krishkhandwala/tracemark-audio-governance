"""Offline verifier for portable TraceMark provenance manifests (tracemark.manifest.v1)."""
from __future__ import annotations

from typing import Any
from tracemark.infrastructure.crypto.ed25519 import Ed25519RecordSigner, canonicalize_record


def verify_manifest_offline(manifest: dict[str, Any]) -> tuple[bool, str]:
    """Verify a self-contained tracemark.manifest.v1 bundle without network access.

    Returns (is_valid, reason).
    """
    if manifest.get("schema") != "tracemark.manifest.v1":
        return False, "Unsupported or missing manifest schema"

    claim = manifest.get("claim")
    sig_block = manifest.get("signature") or {}
    issuer_block = manifest.get("issuer") or {}

    if not isinstance(claim, dict):
        return False, "Missing claim object"
    if sig_block.get("algorithm") != "Ed25519":
        return False, f"Unsupported signature algorithm: {sig_block.get('algorithm')}"
    if sig_block.get("key_status") == "revoked":
        return False, "Signing key is marked revoked"
    if issuer_block.get("status") not in (None, "active"):
        return False, f"Issuer status is not active: {issuer_block.get('status')}"

    pub_hex = sig_block.get("public_key_hex")
    sig_hex = sig_block.get("signature_hex")
    if not pub_hex or not sig_hex:
        return False, "Missing public_key_hex or signature_hex"

    try:
        canonical = canonicalize_record(claim)
        ok = Ed25519RecordSigner.verify(canonical, bytes.fromhex(sig_hex), bytes.fromhex(pub_hex))
    except ValueError:
        return False, "Malformed hex encoding in signature or public key"

    return (True, "ok") if ok else (False, "Ed25519 signature verification failed")
