"""HMAC-SHA256 signed webhook dispatcher for real-time provenance and security alerts."""
from __future__ import annotations

import hashlib
import hmac
import json
from typing import Any
import httpx


def sign_webhook_payload(payload_bytes: bytes, secret: str) -> str:
    digest = hmac.new(secret.encode("utf-8"), payload_bytes, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def verify_webhook_signature(payload_bytes: bytes, secret: str, signature_header: str) -> bool:
    expected = sign_webhook_payload(payload_bytes, secret)
    return hmac.compare_digest(expected, signature_header)


class WebhookDispatcher:
    def __init__(self, url: str, secret: str, timeout: float = 5.0, client: httpx.Client | None = None):
        self.url = url
        self.secret = secret
        self._client = client or httpx.Client(timeout=timeout)

    def send(self, event_type: str, data: dict[str, Any]) -> int:
        body = json.dumps({"event_type": event_type, "data": data}, sort_keys=True, separators=(",", ":")).encode("utf-8")
        sig = sign_webhook_payload(body, self.secret)
        resp = self._client.post(
            self.url,
            content=body,
            headers={
                "Content-Type": "application/json",
                "X-TraceMark-Event": event_type,
                "X-TraceMark-Signature": sig,
            },
        )
        return resp.status_code
