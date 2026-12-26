"""Lightweight Python SDK for integrating TraceMark into Voice AI and media pipelines."""
from __future__ import annotations

import json
from typing import Any
import httpx


class TraceMarkClient:
    """Synchronous HTTP client for the TraceMark v1 API."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8001",
        api_key: str | None = None,
        timeout: float = 30.0,
        client: httpx.Client | None = None,
    ):
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client or httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout)

    def health(self) -> dict[str, Any]:
        r = self._client.get("/v1/health")
        r.raise_for_status()
        return r.json()

    def model_status(self) -> dict[str, Any]:
        r = self._client.get("/v1/model")
        r.raise_for_status()
        return r.json()

    def create_issuer(self, name: str, organization: str | None = None) -> dict[str, Any]:
        r = self._client.post("/v1/issuers", json={"name": name, "organization": organization})
        r.raise_for_status()
        return r.json()

    def rotate_key(self, issuer_id: str) -> dict[str, Any]:
        r = self._client.post(f"/v1/issuers/{issuer_id}/keys/rotate")
        r.raise_for_status()
        return r.json()

    def revoke_key(self, issuer_id: str, key_id: str, reason: str = "manual_revocation") -> dict[str, Any]:
        r = self._client.post(f"/v1/issuers/{issuer_id}/keys/{key_id}/revoke", json={"reason": reason})
        r.raise_for_status()
        return r.json()

    def embed(
        self,
        wav_bytes: bytes,
        issuer_id: str,
        filename: str = "audio.wav",
        policy: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        data: dict[str, Any] = {"issuer_id": issuer_id}
        if policy is not None:
            data["policy_json"] = json.dumps(policy)
        r = self._client.post(
            "/v1/watermarks",
            data=data,
            files={"audio": (filename, wav_bytes, "audio/wav")},
        )
        r.raise_for_status()
        return r.json()

    def download_audio(self, asset_id: str) -> bytes:
        r = self._client.get(f"/v1/assets/{asset_id}/audio")
        r.raise_for_status()
        return r.content

    def verify(self, wav_bytes: bytes, filename: str = "audio.wav") -> dict[str, Any]:
        r = self._client.post(
            "/v1/verify",
            files={"audio": (filename, wav_bytes, "audio/wav")},
        )
        r.raise_for_status()
        return r.json()

    def suspend_issuer(self, issuer_id: str) -> dict[str, Any]:
        r = self._client.post(f"/v1/issuers/{issuer_id}/suspend")
        r.raise_for_status()
        return r.json()

    def reactivate_issuer(self, issuer_id: str) -> dict[str, Any]:
        r = self._client.post(f"/v1/issuers/{issuer_id}/reactivate")
        r.raise_for_status()
        return r.json()

    def get_manifest(self, asset_id: str) -> dict[str, Any]:
        r = self._client.get(f"/v1/assets/{asset_id}/manifest")
        r.raise_for_status()
        return r.json()

    def delete_asset(self, asset_id: str) -> dict[str, Any]:
        r = self._client.delete(f"/v1/assets/{asset_id}")
        r.raise_for_status()
        return r.json()

    def get_stats(self) -> dict[str, Any]:
        r = self._client.get("/v1/stats")
        r.raise_for_status()
        return r.json()

    def close(self) -> None:
        self._client.close()
