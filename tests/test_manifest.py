from fastapi.testclient import TestClient

from tracemark.api import create_app
from tracemark.core.config import Settings
from tracemark.eval import generate_synthetic_clip
from tracemark.manifest import verify_manifest_offline
from tracemark.sdk import TraceMarkClient


def test_offline_manifest_verification_and_tamper_detection(tmp_path):
    settings = Settings(
        watermark_engine="dsp",
        storage_root=str(tmp_path / "objects"),
        database_path=str(tmp_path / "tracemark.db"),
    )
    client = TestClient(create_app(settings))
    sdk = TraceMarkClient(client=client)

    issuer = sdk.create_issuer("Offline Verifier Co")
    receipt = sdk.embed(generate_synthetic_clip(seed=9, seconds=2.0), issuer_id=issuer["issuer_id"])
    manifest = client.get(f"/v1/assets/{receipt['asset_id']}/manifest").json()

    valid, reason = verify_manifest_offline(manifest)
    assert valid is True and reason == "ok"

    # Tampering with any claim field must invalidate the Ed25519 proof
    tampered = {**manifest, "claim": {**manifest["claim"], "issuer_id": "iss_forged"}}
    valid_t, reason_t = verify_manifest_offline(tampered)
    assert valid_t is False
    assert "failed" in reason_t.lower()
