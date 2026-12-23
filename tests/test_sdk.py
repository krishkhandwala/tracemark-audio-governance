from fastapi.testclient import TestClient

from tracemark.api import create_app
from tracemark.core.config import Settings
from tracemark.eval import generate_synthetic_clip
from tracemark.sdk import TraceMarkClient


def test_sdk_embed_and_verify_roundtrip(tmp_path):
    settings = Settings(
        watermark_engine="dsp",
        storage_root=str(tmp_path / "objects"),
        database_path=str(tmp_path / "tracemark.db"),
    )
    test_client = TestClient(create_app(settings))
    sdk = TraceMarkClient(client=test_client)

    assert sdk.health() == {"status": "ok"}
    issuer = sdk.create_issuer("SDK Voice Co", "SDK Inc")
    wav = generate_synthetic_clip(seed=7, seconds=2.5)

    receipt = sdk.embed(wav, issuer_id=issuer["issuer_id"])
    marked_wav = sdk.download_audio(receipt["asset_id"])
    verdict = sdk.verify(marked_wav)

    assert verdict["status"] == "verified"
    assert verdict["asset_id"] == receipt["asset_id"]
    assert verdict["signature_valid"] is True

    manifest = test_client.get(f"/v1/assets/{receipt['asset_id']}/manifest").json()
    assert manifest["schema"] == "tracemark.manifest.v1"
    assert manifest["signature"]["algorithm"] == "Ed25519"
    assert manifest["claim"]["asset_id"] == receipt["asset_id"]
