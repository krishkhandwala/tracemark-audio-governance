from fastapi.testclient import TestClient

from tracemark.api import create_app
from tracemark.core.config import Settings
from tracemark.eval import generate_synthetic_clip
from tracemark.sdk import TraceMarkClient


def test_suspend_issuer_blocks_embedding_and_invalidates_verification(tmp_path):
    settings = Settings(
        watermark_engine="dsp",
        storage_root=str(tmp_path / "objects"),
        database_path=str(tmp_path / "tracemark.db"),
    )
    client = TestClient(create_app(settings))
    sdk = TraceMarkClient(client=client)

    issuer = sdk.create_issuer("Suspended Co")
    wav = generate_synthetic_clip(seed=5, seconds=2.0)
    receipt = sdk.embed(wav, issuer_id=issuer["issuer_id"])
    marked = sdk.download_audio(receipt["asset_id"])

    # Suspend issuer
    sus = client.post(f"/v1/issuers/{issuer['issuer_id']}/suspend")
    assert sus.status_code == 200
    assert sus.json()["status"] == "suspended"

    # New embeds are blocked with 403
    embed_again = client.post(
        "/v1/watermarks",
        data={"issuer_id": issuer["issuer_id"]},
        files={"audio": ("a.wav", wav, "audio/wav")},
    )
    assert embed_again.status_code == 403

    # Existing watermarked clip now verifies as invalid_proof
    verdict = sdk.verify(marked)
    assert verdict["status"] == "invalid_proof"

    # Reactivating issuer restores verification to verified
    react = client.post(f"/v1/issuers/{issuer['issuer_id']}/reactivate")
    assert react.status_code == 200
    assert react.json()["status"] == "active"
    assert sdk.verify(marked)["status"] == "verified"
