from fastapi.testclient import TestClient

from tracemark.api import create_app
from tracemark.core.config import Settings
from tracemark.eval import generate_synthetic_clip
from tracemark.sdk import TraceMarkClient


def test_asset_deletion_removes_audio_and_provenance(tmp_path):
    settings = Settings(
        watermark_engine="dsp",
        storage_root=str(tmp_path / "objects"),
        database_path=str(tmp_path / "tracemark.db"),
    )
    client = TestClient(create_app(settings))
    sdk = TraceMarkClient(client=client)

    issuer = sdk.create_issuer("Retention Co")
    wav = generate_synthetic_clip(seed=3, seconds=2.0)
    receipt = sdk.embed(wav, issuer_id=issuer["issuer_id"])
    asset_id = receipt["asset_id"]
    marked = sdk.download_audio(asset_id)

    del_res = client.delete(f"/v1/assets/{asset_id}")
    assert del_res.status_code == 200
    assert del_res.json() == {"deleted": True, "asset_id": asset_id}

    assert client.get(f"/v1/assets/{asset_id}").status_code == 404
    assert client.get(f"/v1/assets/{asset_id}/audio").status_code == 404
    # Audio still contains the opaque watermark bits, but registry record is gone
    assert sdk.verify(marked)["status"] == "unknown_issuer"

    stats = client.get("/v1/stats").json()
    assert stats["issuers_total"] == 1
    assert stats["assets_total"] == 0
    assert stats["verifications_total"] >= 1
