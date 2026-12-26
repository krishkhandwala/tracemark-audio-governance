from fastapi.testclient import TestClient

from tracemark.api import create_app
from tracemark.core.config import Settings
from tracemark.eval import generate_synthetic_clip
from tracemark.sdk import TraceMarkClient


def test_batch_verify_mixed_clips(tmp_path):
    settings = Settings(
        watermark_engine="dsp",
        storage_root=str(tmp_path / "objects"),
        database_path=str(tmp_path / "tracemark.db"),
    )
    client = TestClient(create_app(settings))
    sdk = TraceMarkClient(client=client)

    issuer = sdk.create_issuer("Batch Studio")
    clean = generate_synthetic_clip(seed=4, seconds=2.0)
    receipt = sdk.embed(clean, issuer_id=issuer["issuer_id"])
    marked = sdk.download_audio(receipt["asset_id"])

    res = client.post(
        "/v1/verify/batch",
        files=[
            ("files", ("marked.wav", marked, "audio/wav")),
            ("files", ("clean.wav", clean, "audio/wav")),
        ],
    )
    assert res.status_code == 200
    body = res.json()
    assert body["total"] == 2
    assert body["verified"] == 1
    assert body["not_detected"] == 1
    assert body["failed"] == 0
