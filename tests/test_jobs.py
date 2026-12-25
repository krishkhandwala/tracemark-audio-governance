from fastapi.testclient import TestClient

from tracemark.api import create_app
from tracemark.core.config import Settings
from tracemark.eval import generate_synthetic_clip
from tracemark.sdk import TraceMarkClient


def test_async_verify_job_lifecycle(tmp_path):
    settings = Settings(
        watermark_engine="dsp",
        storage_root=str(tmp_path / "objects"),
        database_path=str(tmp_path / "tracemark.db"),
    )
    client = TestClient(create_app(settings))
    sdk = TraceMarkClient(client=client)

    issuer = sdk.create_issuer("Async Jobs Co")
    wav = generate_synthetic_clip(seed=11, seconds=2.0)
    receipt = sdk.embed(wav, issuer_id=issuer["issuer_id"])
    marked = sdk.download_audio(receipt["asset_id"])

    submit = client.post("/v1/jobs/verify", files={"audio": ("marked.wav", marked, "audio/wav")})
    assert submit.status_code == 202
    job_id = submit.json()["job_id"]

    poll = client.get(f"/v1/jobs/{job_id}")
    assert poll.status_code == 200
    body = poll.json()
    assert body["status"] == "completed"
    assert body["result"]["status"] == "verified"
    assert body["result"]["asset_id"] == receipt["asset_id"]
    assert body["result"]["policy"]["fingerprint_similarity"] == 1.0
