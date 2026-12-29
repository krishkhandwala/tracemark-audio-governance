import io
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from tracemark.api import create_app
from tracemark.core.config import Settings


def _make_wav(duration_sec: float = 2.0, sr: int = 16000) -> bytes:
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    sig = 0.3 * np.sin(2 * np.pi * 440.0 * t)
    buf = io.BytesIO()
    sf.write(buf, sig, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_customer_api_keys_lifecycle(tmp_path):
    settings = Settings(
        watermark_engine="dsp",
        storage_root=str(tmp_path / "objects"),
        database_path=str(tmp_path / "tracemark.db"),
    )
    client = TestClient(create_app(settings))

    created = client.post("/v1/api-keys?name=Acme+Prod&plan=growth")
    assert created.status_code == 201
    key_data = created.json()
    assert key_data["token"].startswith("tm_live_")
    assert key_data["status"] == "active"

    listed = client.get("/v1/api-keys").json()
    assert len(listed) == 1
    assert "token" not in listed[0]  # Secret never re-exposed on list

    revoked = client.delete(f"/v1/api-keys/{key_data['key_id']}")
    assert revoked.status_code == 200
    assert revoked.json()["revoked"] is True

    listed_after = client.get("/v1/api-keys").json()
    assert listed_after[0]["status"] == "revoked"


def test_printable_provenance_certificate(tmp_path):
    settings = Settings(
        watermark_engine="dsp",
        storage_root=str(tmp_path / "objects"),
        database_path=str(tmp_path / "tracemark.db"),
    )
    client = TestClient(create_app(settings))

    issuer = client.post("/v1/issuers", json={"name": "Acme Voice", "organization": "Acme Corp"}).json()
    emb = client.post(
        "/v1/watermarks",
        data={"issuer_id": issuer["issuer_id"]},
        files={"audio": ("clip.wav", _make_wav(), "audio/wav")},
    ).json()

    cert = client.get(f"/v1/assets/{emb['asset_id']}/certificate")
    assert cert.status_code == 200
    assert "text/html" in cert.headers["content-type"]
    assert "TraceMark Provenance Certificate" in cert.text
    assert emb["asset_id"] in cert.text
    assert "Acme Voice" in cert.text
