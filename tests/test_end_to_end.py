import io
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from tracemark.api import create_app
from tracemark.core.config import Settings


def _make_wav_bytes(duration_s: float = 2.0, sr: int = 16000) -> bytes:
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    wave = 0.25 * np.sin(2 * np.pi * 220 * t) + 0.1 * np.sin(2 * np.pi * 440 * t)
    buf = io.BytesIO()
    sf.write(buf, wave, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_full_provenance_lifecycle(tmp_path):
    settings = Settings(
        watermark_engine="dsp",
        storage_root=str(tmp_path / "objects"),
        database_path=str(tmp_path / "tracemark.db"),
    )
    client = TestClient(create_app(settings))

    # 1. Model status reports active DSP engine
    model = client.get("/v1/model").json()
    assert model["loaded"] is True
    assert model["engine"] == "dsp-spread-spectrum"

    # 2. Clean audio returns NOT_DETECTED
    clean_wav = _make_wav_bytes()
    res_clean = client.post("/v1/verify", files={"audio": ("clean.wav", clean_wav, "audio/wav")})
    assert res_clean.status_code == 200
    assert res_clean.json()["status"] == "not_detected"
    assert res_clean.json()["watermark_detected"] is False

    # 3. Create issuer (auto-mints active Ed25519 key)
    issuer_res = client.post("/v1/issuers", json={"name": "Acme Audio", "organization": "Acme Inc"})
    assert issuer_res.status_code == 201
    issuer = issuer_res.json()
    issuer_id = issuer["issuer_id"]
    key_id = issuer["active_key_id"]
    assert key_id is not None

    # 4. Embed watermark & sign provenance record
    embed_res = client.post(
        "/v1/watermarks",
        data={"issuer_id": issuer_id},
        files={"audio": ("speech.wav", clean_wav, "audio/wav")},
    )
    assert embed_res.status_code == 201
    embedded = embed_res.json()
    asset_id = embedded["asset_id"]

    # 5. Download watermarked audio & verify -> VERIFIED
    audio_resp = client.get(embedded["audio_download_url"])
    assert audio_resp.status_code == 200
    marked_wav = audio_resp.content

    verify_res = client.post("/v1/verify", files={"audio": ("marked.wav", marked_wav, "audio/wav")})
    assert verify_res.status_code == 200
    verdict = verify_res.json()
    assert verdict["status"] == "verified"
    assert verdict["watermark_detected"] is True
    assert verdict["signature_valid"] is True
    assert verdict["issuer_id"] == issuer_id
    assert verdict["asset_id"] == asset_id

    # 6. Revoke the signing key -> re-verification immediately fails with REVOKED_KEY
    rev_res = client.post(
        f"/v1/issuers/{issuer_id}/keys/{key_id}/revoke",
        json={"reason": "key_compromise_test"},
    )
    assert rev_res.status_code == 200
    assert rev_res.json()["status"] == "revoked"

    verify_after_revoke = client.post("/v1/verify", files={"audio": ("marked.wav", marked_wav, "audio/wav")})
    assert verify_after_revoke.status_code == 200
    assert verify_after_revoke.json()["status"] == "revoked_key"
    assert verify_after_revoke.json()["signature_valid"] is False

    # 7. Audit trail recorded all operations
    audit = client.get("/v1/audit").json()
    event_types = {e["event_type"] for e in audit}
    assert {"issuer.created", "watermark.embedded", "verification.checked", "key.revoked"} <= event_types
