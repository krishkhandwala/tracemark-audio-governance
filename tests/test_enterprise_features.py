import io
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from tracemark.api import create_app
from tracemark.application.ports import DeepfakeResult
from tracemark.core.config import Settings


def _make_wav(duration_sec: float = 3.0, sr: int = 16000) -> bytes:
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    sig = 0.3 * np.sin(2 * np.pi * 440.0 * t)
    buf = io.BytesIO()
    sf.write(buf, sig, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class _TimelineDeepfakeStub:
    @property
    def is_ready(self) -> bool:
        return True

    @property
    def model_id(self) -> str:
        return "tracemark-deepfake-v2-stub"

    def analyze(self, audio: bytes) -> DeepfakeResult:
        return DeepfakeResult(
            verdict="likely_synthetic",
            spoof_probability=0.94,
            authenticity_score=0.06,
            model_id=self.model_id,
            raw_scores={"bonafide": 0.06, "spoof": 0.94},
            timeline=[
                {"start_sec": 0.0, "end_sec": 2.0, "spoof_probability": 0.12},
                {"start_sec": 1.5, "end_sec": 3.5, "spoof_probability": 0.96},
            ],
        )


def test_customer_api_key_auth_and_usage_metering(tmp_path):
    settings = Settings(
        watermark_engine="dsp",
        storage_root=str(tmp_path / "objects"),
        database_path=str(tmp_path / "tracemark.db"),
        api_key="tm_master_admin",
    )
    client = TestClient(create_app(settings))

    # Mint a customer key using master admin key
    minted = client.post(
        "/v1/api-keys?name=CustomerA&plan=scale",
        headers={"Authorization": "Bearer tm_master_admin"},
    ).json()
    customer_token = minted["token"]

    # Customer key can authenticate protected endpoints and increments metered requests
    res = client.get("/v1/issuers", headers={"Authorization": f"Bearer {customer_token}"})
    assert res.status_code == 200

    usage = client.get("/v1/usage", headers={"Authorization": f"Bearer {customer_token}"}).json()
    assert usage["active_api_keys"] == 1
    assert usage["metered_api_requests"] >= 2


def test_eu_ai_act_compliance_and_temporal_timeline(tmp_path):
    settings = Settings(
        watermark_engine="dsp",
        storage_root=str(tmp_path / "objects"),
        database_path=str(tmp_path / "tracemark.db"),
    )
    app = create_app(settings)
    stub = _TimelineDeepfakeStub()
    app.state.deepfake_detector = stub
    app.state.service.deepfake_detector = stub
    client = TestClient(app)

    comp = client.get("/v1/compliance/eu-ai-act")
    assert comp.status_code == 200
    body = comp.json()
    assert "Article 50" in body["regulation"]
    assert body["controls"]["cryptographic_provenance"]["algorithm"] == "Ed25519"
    assert body["controls"]["passive_deepfake_detection"]["temporal_localization"] is True

    df = client.post("/v1/detect-deepfake", files={"audio": ("clip.wav", _make_wav(), "audio/wav")}).json()
    assert len(df["timeline"]) == 2
    assert df["timeline"][1]["spoof_probability"] == 0.96
