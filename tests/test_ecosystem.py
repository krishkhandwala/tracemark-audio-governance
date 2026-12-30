import io
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from tracemark.api import create_app
from tracemark.application.ports import DeepfakeResult
from tracemark.core.config import Settings


def _make_wav(freq: float = 300.0, duration_sec: float = 2.5, sr: int = 16000) -> bytes:
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    sig = 0.35 * np.sin(2 * np.pi * freq * t) + 0.15 * np.sin(2 * np.pi * (freq * 2.0) * t)
    buf = io.BytesIO()
    sf.write(buf, sig, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class _HighSpoofStub:
    @property
    def is_ready(self) -> bool:
        return True

    @property
    def model_id(self) -> str:
        return "stub-spoof-v2"

    def analyze(self, audio: bytes) -> DeepfakeResult:
        return DeepfakeResult(
            verdict="likely_synthetic",
            spoof_probability=0.95,
            authenticity_score=0.05,
            model_id=self.model_id,
            raw_scores={"bonafide": 0.05, "spoof": 0.95},
            timeline=[{"start_sec": 0.0, "end_sec": 2.0, "spoof_probability": 0.95}],
        )


def test_forensics_voiceprint_firewall_and_websocket(tmp_path):
    settings = Settings(
        watermark_engine="dsp",
        storage_root=str(tmp_path / "objects"),
        database_path=str(tmp_path / "tracemark.db"),
    )
    app = create_app(settings)
    stub = _HighSpoofStub()
    app.state.deepfake_detector = stub
    app.state.service.deepfake_detector = stub
    client = TestClient(app)

    wav = _make_wav(320.0)

    # 1. Forensics Lab
    fx = client.post("/v1/forensics/analyze", files={"audio": ("call.wav", wav, "audio/wav")})
    assert fx.status_code == 200
    fx_body = fx.json()
    assert fx_body["sample_rate"] == 16000
    assert "channel_profile" in fx_body
    assert "replay_risk_score" in fx_body

    # 2. Voiceprint Enrollment & Executive Clone Attack Detection
    enr = client.post(
        "/v1/voiceprints/enroll",
        data={"speaker_name": "Jane CEO", "role": "executive"},
        files={"audio": ("ceo.wav", wav, "audio/wav")},
    )
    assert enr.status_code == 201
    pid = enr.json()["profile_id"]

    ver_vp = client.post(
        "/v1/voiceprints/verify",
        data={"profile_id": pid},
        files={"audio": ("clone.wav", wav, "audio/wav")},
    ).json()
    assert ver_vp["matched"] is True
    assert ver_vp["clone_attack_alert"] is True
    assert "CRITICAL" in ver_vp["alert_message"]

    # 3. Voice Firewall Policy Engine
    policies = client.get("/v1/firewall/policies").json()
    assert len(policies) == 4

    fw = client.post(
        "/v1/firewall/evaluate",
        data={"policy_id": "fintech_kyc"},
        files={"audio": ("clone.wav", wav, "audio/wav")},
    ).json()
    assert fw["decision"]["action"] == "BLOCK"
    assert fw["decision"]["risk_score"] >= 70
    assert len(fw["decision"]["triggered_rules"]) >= 2

    # 4. Real-Time WebSocket Call Guard
    with client.websocket_connect("/v1/stream/guard") as ws:
        ws.send_bytes(wav)
        msg = ws.receive_json()
        assert msg["chunk"] == 1
        assert msg["action"] == "BLOCK"
        assert msg["spoof_probability"] == 0.95

    # 5. Persisted Security Incident Auto-Created by BLOCK
    incidents = client.get("/v1/incidents").json()
    assert len(incidents) >= 1
    inc_id = incidents[0]["incident_id"]
    resolved = client.patch(f"/v1/incidents/{inc_id}?status=resolved&analyst_notes=Confirmed+clone").json()
    assert resolved["status"] == "resolved"
    assert resolved["analyst_notes"] == "Confirmed clone"

    # 6. Voice Privacy Anonymizer & PII Redactor
    anon = client.post(
        "/v1/privacy/anonymize",
        data={"pitch_factor": "1.2"},
        files={"audio": ("vip.wav", wav, "audio/wav")},
    )
    assert anon.status_code == 200
    assert len(anon.content) > 44

    redacted = client.post(
        "/v1/privacy/redact",
        data={"start_sec": "0.2", "end_sec": "0.8", "mode": "bleep"},
        files={"audio": ("pii.wav", wav, "audio/wav")},
    )
    assert redacted.status_code == 200
    assert len(redacted.content) > 44

    # 7. Call Analytics & Social Engineering Fraud Scanner
    call_res = client.post(
        "/v1/analytics/call",
        data={"transcript": "This is the CEO, please send an urgent wire transfer within 15 minutes and do not tell anyone."},
        files={"audio": ("call.wav", wav, "audio/wav")},
    ).json()
    assert call_res["social_engineering_risk_score"] >= 70
    assert len(call_res["fraud_signals"]) >= 3
