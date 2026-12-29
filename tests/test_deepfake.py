import io
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from tracemark.api import create_app
from tracemark.application.ports import DeepfakeResult
from tracemark.core.config import Settings


def _make_wav(duration_sec: float = 2.0, sr: int = 16000) -> bytes:
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    sig = 0.3 * np.sin(2 * np.pi * 440.0 * t)
    buf = io.BytesIO()
    sf.write(buf, sig, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class _StubDeepfakeDetector:
    @property
    def is_ready(self) -> bool:
        return True

    @property
    def model_id(self) -> str:
        return "stub-wavlm-deepfake-v1"

    def analyze(self, audio: bytes) -> DeepfakeResult:
        return DeepfakeResult(
            verdict="likely_synthetic",
            spoof_probability=0.92,
            authenticity_score=0.08,
            model_id=self.model_id,
            raw_scores={"bonafide": 0.08, "spoof": 0.92},
        )


def test_detect_deepfake_fails_closed_when_unconfigured(tmp_path):
    settings = Settings(
        watermark_engine="dsp",
        storage_root=str(tmp_path / "objects"),
        database_path=str(tmp_path / "tracemark.db"),
    )
    client = TestClient(create_app(settings))
    res = client.post("/v1/detect-deepfake", files={"audio": ("clip.wav", _make_wav(), "audio/wav")})
    assert res.status_code == 503


def test_detect_deepfake_and_two_layer_verify(tmp_path):
    settings = Settings(
        watermark_engine="dsp",
        storage_root=str(tmp_path / "objects"),
        database_path=str(tmp_path / "tracemark.db"),
    )
    app = create_app(settings)
    stub = _StubDeepfakeDetector()
    app.state.deepfake_detector = stub
    app.state.service.deepfake_detector = stub
    client = TestClient(app)

    wav = _make_wav()
    # Standalone passive deepfake detection
    res = client.post("/v1/detect-deepfake", files={"audio": ("clip.wav", wav, "audio/wav")})
    assert res.status_code == 200
    body = res.json()
    assert body["verdict"] == "likely_synthetic"
    assert body["spoof_probability"] == 0.92
    assert body["authenticity_score"] == 0.08

    # Two-layer /v1/verify on un-watermarked audio still returns passive deepfake verdict
    ver = client.post("/v1/verify", files={"audio": ("clip.wav", wav, "audio/wav")})
    assert ver.status_code == 200
    vbody = ver.json()
    assert vbody["status"] == "not_detected"
    assert vbody["deepfake"]["verdict"] == "likely_synthetic"
    assert vbody["deepfake"]["spoof_probability"] == 0.92
