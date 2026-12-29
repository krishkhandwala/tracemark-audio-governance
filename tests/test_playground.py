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


def test_playground_attack_endpoint(tmp_path):
    settings = Settings(
        watermark_engine="dsp",
        storage_root=str(tmp_path / "objects"),
        database_path=str(tmp_path / "tracemark.db"),
    )
    client = TestClient(create_app(settings))
    wav = _make_wav()

    for attack in ("noise", "gain", "lowpass", "resample", "crop"):
        res = client.post(
            "/v1/playground/attack",
            data={"attack": attack},
            files={"audio": ("sample.wav", wav, "audio/wav")},
        )
        assert res.status_code == 200, f"Attack {attack} failed: {res.text}"
        assert res.headers["content-type"] == "audio/wav"
        assert len(res.content) > 44

    bad = client.post(
        "/v1/playground/attack",
        data={"attack": "invalid_attack"},
        files={"audio": ("sample.wav", wav, "audio/wav")},
    )
    assert bad.status_code == 400
