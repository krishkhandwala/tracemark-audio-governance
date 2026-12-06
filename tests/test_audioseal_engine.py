import os
import numpy as np
import pytest

pytest.importorskip("audioseal")
if os.environ.get("TRACEMARK_RUN_AUDIOSEAL") != "1":
    pytest.skip("set TRACEMARK_RUN_AUDIOSEAL=1 (downloads model weights)", allow_module_level=True)

import io
import soundfile as sf
from tracemark.infrastructure.ml.audioseal_engine import AudioSealWatermarkEngine


def _speechlike(seconds=14, sr=16000):
    rng = np.random.default_rng(0)
    t = np.arange(int(seconds * sr)) / sr
    x = sum(np.sin(2 * np.pi * f * t) * (0.5 + 0.5 * np.sin(2 * np.pi * r * t))
            for f, r in [(150, 3), (310, 4), (620, 2), (1250, 5)]) * 0.08
    x += rng.normal(0, 0.003, len(t))
    buf = io.BytesIO()
    sf.write(buf, x.astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_roundtrip_and_negative():
    eng = AudioSealWatermarkEngine()
    wav = _speechlike(seconds=48)  # 3 full cycles of 16 chunks
    payload = bytes(range(16))
    marked = eng.embed(wav, payload)
    d = eng.detect(marked)
    print("detect:", d)
    assert d.detected and d.payload == payload
    assert not eng.detect(wav).detected
