"""AudioSeal (Meta, MIT) backed engine, extended to carry TraceMark's 128-bit payload.

AudioSeal natively embeds only a 16-bit message. We spread the 128-bit asset locator
across time: audio is cut into 1 s segments; segment i carries a 4-bit sequence index
plus 12 coded bits. The 128-bit payload is wrapped in Reed-Solomon (16 data + 8 parity
bytes = 192 bits = 16 chunks) because AudioSeal's 16-bit decoder has systematic weak
bits. The chunk cycle repeats, so a clip needs >= 16 s; soft votes are averaged across
repeats and a successful RS decode doubles as an integrity check.
This is an engineering bridge; the planned TraceMark-Net replaces it with a native
128-bit model.
"""
from __future__ import annotations

import io
import os
from math import gcd

# AudioSeal lazily wraps layers in torch.compile, which needs a C++ toolchain
# (absent on many dev/Windows boxes). Eager mode is fast enough for inference here.
os.environ.setdefault("NO_TORCH_COMPILE", "1")

import numpy as np
import soundfile as sf
import torch
import torch._dynamo
from reedsolo import RSCodec, ReedSolomonError
from scipy.signal import resample_poly

# Import-order independent: force eager execution even if audioseal was imported earlier.
torch._dynamo.config.disable = True

from tracemark.application.ports import Detection

SR = 16_000
SEG = SR  # 1 s segments
IDX_BITS = 4
DATA_BITS = 12
N_CHUNKS = 16  # 16 * 12 = 192 bits = RS(24, 16)
PAYLOAD_BYTES = 16
PARITY_BYTES = 8  # corrects up to 4 wrong bytes
_RS = RSCodec(PARITY_BYTES)
N_ROT = 3  # per-cycle bit rotations; decorrelates AudioSeal's deterministic bit errors


def _rot(cycle: int) -> int:
    return (cycle % N_ROT) * 4


def _bits(value: int, n: int) -> list[int]:
    return [(value >> (n - 1 - i)) & 1 for i in range(n)]


def _val(bits) -> int:
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


class AudioSealWatermarkEngine:
    def __init__(self, device: str | None = None, detection_threshold: float = 0.9):
        from audioseal import AudioSeal

        self.device = torch.device(device or "cpu")
        self.generator = AudioSeal.load_generator("audioseal_wm_16bits").to(self.device).eval()
        self.detector = AudioSeal.load_detector("audioseal_detector_16bits").to(self.device).eval()
        self.threshold = detection_threshold

    @property
    def engine_name(self) -> str:
        return "audioseal-16bit-chunked"

    @property
    def model_version(self) -> str | None:
        return "audioseal-0.2.1+tm-chunk128"

    @property
    def is_ready(self) -> bool:
        return True

    @staticmethod
    def _load(audio: bytes) -> tuple[np.ndarray, int]:
        data, sr = sf.read(io.BytesIO(audio), dtype="float32", always_2d=True)
        return data.mean(axis=1), sr

    @staticmethod
    def _resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
        if src == dst:
            return x
        g = gcd(src, dst)
        return resample_poly(x, dst // g, src // g).astype(np.float32)

    def embed(self, audio: bytes, payload: bytes) -> bytes:
        if len(payload) != PAYLOAD_BYTES:
            raise ValueError("Payload must be exactly 16 bytes (128 bits)")
        mono, sr = self._load(audio)
        x16 = self._resample(mono, sr, SR)
        n = len(x16)
        coded = bytes(_RS.encode(payload))  # 24 bytes
        pbits = _bits(int.from_bytes(coded, "big"), N_CHUNKS * DATA_BITS)

        n_seg = (n + SEG - 1) // SEG
        padded = np.pad(x16, (0, n_seg * SEG - n))
        wav = torch.from_numpy(padded).view(n_seg, 1, SEG).to(self.device)
        msgs = []
        for i in range(n_seg):
            k = i % N_CHUNKS
            chunk = np.roll(pbits[k * DATA_BITS:(k + 1) * DATA_BITS], _rot(i // N_CHUNKS)).tolist()
            msgs.append(_bits(k, IDX_BITS) + chunk)
        msg = torch.tensor(msgs, dtype=torch.int32, device=self.device)
        with torch.no_grad():
            wm = self.generator.get_watermark(wav, sample_rate=SR, message=msg)
        marked16 = (wav + wm).clamp(-1, 1).reshape(-1).cpu().numpy()[:n]
        # Return at the original rate so downstream playback is unchanged.
        out_sig = self._resample(marked16, SR, sr)[: len(mono)]
        buf = io.BytesIO()
        sf.write(buf, out_sig, sr, format="WAV", subtype="PCM_16")
        return buf.getvalue()

    def detect(self, audio: bytes) -> Detection:
        mono, sr = self._load(audio)
        x16 = self._resample(mono, sr, SR)
        n_seg = len(x16) // SEG
        if n_seg == 0:
            return Detection(False, None, 0.0, self.model_version)
        wav = torch.from_numpy(x16[: n_seg * SEG]).view(n_seg, 1, SEG).to(self.device)
        with torch.no_grad():
            result, soft = self.detector(wav, sample_rate=SR)  # soft: per-bit P(bit=1)
        # Per-segment watermark probability = mean of the per-sample 'watermarked' class prob.
        prob = result[:, 1, :].mean(dim=-1).reshape(-1).cpu().numpy()
        soft = soft.reshape(n_seg, -1).cpu().numpy()
        msg = (soft > 0.5).astype(int)
        keep = prob >= self.threshold
        confidence = float(prob.mean())
        idx = np.array([_val(r[:IDX_BITS]) for r in msg])
        kept = np.where(keep)[0]
        if len(kept) == 0:
            return Detection(False, None, round(min(confidence, 0.25), 4), self.model_version)
        # Per-segment index bits are noisy; recover the cyclic phase that best agrees
        # with them, then derive each segment's chunk from its position instead.
        offset = max(range(N_CHUNKS), key=lambda o: int(((kept + o) % N_CHUNKS == idx[kept]).sum()))
        if len(set(((kept + offset) % N_CHUNKS).tolist())) < N_CHUNKS:
            return Detection(False, None, round(min(confidence, 0.25), 4), self.model_version)
        # Rotation phase (which of the 3 per-cycle bit rotations came first) is unknown after
        # cropping; the Reed-Solomon check tells us which phase is right.
        for phase in range(N_ROT):
            votes: dict[int, list[np.ndarray]] = {}
            for i in kept:
                cyc = (int(i) + offset) // N_CHUNKS + phase
                row = np.roll(soft[i][IDX_BITS:], -_rot(cyc))
                votes.setdefault(int((i + offset) % N_CHUNKS), []).append(row)
            bits: list[int] = []
            for k in range(N_CHUNKS):
                # Soft votes: average probabilities, threshold only at the end.
                bits.extend((np.mean(votes[k], axis=0) >= 0.5).astype(int).tolist())
            coded = _val(bits).to_bytes(N_CHUNKS * DATA_BITS // 8, "big")
            try:
                payload = bytes(_RS.decode(coded)[0])
            except ReedSolomonError:
                continue
            return Detection(True, payload, round(confidence, 4), self.model_version)
        return Detection(False, None, round(min(confidence, 0.25), 4), self.model_version)
