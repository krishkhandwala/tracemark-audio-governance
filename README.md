# TraceMark v0.1 — Neural Audio Watermarking Research Prototype

TraceMark is an experimental, message-conditioned neural audio watermarking project. It is designed to learn an encoder that adds a 128-bit payload to fixed-length mono speech windows and a decoder that attempts to recover it after simulated channel distortions.

**Important:** This is a research baseline, not a production security product. An untrained model cannot embed or detect meaningful watermarks. A decoded payload is not proof of speaker identity, caller identity, authorization, or content provenance. Do not use it for banking, safety-critical, or customer-facing authentication.

## Current implementation

- 1-D CNN encoder and decoder in PyTorch.
- 16 kHz mono, 3-second windows, 128-bit payload.
- Training-time additive noise, gain variation and short dropout simulation.
- WAV loading/resampling and CLI embed/detect commands.
- Minimal FastAPI health endpoint.

## Setup

Python 3.10+ is recommended. Install a PyTorch/torchaudio pair compatible with your OS and CPU/CUDA environment first; see https://pytorch.org/get-started/locally/ . Then:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -e .
```

If PyTorch installation fails, install the matching `torch` and `torchaudio` wheels from the official PyTorch selector before running `pip install -e .`.

## Prepare data

Put licensed, mono or stereo WAV speech files under `data/raw/train/`. The loader converts to mono and resamples to 16 kHz. Start with a small subset to validate the pipeline. Keep speaker-disjoint `train`, `validation` and `test` sets for real evaluation; this initial training script currently uses only the train directory, so build a separate evaluation script before reporting results.

Suggested sources (check the exact release licence and terms):

- LibriSpeech: https://www.openslr.org/12/
- VCTK: https://datashare.ed.ac.uk/handle/10283/3443
- Mozilla Common Voice: https://commonvoice.mozilla.org/
- DNS Challenge resources for noise testing: https://github.com/microsoft/DNS-Challenge

## Train

```bash
python -m tracemark.train --data data/raw/train --epochs 10 --batch-size 4 --steps-per-epoch 50
```

Or after installation:

```bash
python -c "from tracemark.train import main; main()"
```

The model saves to `checkpoints/tracemark.pt`. Training is compute intensive; start with a small dataset and batch size. CPU is supported but will be slow. CUDA is optional.

## Embed and attempt detection

After training:

```bash
tracemark embed sample.wav --output marked.wav --checkpoint checkpoints/tracemark.pt
tracemark detect marked.wav --checkpoint checkpoints/tracemark.pt
```

You can supply a fixed 128-bit payload (32 hex characters):

```bash
tracemark embed sample.wav --output marked.wav --payload-hex 00112233445566778899aabbccddeeff
```

The embed command writes a `.json` sidecar for local development. Do not treat the sidecar as evidence of watermark authenticity; the detector does not consult it.

## API

```bash
uvicorn tracemark.api:app --reload
```

Open http://127.0.0.1:8000/docs . The current API is only a health-check shell; audio endpoints, authentication, tenant isolation, rate limits and job management are not implemented yet.

## Model design

The encoder receives audio `x` and message bits `m`, fuses an MLP projection of `m` into convolutional audio features, and predicts a bounded residual `delta`. It outputs `clip(x + delta, -1, 1)`. The decoder uses a convolutional stack, global temporal pooling and a 128-logit output head.

Training objective:

`L = BCEWithLogits(D(channel(E(x,m))), m) + 8 * MSE(E(x,m), x)`

This is an initial baseline. The weight, residual limit and augmentations require empirical tuning. MSE is not a perceptual quality metric.

## Roadmap to a credible product

1. **Reproducible baseline:** deterministic seeds, manifests, speaker-disjoint splits, experiment tracking and model cards.
2. **Robustness:** differentiable resampling, filtering, codec simulation (MP3/AAC/Opus), room impulse responses, reverberation, noise, cropping and time-scale changes.
3. **Quality:** measure PESQ/STOI where licensing permits, SI-SDR, loudness, listening tests and speech intelligibility. Track false positives on clean non-watermarked audio.
4. **Detection calibration:** threshold selection on held-out clean and attacked audio; report ROC/DET curves, bit error rate and confidence calibration. Never equate a bit match with authenticity.
5. **Identity infrastructure:** signed certificates, key rotation, revocation, nonce-bound session authorization and secure audit logs. Keep identity claims separate from watermark detection.
6. **Streaming:** causal/low-latency model, frame buffering, packet-loss handling and WebRTC/VoIP tests.
7. **Security testing:** replay, copy/transplant, collusion, adversarial perturbation, model extraction and payload forgery tests.
8. **Commercial readiness:** SDK stability, API auth, tenant isolation, privacy policy, retention controls, SLAs, monitoring and independent security review.

## Known limitations

- The current detector pools predictions from fixed windows; it has no calibrated detection threshold.
- Training augmentations are intentionally basic and do not represent real telephone codecs.
- The model may learn speaker/content shortcuts; speaker-disjoint and content-disjoint evaluation is essential.
- It is not yet streaming, multi-channel, multilingual or production-grade.
- A 128-bit random payload is an identifier, not a cryptographic signature. Signatures and authorization must be validated separately.

## Architecture foundation (v0.2)

The project now uses a modular-monolith structure with domain contracts, application ports, infrastructure adapters, and versioned API routes. See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the architecture decisions and product boundaries.

New foundation:
- `GET /v1/health` — liveness check.
- `GET /v1/model` — reports whether a model checkpoint is configured.
- `POST /v1/verify` — upload contract with size/type validation. It deliberately returns `503` until a model is configured and `501` until a validated detector/provenance resolver is integrated. It never fabricates a successful verification.
- Ed25519 signer for provenance records, separate from the watermark payload.
- Local object-storage adapter for development, including path traversal protection.

Install the new API dependencies with `pip install -e '.[dev]'`. Copy `.env.example` to `.env` if you want to configure local settings. Run the API using `uvicorn tracemark.api:app --reload`.

## Platform v0.3 Highlights
- **Swappable Watermark Engines (`TRACEMARK_WATERMARK_ENGINE`)**:
  - `dsp`: Spread-spectrum engine with 16-bit sync + 128-bit payload + CRC-16 for instant local dev.
  - `audioseal`: Meta AudioSeal (MIT) extended to 128-bit payloads via Reed-Solomon ECC + bit rotation.
  - `pytorch`: **TraceMark-Net v1** — Causal dilated FiLM encoder, Dual-Head Localized Detector, Multi-Resolution STFT perceptual loss, and curriculum-scheduled `DifferentiableChannel`.
- **Cryptographic Provenance**: Ed25519 issuer keypairs, key rotation & instant revocation, append-only audit log, and portable manifest export (`GET /v1/assets/{asset_id}/manifest`).
- **Interactive Web Console**: `http://127.0.0.1:8001/dashboard`
- **Python SDK**: `from tracemark.sdk import TraceMarkClient`
- **Evaluation Harness**: `python -m tracemark.eval --engine dsp --clips 5` (see `docs/RESEARCH.md` for measured baselines).
- **Cloud GPU Training**: `bash scripts/train_cloud.sh` (downloads speaker-disjoint LibriSpeech, trains TraceMark-Net v1, and benchmarks on held-out test speakers).

## Platform v0.4 Highlights (Two-Layer Audio Verification & SaaS Console)
- **Layer 2 Passive AI Voice / Deepfake Detector (`TRACEMARK_DEEPFAKE_DETECTOR=hf`)**:
  - Runs a trained WavLM / Wav2Vec2-XLS-R classifier (`POST /v1/detect-deepfake` and automatically enriched into `POST /v1/verify`) to detect synthetic/cloned voices even without a watermark.
  - Free GPU training notebook: `notebooks/train_deepfake_free_gpu.ipynb` + CLI trainer `scripts/train_deepfake_detector.py`.
- **Interactive Attack & Verify Playground (`/`)**: 3-click Embed → Channel Attack (`noise`, `gain`, `lowpass`, `resample`, `crop`) → Verify workflow.
- **Customer Product Console (`/dashboard`)**:
  - **Live Browser Mic Recorder** for real-time AI voice forensics.
  - **Printable Cryptographic Provenance Certificates** (`GET /v1/assets/{asset_id}/certificate`).
  - **Customer API Key Portal** (`POST/GET/DELETE /v1/api-keys`).
