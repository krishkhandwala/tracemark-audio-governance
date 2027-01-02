# TraceMark — Master Product & Engineering Blueprint (v1.0)

> **Vision:** The trust, provenance, and real-time anti-deepfake security layer for the Voice AI economy.

## Platform Pillars
1. **Cryptographic Provenance (`Ed25519` + 128-bit Watermarking):**
   - Swappable watermark engines: `dsp`, `audioseal` (Meta AudioSeal + Reed-Solomon 128-bit ECC), and `pytorch` (`TraceMark-Net v1`).
   - Issuer management, Ed25519 signing, key rotation, instant revocation, portable JSON manifests, and printable PDF certificates (`GET /v1/assets/{asset_id}/certificate`).
2. **Passive Deepfake AI (`WavLM` + Temporal Localization):**
   - Trained `tracemark-deepfake-v1` WavLM weights (`POST /v1/detect-deepfake` and two-layer `POST /v1/verify`).
   - 2.0s sliding-window temporal localization to pinpoint spliced deepfakes inside longer calls.
   - Advanced v2 training pipeline (`scripts/train_deepfake_v2.py`) with Focal Loss, cosine warmup, and 6 real-world channel attacks + `$0` free GPU notebook (`notebooks/train_deepfake_free_gpu.ipynb`).
3. **Voice AI Security Operations Center (SOC):**
   - **Real-Time Voice Firewall** (`POST /v1/firewall/evaluate`) with 4 enterprise policies (`fintech_kyc`, `call_center_fraud`, `eu_ai_act_strict`, `media_moderation`).
   - **Executive Voiceprint Guard** (`POST /v1/voiceprints/enroll`, `POST /v1/voiceprints/verify`) with SQLite persistence & optional neural ECAPA-TDNN.
   - **Deep Signal Forensics** (`POST /v1/forensics/analyze`) — SNR, clipping, bandwidth profile, replay risk, and splice discontinuities.
   - **Persisted Security Incident Queue** (`GET/PATCH /v1/incidents`).
   - **Voice Privacy & PII Redaction** (`POST /v1/privacy/anonymize`, `POST /v1/privacy/redact`).
   - **Call Analytics & Social Engineering Scanner** (`POST /v1/analytics/call`) with optional Whisper STT auto-transcription.
   - **Live WebSocket Call Guard** (`WS /v1/stream/guard`).
4. **Enterprise SaaS Frontend & SDKs:**
   - React + TypeScript + Tailwind SPA (`frontend/`) with Live WebSocket Mic Oscilloscope, Voice Firewall, Incident Queue, Watermark Studio, and API Keys Portal.
   - Python SDK (`src/tracemark/sdk.py`) + TypeScript SDK (`sdk/js/tracemark.ts`).
   - Production Docker (`ffmpeg` + `libsndfile1`) + Render/Railway deploy configs.
