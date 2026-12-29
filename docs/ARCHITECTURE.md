# TraceMark architecture decision record (v0.2)

## Product boundary
TraceMark is an audio provenance platform. Its first technical capability is neural audio watermark embedding and detection. A watermark is a locator, not identity proof. Provenance is established separately by verifying a signed issuer/asset record and the issuer key's status.

## Deployment shape
Start as a modular monolith with independently testable modules and explicit ports. Do not introduce microservices, Kubernetes, Kafka, or a distributed service mesh before measured scale requires them. GPU inference can later become a separately deployed worker without changing domain contracts.

## Modules
- `domain`: stable concepts and API-independent result contracts.
- `application`: use-case interfaces and orchestration contracts.
- `infrastructure/ml`: replaceable PyTorch model adapter.
- `infrastructure/crypto`: signed provenance record implementation.
- `infrastructure/storage`: local development adapter; production object storage adapter later.
- `http_api/v1`: versioned HTTP interface and request validation.
- `core`: configuration and composition root.

## Key decisions
1. **Opaque watermark payload:** embed a random 128-bit asset reference, not names, email addresses, timestamps, or other metadata. Resolve the reference server-side.
2. **Cryptographic provenance:** sign a canonical provenance record with Ed25519. The signature is not embedded in the 128-bit payload. The record includes issuer, asset reference, issue time, model/version metadata and policy fields. Verification must check signature, issuer status and key revocation.
3. **Fail closed:** if no validated model or provenance resolver is available, API must return an explicit unavailable/not-implemented response. It must never return `verified` merely because a payload was decoded.
4. **Versioned API:** all customer-facing endpoints live under `/v1`.
5. **Storage separation:** store audio as objects; store metadata and audit events in a relational database. Never make a public bucket the source of truth.
6. **Privacy by design:** establish retention, deletion, encryption-at-rest, tenant isolation and access audit policies before accepting customer recordings.
7. **Model registry:** every model artifact needs immutable version, training-data provenance, evaluation report, threshold configuration and checksum.

## Initial stack
- Python 3.11+, FastAPI, Pydantic Settings
- PyTorch for model research/inference
- PostgreSQL for tenants, issuers, assets, keys, jobs and audit events
- S3-compatible private object storage for audio
- Redis + Celery only when asynchronous workloads are introduced
- Next.js + TypeScript for the dashboard, added after API contracts stabilize
- Docker Compose for local development

## Initial API contract
- `GET /v1/health`: liveness
- `GET /v1/model`: model readiness/configuration status
- `POST /v1/verify`: upload audio and request verification; currently intentionally unavailable until a validated detector and provenance resolver are wired in
- Later: `POST /v1/watermarks` for embedding; `GET /v1/assets/{asset_id}` for provenance; `GET /v1/jobs/{job_id}` for async jobs

## Non-goals for v0.2
No production claims, no speaker recognition, no claim that missing watermark means human-created audio, no customer billing, no multi-region infrastructure, and no blockchain. A conventional signed database record is simpler and more controllable than a blockchain for this use case.

## Quality gates before pilot
- Speaker-disjoint and content-disjoint evaluation
- Robustness matrix for codecs, resampling, noise, cropping, gain, filtering and re-recording
- Bit error rate, detection ROC/DET, false-positive rate and confidence calibration
- Perceptual quality and intelligibility measurements plus listening tests
- Replay, copy/transplant, payload forgery and adversarial testing
- Independent security review before using the system for high-impact decisions

