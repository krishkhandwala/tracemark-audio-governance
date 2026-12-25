# TraceMark v1 API & SDK Quickstart

## 1. Run Locally
```bash
TRACEMARK_WATERMARK_ENGINE=dsp uvicorn tracemark.api:app --host 127.0.0.1 --port 8001
```
- Web Console: `http://127.0.0.1:8001/dashboard`
- OpenAPI Docs: `http://127.0.0.1:8001/docs`

## 2. Optional Security Controls
- **Bearer API Key**: set `TRACEMARK_API_KEY=<secret>` to require `Authorization: Bearer <secret>` on all `/v1` routes (except `/v1/health` and `/v1/model`).
- **Rate Limiting**: set `TRACEMARK_RATE_LIMIT_PER_MINUTE=60` to enforce per-IP sliding-window limits (`429 Too Many Requests`).

## 3. Python SDK Example
```python
from tracemark.sdk import TraceMarkClient

client = TraceMarkClient(base_url="http://127.0.0.1:8001", api_key="your-key")
issuer = client.create_issuer("Acme Voice AI", "Acme Inc.")
receipt = client.embed(open("clip.wav", "rb").read(), issuer_id=issuer["issuer_id"])
marked = client.download_audio(receipt["asset_id"])
verdict = client.verify(marked)
print(verdict["status"], verdict["policy"].get("fingerprint_similarity"))
```

## 4. Key Endpoints
- `POST /v1/issuers` — Create issuer + Ed25519 keypair
- `POST /v1/issuers/{id}/keys/rotate` — Rotate active signing key
- `POST /v1/issuers/{id}/keys/{key_id}/revoke` — Immediately revoke a key
- `POST /v1/issuers/{id}/suspend` — Suspend an issuer (blocks embeds & invalidates proofs)
- `POST /v1/watermarks` — Embed 128-bit locator + sign Ed25519 provenance record + acoustic fingerprint
- `POST /v1/verify` — Synchronous detection & cryptographic verification
- `POST /v1/jobs/verify` & `GET /v1/jobs/{job_id}` — Asynchronous verification jobs
- `GET /v1/assets/{asset_id}/manifest` — Export portable `tracemark.manifest.v1` JSON for offline verification
- `GET /v1/audit` — Append-only audit log
