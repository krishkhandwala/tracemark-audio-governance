"""Versioned HTTP API routes (/v1)."""
from __future__ import annotations

import json
import uuid
from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, Request, Response, UploadFile

from tracemark.application.services import TraceMarkService
from tracemark.domain.contracts import (
    AuditEvent,
    CreateIssuerRequest,
    DeepfakeAssessment,
    EmbedResult,
    Issuer,
    ModelStatus,
    ProvenanceRecord,
    RevokeKeyRequest,
    SigningKeyInfo,
    VerificationResult,
)

router = APIRouter()

ALLOWED_AUDIO_TYPES = {
    "audio/wav",
    "audio/x-wav",
    "audio/wave",
    "audio/vnd.wave",
    "audio/mpeg",
    "audio/mp4",
    "audio/ogg",
    "application/octet-stream",
}


def _service(request: Request) -> TraceMarkService:
    return request.app.state.service


@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/model", response_model=ModelStatus)
def model_status(request: Request):
    engine = request.app.state.engine
    if engine.is_ready:
        return ModelStatus(
            loaded=True,
            engine=engine.engine_name,
            model_version=engine.model_version,
            certified_for_production=False,
            message=f"Engine '{engine.engine_name}' ({engine.model_version}) is active for development and pilot workflows.",
        )
    return ModelStatus(
        loaded=False,
        engine="unconfigured",
        model_version=None,
        certified_for_production=False,
        message="No trained and evaluated model is configured. Watermark operations are disabled.",
    )


# --- Issuers & Keys ---


@router.post("/issuers", response_model=Issuer, status_code=201)
def create_issuer(request: Request, body: CreateIssuerRequest):
    return _service(request).create_issuer(name=body.name, organization=body.organization)


@router.get("/issuers", response_model=list[Issuer])
def list_issuers(request: Request):
    return _service(request).list_issuers()


@router.get("/issuers/{issuer_id}", response_model=Issuer)
def get_issuer(request: Request, issuer_id: str):
    issuer = _service(request).get_issuer(issuer_id)
    if not issuer:
        raise HTTPException(status_code=404, detail="Issuer not found")
    return issuer


@router.post("/issuers/{issuer_id}/suspend", response_model=Issuer)
def suspend_issuer(request: Request, issuer_id: str):
    try:
        return _service(request).suspend_issuer(issuer_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/issuers/{issuer_id}/reactivate", response_model=Issuer)
def reactivate_issuer(request: Request, issuer_id: str):
    try:
        return _service(request).reactivate_issuer(issuer_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/issuers/{issuer_id}/keys/rotate", response_model=SigningKeyInfo)
def rotate_key(request: Request, issuer_id: str):
    try:
        return _service(request).rotate_issuer_key(issuer_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/issuers/{issuer_id}/keys/{key_id}/revoke", response_model=SigningKeyInfo)
def revoke_key(request: Request, issuer_id: str, key_id: str, body: RevokeKeyRequest):
    try:
        return _service(request).revoke_issuer_key(issuer_id, key_id, reason=body.reason)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# --- Watermarking & Verification ---


@router.post("/watermarks", response_model=EmbedResult, status_code=201)
async def embed_watermark(
    request: Request,
    issuer_id: str = Form(...),
    policy_json: str | None = Form(default=None),
    audio: UploadFile = File(...),
):
    settings = request.app.state.settings
    if audio.content_type not in ALLOWED_AUDIO_TYPES:
        raise HTTPException(status_code=415, detail="Unsupported audio content type")
    content = await audio.read(settings.max_upload_bytes + 1)
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="Audio exceeds configured upload limit")
    if not request.app.state.engine.is_ready:
        raise HTTPException(status_code=503, detail="Watermark engine is not configured")

    policy = None
    if policy_json:
        try:
            policy = json.loads(policy_json)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="Invalid policy_json") from exc

    try:
        return _service(request).embed_audio(
            audio_bytes=content,
            issuer_id=issuer_id,
            original_filename=audio.filename,
            policy=policy,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to process audio: {exc}") from exc


@router.post("/detect-deepfake", response_model=DeepfakeAssessment)
async def detect_deepfake(request: Request, audio: UploadFile = File(...)):
    """Passive AI voice / deepfake detection (works even on un-watermarked audio)."""
    settings = request.app.state.settings
    if audio.content_type not in ALLOWED_AUDIO_TYPES:
        raise HTTPException(status_code=415, detail="Unsupported audio content type")
    content = await audio.read(settings.max_upload_bytes + 1)
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="Audio exceeds configured upload limit")
    if not getattr(request.app.state, "deepfake_detector", None) or not request.app.state.deepfake_detector.is_ready:
        raise HTTPException(
            status_code=503,
            detail="Passive deepfake detector is not configured. Set TRACEMARK_DEEPFAKE_DETECTOR=hf to enable.",
        )
    try:
        return _service(request).analyze_deepfake(content)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to analyze audio: {exc}") from exc


@router.post("/verify", response_model=VerificationResult)
async def verify_audio(request: Request, audio: UploadFile = File(...)):
    settings = request.app.state.settings
    if audio.content_type not in ALLOWED_AUDIO_TYPES:
        raise HTTPException(status_code=415, detail="Unsupported audio content type")
    content = await audio.read(settings.max_upload_bytes + 1)
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="Audio exceeds configured upload limit")
    if not request.app.state.engine.is_ready:
        raise HTTPException(status_code=503, detail="Watermark detector is not configured; verification is unavailable")
    try:
        return _service(request).verify_audio(content)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to verify audio: {exc}") from exc


# --- Assets & Audit ---


@router.post("/verify/batch")
async def verify_audio_batch(request: Request, files: list[UploadFile] = File(...)):
    settings = request.app.state.settings
    if not request.app.state.engine.is_ready:
        raise HTTPException(status_code=503, detail="Watermark detector is not configured; verification is unavailable")
    if len(files) > 20:
        raise HTTPException(status_code=400, detail="Batch size exceeds maximum of 20 files")

    results = []
    verified_count = 0
    not_detected_count = 0
    failed_count = 0
    service = _service(request)

    for f in files:
        content = await f.read(settings.max_upload_bytes + 1)
        if len(content) > settings.max_upload_bytes:
            failed_count += 1
            results.append({"filename": f.filename, "error": "Exceeds upload limit"})
            continue
        try:
            verdict = service.verify_audio(content).model_dump(mode="json")
            if verdict["status"] == "verified":
                verified_count += 1
            elif verdict["status"] == "not_detected":
                not_detected_count += 1
            else:
                failed_count += 1
            results.append({"filename": f.filename, "verdict": verdict})
        except Exception as exc:
            failed_count += 1
            results.append({"filename": f.filename, "error": str(exc)})

    return {
        "total": len(files),
        "verified": verified_count,
        "not_detected": not_detected_count,
        "failed": failed_count,
        "results": results,
    }


@router.get("/assets", response_model=list[ProvenanceRecord])
def list_assets(request: Request, limit: int = 50):
    return _service(request).list_assets(limit=limit)


@router.get("/assets/{asset_id}", response_model=ProvenanceRecord)
def get_asset(request: Request, asset_id: str):
    asset = _service(request).get_asset(asset_id)
    if not asset:
        raise HTTPException(status_code=404, detail="Asset not found")
    return asset


@router.get("/assets/{asset_id}/audio")
def download_asset_audio(request: Request, asset_id: str):
    try:
        data = _service(request).get_asset_audio(asset_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Asset audio not found") from exc
    return Response(
        content=data,
        media_type="audio/wav",
        headers={"Content-Disposition": f'attachment; filename="{asset_id}.wav"'},
    )


@router.delete("/assets/{asset_id}")
def delete_asset(request: Request, asset_id: str):
    if not _service(request).delete_asset(asset_id):
        raise HTTPException(status_code=404, detail="Asset not found")
    return {"deleted": True, "asset_id": asset_id}


@router.get("/assets/{asset_id}/manifest")
def get_asset_manifest(request: Request, asset_id: str):
    manifest = _service(request).export_manifest(asset_id)
    if not manifest:
        raise HTTPException(status_code=404, detail="Asset not found")
    return manifest


@router.post("/jobs/verify", status_code=202)
async def submit_verify_job(
    request: Request,
    background_tasks: BackgroundTasks,
    audio: UploadFile = File(...),
):
    settings = request.app.state.settings
    if audio.content_type not in ALLOWED_AUDIO_TYPES:
        raise HTTPException(status_code=415, detail="Unsupported audio content type")
    content = await audio.read(settings.max_upload_bytes + 1)
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="Audio exceeds configured upload limit")
    if not request.app.state.engine.is_ready:
        raise HTTPException(status_code=503, detail="Watermark detector is not configured; verification is unavailable")

    job_id = f"job_{uuid.uuid4().hex[:12]}"
    jobs: dict = request.app.state.jobs
    jobs[job_id] = {"job_id": job_id, "status": "pending", "result": None, "error": None}
    service = _service(request)

    def _run() -> None:
        try:
            res = service.verify_audio(content)
            jobs[job_id] = {"job_id": job_id, "status": "completed", "result": res.model_dump(mode="json"), "error": None}
        except Exception as exc:
            jobs[job_id] = {"job_id": job_id, "status": "failed", "result": None, "error": str(exc)}

    background_tasks.add_task(_run)
    return {"job_id": job_id, "status": "pending", "poll_url": f"{settings.api_v1_prefix}/jobs/{job_id}"}


@router.get("/jobs/{job_id}")
def get_job_status(request: Request, job_id: str):
    job = request.app.state.jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@router.get("/stats")
def platform_stats(request: Request):
    return _service(request).get_stats()


@router.get("/audit", response_model=list[AuditEvent])
def list_audit(request: Request, limit: int = 100):
    return _service(request).list_audit_events(limit=limit)


# --- Interactive Playground (Attack Simulator) ---


def _apply_audio_attack(audio_bytes: bytes, attack: str) -> bytes:
    """Apply a realistic channel distortion for live robustness demonstrations."""
    import io
    import numpy as np
    import soundfile as sf
    from scipy.signal import butter, filtfilt, resample_poly

    data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)

    if attack == "noise":
        rng = np.random.default_rng(42)
        rms = float(np.sqrt(np.mean(mono ** 2)) + 1e-8)
        # ~20 dB SNR additive white Gaussian noise
        noise_std = rms / (10.0 ** (20.0 / 20.0))
        out = np.clip(mono + rng.normal(0.0, noise_std, size=mono.shape).astype(np.float32), -1.0, 1.0)
    elif attack == "gain":
        # -6 dB attenuation
        out = np.clip(mono * 0.5, -1.0, 1.0)
    elif attack == "lowpass":
        # Telephony / VoIP 3.4 kHz low-pass filter
        cutoff = min(3400.0, sr * 0.45)
        b, a = butter(4, cutoff / (0.5 * sr), btype="low")
        out = np.clip(filtfilt(b, a, mono).astype(np.float32), -1.0, 1.0)
    elif attack == "resample":
        # Downsample to 8 kHz (telephony) and back to original sample rate
        if sr > 8000:
            down = resample_poly(mono, 8000, sr).astype(np.float32)
            out = np.clip(resample_poly(down, sr, 8000).astype(np.float32)[: len(mono)], -1.0, 1.0)
        else:
            out = mono
    elif attack == "crop":
        # Trim 5% from start and 5% from end
        trim = max(1, int(len(mono) * 0.05))
        out = mono[trim:-trim] if len(mono) > 2 * trim else mono
    else:
        raise ValueError(f"Unsupported attack type: {attack}")

    buf = io.BytesIO()
    sf.write(buf, out, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@router.post("/playground/attack")
async def playground_attack(
    request: Request,
    attack: str = Form("noise"),
    audio: UploadFile = File(...),
):
    """Apply a simulated channel attack (noise, gain, lowpass, resample, crop) to uploaded audio."""
    settings = request.app.state.settings
    if audio.content_type not in ALLOWED_AUDIO_TYPES:
        raise HTTPException(status_code=415, detail="Unsupported audio content type")
    content = await audio.read(settings.max_upload_bytes + 1)
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="Audio exceeds configured upload limit")
    try:
        attacked = _apply_audio_attack(content, attack.lower().strip())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to apply attack: {exc}") from exc
    return Response(
        content=attacked,
        media_type="audio/wav",
        headers={"Content-Disposition": f'attachment; filename="attacked_{attack}.wav"'},
    )


# --- Customer API Keys, Usage Metering & Forensic Certificates ---


@router.post("/api-keys", status_code=201)
def create_api_key(request: Request, name: str = "Production Key", plan: str = "growth"):
    """Issue a scoped customer API key (tm_live_...) for SaaS onboarding."""
    import secrets
    from datetime import datetime, timezone

    key_id = f"ak_{uuid.uuid4().hex[:10]}"
    secret_token = f"tm_live_{secrets.token_urlsafe(24)}"
    record = {
        "key_id": key_id,
        "name": name,
        "plan": plan,
        "prefix": secret_token[:14] + "...",
        "token": secret_token,
        "status": "active",
        "requests_count": 0,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    keys: dict = getattr(request.app.state, "customer_api_keys", None)
    if keys is None:
        keys = {}
        request.app.state.customer_api_keys = keys
    keys[key_id] = record
    return record


@router.get("/api-keys")
def list_api_keys(request: Request):
    keys: dict = getattr(request.app.state, "customer_api_keys", {})
    # Never re-expose full secret token on list; show prefix only
    return [
        {k: v for k, v in rec.items() if k != "token"}
        for rec in keys.values()
    ]


@router.delete("/api-keys/{key_id}")
def revoke_api_key(request: Request, key_id: str):
    keys: dict = getattr(request.app.state, "customer_api_keys", {})
    if key_id not in keys:
        raise HTTPException(status_code=404, detail="API key not found")
    keys[key_id]["status"] = "revoked"
    return {"revoked": True, "key_id": key_id}


@router.get("/usage")
def get_usage_analytics(request: Request):
    """Live SaaS usage metering & platform telemetry."""
    stats = _service(request).get_stats()
    keys: dict = getattr(request.app.state, "customer_api_keys", {})
    active_keys = [k for k in keys.values() if k.get("status") == "active"]
    total_key_requests = sum(int(k.get("requests_count", 0)) for k in keys.values())
    df_det = getattr(request.app.state, "deepfake_detector", None)
    return {
        "stats": stats,
        "active_api_keys": len(active_keys),
        "total_api_keys": len(keys),
        "metered_api_requests": total_key_requests,
        "watermark_engine": request.app.state.engine.engine_name,
        "deepfake_detector_ready": bool(df_det and df_det.is_ready),
        "deepfake_model_id": df_det.model_id if df_det else None,
    }


@router.get("/compliance/eu-ai-act")
def eu_ai_act_compliance_summary(request: Request):
    """Machine-readable EU AI Act Article 50 audio provenance readiness report."""
    from datetime import datetime, timezone

    stats = _service(request).get_stats()
    df_det = getattr(request.app.state, "deepfake_detector", None)
    return {
        "regulation": "EU AI Act — Article 50 (Transparency Obligations for Synthetic Audio)",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "controls": {
            "imperceptible_watermarking": {
                "enabled": request.app.state.engine.is_ready,
                "engine": request.app.state.engine.engine_name,
                "model_version": request.app.state.engine.model_version,
                "payload_bits": 128,
            },
            "cryptographic_provenance": {
                "algorithm": "Ed25519",
                "key_rotation_supported": True,
                "instant_key_revocation_supported": True,
                "portable_manifest_export": True,
            },
            "passive_deepfake_detection": {
                "enabled": bool(df_det and df_det.is_ready),
                "model_id": df_det.model_id if df_det else None,
                "temporal_localization": True,
            },
            "audit_trail": {
                "append_only_events": stats.get("audit_events", 0),
                "signed_assets": stats.get("assets", 0),
                "registered_issuers": stats.get("issuers", 0),
            },
        },
    }


@router.get("/assets/{asset_id}/certificate")
def get_asset_certificate(request: Request, asset_id: str):
    """Printable HTML Cryptographic Provenance Certificate for compliance & customers."""
    from fastapi.responses import HTMLResponse

    manifest = _service(request).export_manifest(asset_id)
    if not manifest:
        raise HTTPException(status_code=404, detail="Asset not found")
    claim = manifest["claim"]
    issuer = manifest["issuer"]
    sig = manifest["signature"]
    sig_hex = sig.get("signature_hex") or sig.get("value_hex") or sig.get("hex") or str(sig)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>TraceMark Provenance Certificate — {asset_id}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0b0f19; color: #f8fafc; padding: 40px 20px; }}
    .cert {{ max-width: 760px; margin: 0 auto; background: #111827; border: 2px solid #6366f1; border-radius: 16px; padding: 36px; }}
    .hdr {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #263147; padding-bottom: 18px; margin-bottom: 24px; }}
    .badge {{ background: rgba(16,185,129,0.15); border: 1px solid #10b981; color: #34d399; padding: 6px 14px; border-radius: 999px; font-weight: 700; font-size: 0.82rem; }}
    h1 {{ font-size: 1.5rem; margin: 0; }}
    .grid {{ display: grid; grid-template-columns: 180px 1fr; gap: 12px 16px; font-size: 0.9rem; }}
    .k {{ color: #94a3b8; font-weight: 600; }}
    .v {{ font-family: ui-monospace, monospace; word-break: break-all; color: #e2e8f0; }}
    .foot {{ margin-top: 28px; padding-top: 16px; border-top: 1px solid #263147; display: flex; justify-content: space-between; align-items: center; font-size: 0.8rem; color: #94a3b8; }}
    button {{ background: #6366f1; color: #fff; border: none; padding: 8px 16px; border-radius: 8px; cursor: pointer; font-weight: 600; }}
    @media print {{ body {{ background: #fff; color: #111; }} .cert {{ background: #fff; border-color: #111; }} .v {{ color: #111; }} button {{ display: none; }} }}
  </style>
</head>
<body>
  <div class="cert">
    <div class="hdr">
      <div>
        <h1>TraceMark Provenance Certificate</h1>
        <div style="color:#94a3b8;font-size:0.85rem;margin-top:4px;">Cryptographic Audio Origin &amp; EU AI Act Art. 50 Record</div>
      </div>
      <span class="badge">✓ ED25519 SIGNED</span>
    </div>
    <div class="grid">
      <div class="k">Asset ID</div><div class="v">{claim['asset_id']}</div>
      <div class="k">Issuer</div><div class="v">{issuer['name']} ({issuer.get('organization') or 'Verified Issuer'})</div>
      <div class="k">Issuer ID</div><div class="v">{claim['issuer_id']}</div>
      <div class="k">Signing Key ID</div><div class="v">{claim['key_id']}</div>
      <div class="k">Issued At (UTC)</div><div class="v">{claim['issued_at']}</div>
      <div class="k">Watermark Engine</div><div class="v">{claim['model_version']}</div>
      <div class="k">128-bit Payload</div><div class="v">{claim['payload_hex']}</div>
      <div class="k">Content SHA-256</div><div class="v">{claim['content_sha256']}</div>
      <div class="k">Ed25519 Signature</div><div class="v">{sig_hex}</div>
    </div>
    <div class="foot">
      <span>Schema: {manifest['schema']}</span>
      <button onclick="window.print()">Print / Save PDF</button>
    </div>
  </div>
</body>
</html>"""
    return HTMLResponse(html)
