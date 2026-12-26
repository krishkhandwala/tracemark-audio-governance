"""Versioned HTTP API routes (/v1)."""
from __future__ import annotations

import json
import uuid
from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, Request, Response, UploadFile

from tracemark.application.services import TraceMarkService
from tracemark.domain.contracts import (
    AuditEvent,
    CreateIssuerRequest,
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
