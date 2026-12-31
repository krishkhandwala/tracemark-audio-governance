"""TraceMark Voice AI Ecosystem API routes (/v1/firewall, /v1/voiceprints, /v1/forensics, /v1/stream/guard)."""
from __future__ import annotations

from fastapi import APIRouter, File, Form, HTTPException, Request, Response, UploadFile, WebSocket, WebSocketDisconnect

from tracemark.ecosystem.anonymizer import anonymize_speaker_voice, redact_audio_spans
from tracemark.ecosystem.call_analytics import analyze_call_dynamics
from tracemark.ecosystem.forensics import analyze_audio_forensics
from tracemark.ecosystem.incidents import IncidentRepository
from tracemark.ecosystem.voice_firewall import BUILTIN_POLICIES, evaluate_voice_firewall
from tracemark.ecosystem.voiceprint import VoiceprintRegistry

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


def _voiceprints(request: Request) -> VoiceprintRegistry:
    reg = getattr(request.app.state, "voiceprints", None)
    if reg is None:
        reg = VoiceprintRegistry()
        request.app.state.voiceprints = reg
    return reg


def _incidents(request: Request) -> IncidentRepository:
    repo = getattr(request.app.state, "incidents", None)
    if repo is None:
        repo = IncidentRepository(request.app.state.settings.database_path)
        request.app.state.incidents = repo
    return repo


# --- Deep Audio Forensics Lab ---


@router.post("/forensics/analyze")
async def forensics_analyze(request: Request, audio: UploadFile = File(...)):
    settings = request.app.state.settings
    if audio.content_type not in ALLOWED_AUDIO_TYPES:
        raise HTTPException(status_code=415, detail="Unsupported audio content type")
    content = await audio.read(settings.max_upload_bytes + 1)
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="Audio exceeds configured upload limit")
    try:
        return analyze_audio_forensics(content).to_dict()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Forensics analysis failed: {exc}") from exc


# --- Speaker Voiceprint Enrollment & Anti-Cloning Guard ---


@router.post("/voiceprints/enroll", status_code=201)
async def enroll_voiceprint(
    request: Request,
    speaker_name: str = Form(...),
    role: str = Form("executive"),
    organization: str | None = Form(default=None),
    audio: UploadFile = File(...),
):
    settings = request.app.state.settings
    content = await audio.read(settings.max_upload_bytes + 1)
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="Audio exceeds configured upload limit")
    try:
        profile = _voiceprints(request).enroll(
            audio_bytes=content,
            speaker_name=speaker_name,
            role=role,
            organization=organization,
        )
        return profile.to_public_dict()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to enroll voiceprint: {exc}") from exc


@router.get("/voiceprints")
def list_voiceprints(request: Request):
    return _voiceprints(request).list_profiles()


@router.delete("/voiceprints/{profile_id}")
def delete_voiceprint(request: Request, profile_id: str):
    if not _voiceprints(request).delete(profile_id):
        raise HTTPException(status_code=404, detail="Voiceprint profile not found")
    return {"deleted": True, "profile_id": profile_id}


@router.post("/voiceprints/verify")
async def verify_voiceprint(
    request: Request,
    profile_id: str | None = Form(default=None),
    audio: UploadFile = File(...),
):
    settings = request.app.state.settings
    content = await audio.read(settings.max_upload_bytes + 1)
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="Audio exceeds configured upload limit")

    spoof_prob = None
    df_det = getattr(request.app.state, "deepfake_detector", None)
    if df_det and df_det.is_ready:
        try:
            spoof_prob = request.app.state.service.analyze_deepfake(content).spoof_probability
        except Exception:
            spoof_prob = None

    try:
        result = _voiceprints(request).verify(
            audio_bytes=content,
            profile_id=profile_id or None,
            spoof_probability=spoof_prob,
        )
        result["spoof_probability"] = spoof_prob
        return result
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Voiceprint verification failed: {exc}") from exc


# --- Real-Time Voice Firewall & Risk Policy Engine ---


@router.get("/firewall/policies")
def list_firewall_policies():
    return [p.to_dict() for p in BUILTIN_POLICIES.values()]


@router.post("/firewall/evaluate")
async def evaluate_firewall(
    request: Request,
    policy_id: str = Form("call_center_fraud"),
    check_voiceprints: bool = Form(True),
    audio: UploadFile = File(...),
):
    """Unified Voice AI Firewall: Watermark + Deepfake + Temporal Splice + Voiceprint + Forensics."""
    settings = request.app.state.settings
    if audio.content_type not in ALLOWED_AUDIO_TYPES:
        raise HTTPException(status_code=415, detail="Unsupported audio content type")
    content = await audio.read(settings.max_upload_bytes + 1)
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="Audio exceeds configured upload limit")

    service = request.app.state.service
    forensics = analyze_audio_forensics(content).to_dict()

    verification_dict = None
    deepfake_dict = None
    if request.app.state.engine.is_ready:
        ver = service.verify_audio(content).model_dump(mode="json")
        verification_dict = ver
        deepfake_dict = ver.get("deepfake")
    elif getattr(request.app.state, "deepfake_detector", None) and request.app.state.deepfake_detector.is_ready:
        deepfake_dict = service.analyze_deepfake(content).model_dump(mode="json")

    vp_dict = None
    reg = _voiceprints(request)
    if check_voiceprints and reg.profiles:
        spoof_p = deepfake_dict.get("spoof_probability") if deepfake_dict else None
        vp_dict = reg.verify(content, spoof_probability=spoof_p)

    decision = evaluate_voice_firewall(
        policy_id=policy_id,
        verification=verification_dict,
        deepfake=deepfake_dict,
        forensics=forensics,
        voiceprint=vp_dict,
    )
    incident = None
    if decision["action"] in {"BLOCK", "QUARANTINE"}:
        incident = _incidents(request).create_incident(
            title=f"{decision['action']}: {audio.filename or 'audio'} ({policy_id})",
            action=decision["action"],
            risk_score=decision["risk_score"],
            policy_id=policy_id,
            triggered_rules=decision["triggered_rules"],
            forensics=forensics,
        )
    return {
        "decision": decision,
        "incident": incident,
        "forensics": forensics,
        "verification": verification_dict,
        "deepfake": deepfake_dict,
        "voiceprint": vp_dict,
    }


# --- Security Incident & Case Management ---


@router.get("/incidents")
def list_incidents(request: Request, status: str | None = None, limit: int = 50):
    return _incidents(request).list_incidents(status=status, limit=limit)


@router.get("/incidents/{incident_id}")
def get_incident(request: Request, incident_id: str):
    inc = _incidents(request).get_incident(incident_id)
    if not inc:
        raise HTTPException(status_code=404, detail="Incident not found")
    return inc


@router.patch("/incidents/{incident_id}")
def update_incident(
    request: Request,
    incident_id: str,
    status: str | None = None,
    analyst_notes: str | None = None,
):
    inc = _incidents(request).update_incident(incident_id, status=status, analyst_notes=analyst_notes)
    if not inc:
        raise HTTPException(status_code=404, detail="Incident not found")
    return inc


# --- Voice Privacy, PII Redaction & Speaker Anonymizer ---


@router.post("/privacy/anonymize")
async def privacy_anonymize(
    request: Request,
    pitch_factor: float = Form(1.18),
    audio: UploadFile = File(...),
):
    content = await audio.read(request.app.state.settings.max_upload_bytes + 1)
    try:
        out = anonymize_speaker_voice(content, pitch_factor=pitch_factor)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return Response(
        content=out,
        media_type="audio/wav",
        headers={"Content-Disposition": 'attachment; filename="anonymized.wav"'},
    )


@router.post("/privacy/redact")
async def privacy_redact(
    request: Request,
    start_sec: float = Form(0.0),
    end_sec: float = Form(1.0),
    mode: str = Form("bleep"),
    audio: UploadFile = File(...),
):
    content = await audio.read(request.app.state.settings.max_upload_bytes + 1)
    try:
        out = redact_audio_spans(content, spans=[(start_sec, end_sec)], mode=mode)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return Response(
        content=out,
        media_type="audio/wav",
        headers={"Content-Disposition": 'attachment; filename="redacted.wav"'},
    )


# --- Call Analytics & Social Engineering Risk Scanner ---


@router.post("/analytics/call")
async def call_analytics(
    request: Request,
    transcript: str | None = Form(default=None),
    audio: UploadFile = File(...),
):
    content = await audio.read(request.app.state.settings.max_upload_bytes + 1)
    effective_transcript = transcript
    auto_transcribed = False
    transcriber = getattr(request.app.state, "transcriber", None)
    if not effective_transcript and transcriber and transcriber.is_ready:
        try:
            effective_transcript = transcriber.transcribe(content)
            auto_transcribed = True
        except Exception:
            effective_transcript = None
    try:
        res = analyze_call_dynamics(content, transcript=effective_transcript)
        res["transcript"] = effective_transcript
        res["auto_transcribed"] = auto_transcribed
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Call analytics failed: {exc}") from exc


# --- Real-Time Streaming WebSocket Call Guard ---


@router.websocket("/stream/guard")
async def stream_call_guard(websocket: WebSocket):
    """Real-time WebSocket call guard: client streams WAV chunks and receives live risk verdicts."""
    await websocket.accept()
    chunk_idx = 0
    try:
        while True:
            audio_bytes = await websocket.receive_bytes()
            chunk_idx += 1
            forensics = analyze_audio_forensics(audio_bytes).to_dict()
            deepfake_dict = None
            df_det = getattr(websocket.app.state, "deepfake_detector", None)
            if df_det and df_det.is_ready:
                try:
                    deepfake_dict = websocket.app.state.service.analyze_deepfake(audio_bytes).model_dump(mode="json")
                except Exception:
                    deepfake_dict = None
            decision = evaluate_voice_firewall(
                policy_id="call_center_fraud",
                verification=None,
                deepfake=deepfake_dict,
                forensics=forensics,
            )
            await websocket.send_json(
                {
                    "chunk": chunk_idx,
                    "action": decision["action"],
                    "risk_score": decision["risk_score"],
                    "triggered_rules": decision["triggered_rules"],
                    "snr_db": forensics["estimated_snr_db"],
                    "spoof_probability": deepfake_dict["spoof_probability"] if deepfake_dict else None,
                }
            )
    except WebSocketDisconnect:
        return
