"""FastAPI composition root for the TraceMark modular monolith."""
from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path
import hmac
import time
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

from tracemark.application.ports import DeepfakeDetector, WatermarkEngine
from tracemark.application.services import TraceMarkService
from tracemark.core.config import Settings, get_settings
from tracemark.ecosystem.incidents import IncidentRepository
from tracemark.ecosystem.stores import SQLiteApiKeyStore, SQLiteVoiceprintRegistry
from tracemark.ecosystem.stt import UnconfiguredTranscriber, WhisperTranscriber
from tracemark.http_api.v1.ecosystem_routes import router as ecosystem_router
from tracemark.http_api.v1.routes import router as v1_router
from tracemark.infrastructure.ml.deepfake_detector import UnconfiguredDeepfakeDetector
from tracemark.infrastructure.ml.dsp_engine import SpreadSpectrumWatermarkEngine
from tracemark.infrastructure.ml.placeholder import UnconfiguredWatermarkEngine
from tracemark.infrastructure.persistence.sqlite_repo import SQLiteProvenanceRepository
from tracemark.infrastructure.storage.local import LocalObjectStore

DASHBOARD_HTML = Path(__file__).parent / "web" / "dashboard.html"
LANDING_HTML = Path(__file__).parent / "web" / "landing.html"
ECOSYSTEM_HTML = Path(__file__).parent / "web" / "ecosystem.html"


def _build_engine(settings: Settings) -> WatermarkEngine:
    mode = (settings.watermark_engine or "unconfigured").lower()
    if mode == "dsp":
        return SpreadSpectrumWatermarkEngine()
    if mode == "audioseal":
        from tracemark.infrastructure.ml.audioseal_engine import AudioSealWatermarkEngine
        return AudioSealWatermarkEngine()
    if mode == "pytorch" or settings.model_checkpoint:
        from tracemark.infrastructure.ml.pytorch_engine import PyTorchWatermarkEngine
        if settings.model_checkpoint:
            return PyTorchWatermarkEngine(settings.model_checkpoint)
    return UnconfiguredWatermarkEngine()


def _build_deepfake_detector(settings: Settings) -> DeepfakeDetector:
    mode = (settings.deepfake_detector or "unconfigured").lower()
    if mode == "hf":
        from tracemark.infrastructure.ml.deepfake_detector import HuggingFaceDeepfakeDetector
        return HuggingFaceDeepfakeDetector(model_id=settings.deepfake_model_id)
    return UnconfiguredDeepfakeDetector()


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    engine = _build_engine(cfg)
    deepfake_detector = _build_deepfake_detector(cfg)
    if cfg.database_url:
        from tracemark.infrastructure.persistence.postgres_repo import PostgresProvenanceRepository
        repo = PostgresProvenanceRepository(cfg.database_url)
    else:
        repo = SQLiteProvenanceRepository(cfg.database_path)

    if cfg.s3_bucket:
        from tracemark.infrastructure.storage.s3 import S3ObjectStore
        store = S3ObjectStore(
            bucket=cfg.s3_bucket,
            endpoint_url=cfg.s3_endpoint_url,
            access_key_id=cfg.s3_access_key_id,
            secret_access_key=cfg.s3_secret_access_key,
        )
    else:
        store = LocalObjectStore(cfg.storage_root)
    service = TraceMarkService(
        engine=engine,
        repo=repo,
        store=store,
        api_prefix=cfg.api_v1_prefix,
        deepfake_detector=deepfake_detector,
    )

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description="TraceMark — Audio Provenance & Cryptographic Watermarking Platform",
    )
    app.state.settings = cfg
    app.state.engine = engine
    app.state.deepfake_detector = deepfake_detector
    app.state.model_configured = engine.is_ready
    app.state.service = service
    app.state.jobs = {}
    app.state.api_key_store = SQLiteApiKeyStore(cfg.database_path)
    app.state.voiceprints = SQLiteVoiceprintRegistry(
        cfg.database_path,
        use_ecapa=(cfg.voiceprint_engine or "").lower() == "ecapa",
    )
    app.state.incidents = IncidentRepository(cfg.database_path)
    app.state.transcriber = (
        WhisperTranscriber(cfg.whisper_model) if cfg.whisper_model else UnconfiguredTranscriber()
    )
    rate_buckets: dict[str, deque[float]] = defaultdict(deque)

    @app.middleware("http")
    async def rate_limit_middleware(request: Request, call_next):
        limit = cfg.rate_limit_per_minute
        if limit > 0 and request.url.path.startswith(cfg.api_v1_prefix):
            now = time.monotonic()
            client_ip = request.client.host if request.client else "unknown"
            bucket = rate_buckets[client_ip]
            while bucket and now - bucket[0] >= 60.0:
                bucket.popleft()
            if len(bucket) >= limit:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Rate limit exceeded"},
                    headers={"Retry-After": "60"},
                )
            bucket.append(now)
        return await call_next(request)

    @app.middleware("http")
    async def bearer_auth_middleware(request: Request, call_next):
        expected = cfg.api_key
        path = request.url.path
        auth = request.headers.get("authorization", "")
        token = auth[7:] if auth.lower().startswith("bearer ") else ""

        # Authenticate & meter persisted SQLite customer API keys
        matched_customer_key = app.state.api_key_store.authenticate_and_meter(token) if token else None

        if expected and path.startswith(cfg.api_v1_prefix) and path not in {
            f"{cfg.api_v1_prefix}/health",
            f"{cfg.api_v1_prefix}/model",
        }:
            if not matched_customer_key and not hmac.compare_digest(token, expected):
                return JSONResponse(status_code=401, content={"detail": "Invalid or missing API key"})
        return await call_next(request)

    app.include_router(v1_router, prefix=cfg.api_v1_prefix)
    app.include_router(ecosystem_router, prefix=cfg.api_v1_prefix)

    @app.get("/", response_class=HTMLResponse)
    def root():
        if LANDING_HTML.exists():
            return HTMLResponse(LANDING_HTML.read_text(encoding="utf-8"))
        return HTMLResponse(f"<h1>{cfg.app_name}</h1><p><a href='/dashboard'>Console</a> | <a href='/docs'>Docs</a></p>")

    @app.get("/dashboard", response_class=HTMLResponse)
    def dashboard():
        if DASHBOARD_HTML.exists():
            return HTMLResponse(DASHBOARD_HTML.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>TraceMark Dashboard</h1><p>Dashboard template not found.</p>")

    @app.get("/ecosystem", response_class=HTMLResponse)
    def ecosystem_soc():
        if ECOSYSTEM_HTML.exists():
            return HTMLResponse(ECOSYSTEM_HTML.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>TraceMark Voice AI SOC</h1><p>Ecosystem template not found.</p>")

    return app


app = create_app()
