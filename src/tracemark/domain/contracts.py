"""Stable domain contracts. Keep these independent of FastAPI and PyTorch."""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from pydantic import BaseModel, Field
from typing import Any
from pydantic import BaseModel, ConfigDict, Field


class VerificationStatus(str, Enum):
    VERIFIED = "verified"
    NOT_DETECTED = "not_detected"
    INVALID_PROOF = "invalid_proof"
    UNKNOWN_ISSUER = "unknown_issuer"
    REVOKED_KEY = "revoked_key"
    INDETERMINATE = "indeterminate"


class IssuerStatus(str, Enum):
    ACTIVE = "active"
    SUSPENDED = "suspended"


class KeyStatus(str, Enum):
    ACTIVE = "active"
    ROTATED = "rotated"
    REVOKED = "revoked"


class ModelStatus(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    loaded: bool
    engine: str = "unconfigured"
    model_version: str | None = None
    certified_for_production: bool = False
    message: str


class SigningKeyInfo(BaseModel):
    key_id: str
    issuer_id: str
    public_key_hex: str
    status: KeyStatus
    created_at: datetime
    revoked_at: datetime | None = None
    revocation_reason: str | None = None


class Issuer(BaseModel):
    issuer_id: str
    name: str
    organization: str | None = None
    status: IssuerStatus = IssuerStatus.ACTIVE
    created_at: datetime
    active_key_id: str | None = None
    keys: list[SigningKeyInfo] = Field(default_factory=list)


class CreateIssuerRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    organization: str | None = Field(default=None, max_length=160)


class RevokeKeyRequest(BaseModel):
    reason: str = Field(default="manual_revocation", min_length=1, max_length=240)


class ProvenanceRecord(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    asset_id: str
    payload_hex: str
    issuer_id: str
    key_id: str
    issued_at: datetime
    model_version: str
    content_sha256: str
    original_filename: str | None = None
    policy: dict[str, Any] = Field(default_factory=dict)
    signature_hex: str


class EmbedResult(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    asset_id: str
    payload_hex: str
    issuer_id: str
    key_id: str
    model_version: str
    issued_at: datetime
    signature_hex: str
    audio_download_url: str
    provenance_url: str


class DeepfakeAssessment(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    verdict: str  # "likely_synthetic" | "likely_human" | "uncertain"
    spoof_probability: float = Field(..., ge=0.0, le=1.0)
    authenticity_score: float = Field(..., ge=0.0, le=1.0)
    model_id: str
    raw_scores: dict[str, float] = Field(default_factory=dict)
    timeline: list[dict[str, float]] = Field(default_factory=list)


class VerificationResult(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: VerificationStatus
    watermark_detected: bool
    issuer_id: str | None = None
    issuer_name: str | None = None
    key_id: str | None = None
    asset_id: str | None = None
    payload_hex: str | None = None
    model_version: str | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)
    issued_at: datetime | None = None
    signature_valid: bool | None = None
    policy: dict[str, Any] = Field(default_factory=dict)
    localized_segments: list[dict[str, float]] = Field(default_factory=list)
    deepfake: DeepfakeAssessment | None = None
    checked_at: datetime
    limitations: list[str] = Field(default_factory=list)


class AuditEvent(BaseModel):
    event_id: str
    event_type: str
    actor: str
    issuer_id: str | None = None
    asset_id: str | None = None
    status: str
    details: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
