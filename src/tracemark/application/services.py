"""Application services orchestrating domain rules, crypto, ML, and persistence."""
from __future__ import annotations

import hashlib
import os
import uuid
from datetime import datetime, timezone
from typing import Any

from tracemark.application.ports import (
    DeepfakeDetector,
    ObjectStore,
    ProvenanceRepository,
    WatermarkEngine,
)
from tracemark.fingerprint import compute_acoustic_fingerprint, fingerprint_similarity
from tracemark.domain.contracts import (
    AuditEvent,
    DeepfakeAssessment,
    EmbedResult,
    Issuer,
    IssuerStatus,
    KeyStatus,
    ProvenanceRecord,
    SigningKeyInfo,
    VerificationResult,
    VerificationStatus,
)
from tracemark.infrastructure.crypto.ed25519 import Ed25519RecordSigner, canonicalize_record


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _now_dt() -> datetime:
    return datetime.now(timezone.utc)


def _canonical_payload_dict(record: dict[str, Any]) -> dict[str, Any]:
    """Fields covered by the Ed25519 provenance signature."""
    return {
        "asset_id": record["asset_id"],
        "payload_hex": record["payload_hex"],
        "issuer_id": record["issuer_id"],
        "key_id": record["key_id"],
        "issued_at": record["issued_at"],
        "model_version": record["model_version"],
        "content_sha256": record["content_sha256"],
        "policy": record.get("policy", {}),
    }


class TraceMarkService:
    def __init__(
        self,
        engine: WatermarkEngine,
        repo: ProvenanceRepository,
        store: ObjectStore,
        api_prefix: str = "/v1",
        deepfake_detector: DeepfakeDetector | None = None,
    ):
        self.engine = engine
        self.repo = repo
        self.store = store
        self.api_prefix = api_prefix.rstrip("/")
        self.deepfake_detector = deepfake_detector

    def _log(
        self,
        event_type: str,
        status: str,
        actor: str = "api",
        issuer_id: str | None = None,
        asset_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.repo.append_audit_event(
            {
                "event_id": f"evt_{uuid.uuid4().hex[:12]}",
                "event_type": event_type,
                "actor": actor,
                "issuer_id": issuer_id,
                "asset_id": asset_id,
                "status": status,
                "details": details or {},
                "created_at": _now_iso(),
            }
        )

    # --- Issuers & Keys ---

    def _build_issuer(self, row: dict[str, Any]) -> Issuer:
        keys = [
            SigningKeyInfo(
                key_id=k["key_id"],
                issuer_id=k["issuer_id"],
                public_key_hex=k["public_key_hex"],
                status=KeyStatus(k["status"]),
                created_at=datetime.fromisoformat(k["created_at"]),
                revoked_at=datetime.fromisoformat(k["revoked_at"]) if k["revoked_at"] else None,
                revocation_reason=k["revocation_reason"],
            )
            for k in self.repo.list_signing_keys(row["issuer_id"])
        ]
        active = next((k.key_id for k in keys if k.status == KeyStatus.ACTIVE), None)
        return Issuer(
            issuer_id=row["issuer_id"],
            name=row["name"],
            organization=row["organization"],
            status=IssuerStatus(row["status"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            active_key_id=active,
            keys=keys,
        )

    def create_issuer(self, name: str, organization: str | None = None) -> Issuer:
        issuer_id = f"iss_{uuid.uuid4().hex[:12]}"
        now = _now_iso()
        self.repo.create_issuer(issuer_id, name, organization, now)

        signer = Ed25519RecordSigner.generate()
        key_id = f"key_{uuid.uuid4().hex[:12]}"
        self.repo.create_signing_key(
            key_id=key_id,
            issuer_id=issuer_id,
            public_key_hex=signer.public_key_bytes().hex(),
            private_key_hex=signer.private_key_bytes().hex(),
            status=KeyStatus.ACTIVE.value,
            created_at=now,
        )
        self._log("issuer.created", "ok", issuer_id=issuer_id, details={"name": name, "key_id": key_id})
        row = self.repo.get_issuer(issuer_id)
        assert row is not None
        return self._build_issuer(row)

    def get_issuer(self, issuer_id: str) -> Issuer | None:
        row = self.repo.get_issuer(issuer_id)
        return self._build_issuer(row) if row else None

    def list_issuers(self) -> list[Issuer]:
        return [self._build_issuer(r) for r in self.repo.list_issuers()]

    def suspend_issuer(self, issuer_id: str) -> Issuer:
        issuer = self.repo.get_issuer(issuer_id)
        if not issuer:
            raise KeyError(f"Issuer not found: {issuer_id}")
        self.repo.update_issuer_status(issuer_id, IssuerStatus.SUSPENDED.value)
        self._log("issuer.suspended", "ok", issuer_id=issuer_id)
        updated = self.repo.get_issuer(issuer_id)
        assert updated is not None
        return self._build_issuer(updated)

    def reactivate_issuer(self, issuer_id: str) -> Issuer:
        issuer = self.repo.get_issuer(issuer_id)
        if not issuer:
            raise KeyError(f"Issuer not found: {issuer_id}")
        self.repo.update_issuer_status(issuer_id, IssuerStatus.ACTIVE.value)
        self._log("issuer.reactivated", "ok", issuer_id=issuer_id)
        updated = self.repo.get_issuer(issuer_id)
        assert updated is not None
        return self._build_issuer(updated)

    def rotate_issuer_key(self, issuer_id: str) -> SigningKeyInfo:
        issuer = self.repo.get_issuer(issuer_id)
        if not issuer:
            raise KeyError(f"Issuer not found: {issuer_id}")
        current = self.repo.get_active_signing_key(issuer_id)
        if current:
            self.repo.update_signing_key_status(current["key_id"], KeyStatus.ROTATED.value)

        signer = Ed25519RecordSigner.generate()
        key_id = f"key_{uuid.uuid4().hex[:12]}"
        now = _now_iso()
        self.repo.create_signing_key(
            key_id=key_id,
            issuer_id=issuer_id,
            public_key_hex=signer.public_key_bytes().hex(),
            private_key_hex=signer.private_key_bytes().hex(),
            status=KeyStatus.ACTIVE.value,
            created_at=now,
        )
        self._log("key.rotated", "ok", issuer_id=issuer_id, details={"new_key_id": key_id})
        k = self.repo.get_signing_key(key_id)
        assert k is not None
        return SigningKeyInfo(
            key_id=k["key_id"],
            issuer_id=k["issuer_id"],
            public_key_hex=k["public_key_hex"],
            status=KeyStatus(k["status"]),
            created_at=datetime.fromisoformat(k["created_at"]),
        )

    def revoke_issuer_key(self, issuer_id: str, key_id: str, reason: str) -> SigningKeyInfo:
        k = self.repo.get_signing_key(key_id)
        if not k or k["issuer_id"] != issuer_id:
            raise KeyError(f"Key not found for issuer: {key_id}")
        now = _now_iso()
        self.repo.update_signing_key_status(key_id, KeyStatus.REVOKED.value, revoked_at=now, revocation_reason=reason)
        self._log("key.revoked", "ok", issuer_id=issuer_id, details={"key_id": key_id, "reason": reason})
        updated = self.repo.get_signing_key(key_id)
        assert updated is not None
        return SigningKeyInfo(
            key_id=updated["key_id"],
            issuer_id=updated["issuer_id"],
            public_key_hex=updated["public_key_hex"],
            status=KeyStatus(updated["status"]),
            created_at=datetime.fromisoformat(updated["created_at"]),
            revoked_at=datetime.fromisoformat(updated["revoked_at"]) if updated["revoked_at"] else None,
            revocation_reason=updated["revocation_reason"],
        )

    # --- Watermarking & Provenance ---

    def embed_audio(
        self,
        audio_bytes: bytes,
        issuer_id: str,
        original_filename: str | None = None,
        policy: dict[str, Any] | None = None,
    ) -> EmbedResult:
        if not self.engine.is_ready:
            raise RuntimeError("Watermark engine is not configured")

        issuer = self.repo.get_issuer(issuer_id)
        if not issuer:
            raise KeyError(f"Issuer not found: {issuer_id}")
        if issuer["status"] != IssuerStatus.ACTIVE.value:
            raise PermissionError("Issuer is suspended")

        active_key = self.repo.get_active_signing_key(issuer_id)
        if not active_key:
            raise PermissionError("Issuer has no active signing key; rotate keys first")

        payload = os.urandom(16)  # 128-bit opaque asset locator
        payload_hex = payload.hex()
        asset_id = f"ast_{uuid.uuid4().hex[:12]}"

        marked_audio = self.engine.embed(audio_bytes, payload)
        content_sha256 = hashlib.sha256(marked_audio).hexdigest()
        issued_at = _now_iso()
        model_version = self.engine.model_version or "unknown"
        merged_policy = dict(policy or {"disclosure": "ai_or_platform_origin"})
        merged_policy["acoustic_fingerprint"] = compute_acoustic_fingerprint(marked_audio)

        record_unsigned: dict[str, Any] = {
            "asset_id": asset_id,
            "payload_hex": payload_hex,
            "issuer_id": issuer_id,
            "key_id": active_key["key_id"],
            "issued_at": issued_at,
            "model_version": model_version,
            "content_sha256": content_sha256,
            "original_filename": original_filename,
            "policy": merged_policy,
        }

        signer = Ed25519RecordSigner.from_private_bytes(bytes.fromhex(active_key["private_key_hex"]))
        signature_hex = signer.sign(canonicalize_record(_canonical_payload_dict(record_unsigned))).hex()
        record_unsigned["signature_hex"] = signature_hex

        self.store.put(f"assets/{asset_id}.wav", marked_audio, "audio/wav")
        self.repo.save_record(asset_id, record_unsigned)
        self._log(
            "watermark.embedded",
            "ok",
            issuer_id=issuer_id,
            asset_id=asset_id,
            details={"key_id": active_key["key_id"], "model_version": model_version},
        )

        return EmbedResult(
            asset_id=asset_id,
            payload_hex=payload_hex,
            issuer_id=issuer_id,
            key_id=active_key["key_id"],
            model_version=model_version,
            issued_at=datetime.fromisoformat(issued_at),
            signature_hex=signature_hex,
            audio_download_url=f"{self.api_prefix}/assets/{asset_id}/audio",
            provenance_url=f"{self.api_prefix}/assets/{asset_id}",
        )

    def analyze_deepfake(self, audio_bytes: bytes) -> DeepfakeAssessment:
        if not self.deepfake_detector or not self.deepfake_detector.is_ready:
            raise RuntimeError("Passive deepfake detector is not configured")
        res = self.deepfake_detector.analyze(audio_bytes)
        self._log(
            "deepfake.analyzed",
            res.verdict,
            details={"spoof_probability": res.spoof_probability, "model_id": res.model_id},
        )
        return DeepfakeAssessment(
            verdict=res.verdict,
            spoof_probability=res.spoof_probability,
            authenticity_score=res.authenticity_score,
            model_id=res.model_id,
            raw_scores=res.raw_scores,
            timeline=res.timeline,
        )

    def _optional_deepfake(self, audio_bytes: bytes) -> DeepfakeAssessment | None:
        if self.deepfake_detector and self.deepfake_detector.is_ready:
            return self.analyze_deepfake(audio_bytes)
        return None

    def verify_audio(self, audio_bytes: bytes) -> VerificationResult:
        if not self.engine.is_ready:
            raise RuntimeError("Watermark engine is not configured")

        checked_at = _now_dt()
        detection = self.engine.detect(audio_bytes)
        deepfake = self._optional_deepfake(audio_bytes)

        if not detection.detected or detection.payload is None:
            self._log("verification.checked", VerificationStatus.NOT_DETECTED.value)
            return VerificationResult(
                status=VerificationStatus.NOT_DETECTED,
                watermark_detected=False,
                model_version=detection.model_version,
                confidence=detection.confidence,
                deepfake=deepfake,
                checked_at=checked_at,
                limitations=[
                    "No valid watermark was detected.",
                    "Absence of a watermark does not prove human origin or absence of manipulation.",
                ],
            )

        payload_hex = detection.payload.hex()
        record = self.repo.get_record_by_payload_hex(payload_hex)
        if not record:
            self._log(
                "verification.checked",
                VerificationStatus.UNKNOWN_ISSUER.value,
                details={"payload_hex": payload_hex},
            )
            return VerificationResult(
                status=VerificationStatus.UNKNOWN_ISSUER,
                watermark_detected=True,
                payload_hex=payload_hex,
                model_version=detection.model_version,
                confidence=detection.confidence,
                checked_at=checked_at,
                limitations=[
                    "A watermark payload was decoded, but no matching provenance record exists in this registry.",
                    "A decoded payload alone is never proof of authenticity.",
                ],
            )

        issuer = self.repo.get_issuer(record["issuer_id"])
        signing_key = self.repo.get_signing_key(record["key_id"])
        if not issuer or not signing_key:
            self._log("verification.checked", VerificationStatus.INVALID_PROOF.value, asset_id=record["asset_id"])
            return VerificationResult(
                status=VerificationStatus.INVALID_PROOF,
                watermark_detected=True,
                issuer_id=record["issuer_id"],
                asset_id=record["asset_id"],
                payload_hex=payload_hex,
                model_version=detection.model_version,
                confidence=detection.confidence,
                signature_valid=False,
                checked_at=checked_at,
                limitations=["Issuer or signing key metadata is missing."],
            )

        if signing_key["status"] == KeyStatus.REVOKED.value:
            self._log(
                "verification.checked",
                VerificationStatus.REVOKED_KEY.value,
                issuer_id=issuer["issuer_id"],
                asset_id=record["asset_id"],
            )
            return VerificationResult(
                status=VerificationStatus.REVOKED_KEY,
                watermark_detected=True,
                issuer_id=issuer["issuer_id"],
                issuer_name=issuer["name"],
                key_id=signing_key["key_id"],
                asset_id=record["asset_id"],
                payload_hex=payload_hex,
                model_version=detection.model_version,
                confidence=detection.confidence,
                issued_at=datetime.fromisoformat(record["issued_at"]),
                signature_valid=False,
                policy=record.get("policy", {}),
                deepfake=deepfake,
                checked_at=checked_at,
                limitations=[
                    f"Signing key {signing_key['key_id']} was revoked ({signing_key.get('revocation_reason') or 'no reason'})."
                ],
            )

        canonical = canonicalize_record(_canonical_payload_dict(record))
        sig_valid = Ed25519RecordSigner.verify(
            canonical,
            bytes.fromhex(record["signature_hex"]),
            bytes.fromhex(signing_key["public_key_hex"]),
        )

        if not sig_valid or issuer["status"] != IssuerStatus.ACTIVE.value:
            self._log(
                "verification.checked",
                VerificationStatus.INVALID_PROOF.value,
                issuer_id=issuer["issuer_id"],
                asset_id=record["asset_id"],
            )
            return VerificationResult(
                status=VerificationStatus.INVALID_PROOF,
                watermark_detected=True,
                issuer_id=issuer["issuer_id"],
                issuer_name=issuer["name"],
                key_id=signing_key["key_id"],
                asset_id=record["asset_id"],
                payload_hex=payload_hex,
                model_version=detection.model_version,
                confidence=detection.confidence,
                issued_at=datetime.fromisoformat(record["issued_at"]),
                signature_valid=sig_valid,
                policy=record.get("policy", {}),
                deepfake=deepfake,
                checked_at=checked_at,
                limitations=["Cryptographic provenance signature or issuer status failed verification."],
            )

        result_policy = dict(record.get("policy", {}))
        expected_fp = result_policy.get("acoustic_fingerprint")
        if expected_fp:
            actual_fp = compute_acoustic_fingerprint(audio_bytes)
            result_policy["fingerprint_similarity"] = fingerprint_similarity(expected_fp, actual_fp)

        self._log(
            "verification.checked",
            VerificationStatus.VERIFIED.value,
            issuer_id=issuer["issuer_id"],
            asset_id=record["asset_id"],
        )
        return VerificationResult(
            status=VerificationStatus.VERIFIED,
            watermark_detected=True,
            issuer_id=issuer["issuer_id"],
            issuer_name=issuer["name"],
            key_id=signing_key["key_id"],
            asset_id=record["asset_id"],
            payload_hex=payload_hex,
            model_version=detection.model_version,
            confidence=detection.confidence,
            deepfake=deepfake,
            issued_at=datetime.fromisoformat(record["issued_at"]),
            signature_valid=True,
            policy=result_policy,
            localized_segments=list(detection.localized_segments),
            checked_at=checked_at,
            limitations=[
                "Provenance confirms the issuer signed this asset record; it does not prove speaker identity."
            ],
        )

    # --- Assets & Audit ---

    def get_asset(self, asset_id: str) -> ProvenanceRecord | None:
        rec = self.repo.get_record(asset_id)
        return ProvenanceRecord(**rec) if rec else None

    def list_assets(self, limit: int = 50) -> list[ProvenanceRecord]:
        return [ProvenanceRecord(**r) for r in self.repo.list_records(limit=limit)]

    def get_asset_audio(self, asset_id: str) -> bytes:
        return self.store.get(f"assets/{asset_id}.wav")

    def delete_asset(self, asset_id: str) -> bool:
        rec = self.repo.get_record(asset_id)
        if not rec:
            return False
        self.store.delete(f"assets/{asset_id}.wav")
        deleted = self.repo.delete_record(asset_id)
        if deleted:
            self._log("asset.deleted", "ok", issuer_id=rec["issuer_id"], asset_id=asset_id)
        return deleted

    def export_manifest(self, asset_id: str) -> dict[str, Any] | None:
        """Export a self-contained C2PA-style provenance manifest for offline Ed25519 verification."""
        rec = self.repo.get_record(asset_id)
        if not rec:
            return None
        issuer = self.repo.get_issuer(rec["issuer_id"])
        key = self.repo.get_signing_key(rec["key_id"])
        return {
            "schema": "tracemark.manifest.v1",
            "claim": _canonical_payload_dict(rec),
            "signature": {
                "algorithm": "Ed25519",
                "key_id": rec["key_id"],
                "key_status": key["status"] if key else "unknown",
                "public_key_hex": key["public_key_hex"] if key else None,
                "signature_hex": rec["signature_hex"],
            },
            "issuer": {
                "issuer_id": rec["issuer_id"],
                "name": issuer["name"] if issuer else None,
                "organization": issuer["organization"] if issuer else None,
                "status": issuer["status"] if issuer else "unknown",
            },
        }

    def list_audit_events(self, limit: int = 100) -> list[AuditEvent]:
        return [AuditEvent(**e) for e in self.repo.list_audit_events(limit=limit)]

    def get_stats(self) -> dict[str, Any]:
        issuers = self.repo.list_issuers()
        records = self.repo.list_records(limit=10_000)
        events = self.repo.list_audit_events(limit=10_000)
        return {
            "engine": self.engine.engine_name,
            "model_version": self.engine.model_version,
            "issuers_total": len(issuers),
            "issuers_active": sum(1 for i in issuers if i["status"] == IssuerStatus.ACTIVE.value),
            "assets_total": len(records),
            "audit_events_total": len(events),
            "verifications_total": sum(1 for e in events if e["event_type"] == "verification.checked"),
        }
