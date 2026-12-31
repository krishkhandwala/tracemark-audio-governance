"""SQLite-persisted stores for Customer API Keys and Speaker Voiceprint Profiles.

Replaces in-memory dicts so API keys, usage metering counters, and enrolled
executive voiceprints survive server restarts.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import hmac
from pathlib import Path
import secrets
import sqlite3
import uuid
from typing import Any

import numpy as np

from tracemark.ecosystem.voiceprint import VoiceprintProfile, cosine_similarity, extract_voiceprint


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class SQLiteApiKeyStore:
    """Persisted customer API key & usage metering store."""

    def __init__(self, db_path: str = "./data/tracemark.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS customer_api_keys (
                    key_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    plan TEXT NOT NULL,
                    prefix TEXT NOT NULL,
                    token_sha256 TEXT NOT NULL UNIQUE,
                    status TEXT NOT NULL,
                    requests_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def create_key(self, name: str = "Production Key", plan: str = "growth") -> dict[str, Any]:
        key_id = f"ak_{uuid.uuid4().hex[:10]}"
        secret_token = f"tm_live_{secrets.token_urlsafe(24)}"
        prefix = secret_token[:14] + "..."
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO customer_api_keys (key_id, name, plan, prefix, token_sha256, status, requests_count, created_at)
                VALUES (?, ?, ?, ?, ?, 'active', 0, ?)
                """,
                (key_id, name, plan, prefix, _hash_token(secret_token), now),
            )
            conn.commit()
        return {
            "key_id": key_id,
            "name": name,
            "plan": plan,
            "prefix": prefix,
            "token": secret_token,  # Returned once on creation
            "status": "active",
            "requests_count": 0,
            "created_at": now,
        }

    def list_keys(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT key_id, name, plan, prefix, status, requests_count, created_at FROM customer_api_keys ORDER BY created_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def revoke_key(self, key_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE customer_api_keys SET status = 'revoked' WHERE key_id = ?",
                (key_id,),
            )
            conn.commit()
            return cur.rowcount > 0

    def authenticate_and_meter(self, token: str) -> dict[str, Any] | None:
        """Verify Bearer token against active hashed keys and increment requests_count atomically."""
        if not token:
            return None
        digest = _hash_token(token)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT key_id, name, plan, status, token_sha256 FROM customer_api_keys WHERE token_sha256 = ? AND status = 'active'",
                (digest,),
            ).fetchone()
            if not row or not hmac.compare_digest(row["token_sha256"], digest):
                return None
            conn.execute(
                "UPDATE customer_api_keys SET requests_count = requests_count + 1 WHERE key_id = ?",
                (row["key_id"],),
            )
            conn.commit()
            return {"key_id": row["key_id"], "name": row["name"], "plan": row["plan"]}


class SQLiteVoiceprintRegistry:
    """SQLite-persisted Speaker Voiceprint Registry with optional neural ECAPA-TDNN backend."""

    def __init__(self, db_path: str = "./data/tracemark.db", match_threshold: float = 0.86, use_ecapa: bool = False):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.match_threshold = match_threshold
        self._ecapa = None
        if use_ecapa:
            try:
                from speechbrain.inference.speaker import EncoderClassifier
                self._ecapa = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb")
            except Exception:
                self._ecapa = None
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS voiceprint_profiles (
                    profile_id TEXT PRIMARY KEY,
                    speaker_name TEXT NOT NULL,
                    role TEXT NOT NULL,
                    organization TEXT,
                    embedding_blob BLOB NOT NULL,
                    embedding_dim INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _extract(self, audio_bytes: bytes) -> np.ndarray:
        if self._ecapa is not None:
            import torch
            from tracemark.ecosystem.audio_io import decode_audio_bytes

            mono, _ = decode_audio_bytes(audio_bytes, target_sr=16_000)
            wav = torch.from_numpy(mono).unsqueeze(0)
            with torch.no_grad():
                emb = self._ecapa.encode_batch(wav).squeeze().cpu().numpy().astype(np.float32)
            norm = float(np.linalg.norm(emb))
            return emb / norm if norm > 1e-8 else emb
        return extract_voiceprint(audio_bytes)

    @property
    def profiles(self) -> list[dict[str, Any]]:
        return self.list_profiles()

    def enroll(
        self,
        audio_bytes: bytes,
        speaker_name: str,
        role: str = "executive",
        organization: str | None = None,
    ) -> VoiceprintProfile:
        emb = self._extract(audio_bytes).astype(np.float32)
        pid = f"vp_{uuid.uuid4().hex[:10]}"
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO voiceprint_profiles (profile_id, speaker_name, role, organization, embedding_blob, embedding_dim, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (pid, speaker_name, role, organization, emb.tobytes(), int(len(emb)), now),
            )
            conn.commit()
        return VoiceprintProfile(
            profile_id=pid,
            speaker_name=speaker_name,
            role=role,
            organization=organization,
            embedding=emb,
            created_at=now,
        )

    def list_profiles(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT profile_id, speaker_name, role, organization, embedding_dim, created_at FROM voiceprint_profiles ORDER BY created_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def delete(self, profile_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM voiceprint_profiles WHERE profile_id = ?", (profile_id,))
            conn.commit()
            return cur.rowcount > 0

    def verify(
        self,
        audio_bytes: bytes,
        profile_id: str | None = None,
        spoof_probability: float | None = None,
    ) -> dict[str, Any]:
        probe = self._extract(audio_bytes)
        with self._connect() as conn:
            if profile_id:
                rows = conn.execute(
                    "SELECT * FROM voiceprint_profiles WHERE profile_id = ?", (profile_id,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM voiceprint_profiles").fetchall()

        if not rows:
            return {
                "matched": False,
                "best_match": None,
                "similarity": 0.0,
                "clone_attack_alert": False,
                "reason": "No enrolled voiceprints available.",
            }

        best_row = None
        best_sim = -1.0
        for row in rows:
            emb = np.frombuffer(row["embedding_blob"], dtype=np.float32)
            if len(emb) != len(probe):
                continue
            sim = cosine_similarity(probe, emb)
            if sim > best_sim:
                best_sim = sim
                best_row = row

        if best_row is None:
            return {"matched": False, "best_match": None, "similarity": 0.0, "clone_attack_alert": False}

        matched = best_sim >= self.match_threshold
        clone_alert = bool(matched and spoof_probability is not None and spoof_probability >= 0.60)
        best_public = {
            "profile_id": best_row["profile_id"],
            "speaker_name": best_row["speaker_name"],
            "role": best_row["role"],
            "organization": best_row["organization"],
            "embedding_dim": best_row["embedding_dim"],
            "created_at": best_row["created_at"],
        }
        return {
            "matched": matched,
            "best_match": best_public,
            "similarity": round(best_sim, 4),
            "threshold": self.match_threshold,
            "clone_attack_alert": clone_alert,
            "alert_message": (
                f"CRITICAL: Synthetic voice clone detected impersonating {best_row['speaker_name']} ({best_row['role']})!"
                if clone_alert
                else None
            ),
        }
