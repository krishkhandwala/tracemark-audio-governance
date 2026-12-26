"""SQLite-backed provenance, issuer, key, and audit repository.

Implements the ProvenanceRepository port for local development and single-node
deployments. Can be swapped for a PostgreSQL adapter without changing domain
or application code.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


class SQLiteProvenanceRepository:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS issuers (
                    issuer_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    organization TEXT,
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS signing_keys (
                    key_id TEXT PRIMARY KEY,
                    issuer_id TEXT NOT NULL REFERENCES issuers(issuer_id),
                    public_key_hex TEXT NOT NULL,
                    private_key_hex TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at TEXT NOT NULL,
                    revoked_at TEXT,
                    revocation_reason TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_signing_keys_issuer ON signing_keys(issuer_id);

                CREATE TABLE IF NOT EXISTS provenance_records (
                    asset_id TEXT PRIMARY KEY,
                    payload_hex TEXT NOT NULL UNIQUE,
                    issuer_id TEXT NOT NULL REFERENCES issuers(issuer_id),
                    key_id TEXT NOT NULL REFERENCES signing_keys(key_id),
                    issued_at TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    original_filename TEXT,
                    policy_json TEXT NOT NULL,
                    signature_hex TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_provenance_payload ON provenance_records(payload_hex);

                CREATE TABLE IF NOT EXISTS audit_events (
                    event_id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    issuer_id TEXT,
                    asset_id TEXT,
                    status TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_audit_created ON audit_events(created_at DESC);
                """
            )

    # --- Issuers & Keys ---

    def create_issuer(self, issuer_id: str, name: str, organization: str | None, created_at: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO issuers (issuer_id, name, organization, status, created_at) VALUES (?, ?, ?, 'active', ?)",
                (issuer_id, name, organization, created_at),
            )

    def get_issuer(self, issuer_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM issuers WHERE issuer_id = ?", (issuer_id,)).fetchone()
            return dict(row) if row else None

    def list_issuers(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM issuers ORDER BY created_at DESC").fetchall()
            return [dict(r) for r in rows]

    def update_issuer_status(self, issuer_id: str, status: str) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE issuers SET status = ? WHERE issuer_id = ?", (status, issuer_id))

    def create_signing_key(
        self,
        key_id: str,
        issuer_id: str,
        public_key_hex: str,
        private_key_hex: str,
        status: str,
        created_at: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO signing_keys (key_id, issuer_id, public_key_hex, private_key_hex, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (key_id, issuer_id, public_key_hex, private_key_hex, status, created_at),
            )

    def get_signing_key(self, key_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM signing_keys WHERE key_id = ?", (key_id,)).fetchone()
            return dict(row) if row else None

    def get_active_signing_key(self, issuer_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM signing_keys WHERE issuer_id = ? AND status = 'active' ORDER BY created_at DESC LIMIT 1",
                (issuer_id,),
            ).fetchone()
            return dict(row) if row else None

    def list_signing_keys(self, issuer_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM signing_keys WHERE issuer_id = ? ORDER BY created_at DESC",
                (issuer_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def update_signing_key_status(
        self,
        key_id: str,
        status: str,
        revoked_at: str | None = None,
        revocation_reason: str | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE signing_keys
                SET status = ?, revoked_at = COALESCE(?, revoked_at), revocation_reason = COALESCE(?, revocation_reason)
                WHERE key_id = ?
                """,
                (status, revoked_at, revocation_reason, key_id),
            )

    # --- Provenance Records ---

    def _row_to_record(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["policy"] = json.loads(d.pop("policy_json"))
        return d

    def save_record(self, asset_id: str, record: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO provenance_records (
                    asset_id, payload_hex, issuer_id, key_id, issued_at,
                    model_version, content_sha256, original_filename, policy_json, signature_hex
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    asset_id,
                    record["payload_hex"],
                    record["issuer_id"],
                    record["key_id"],
                    record["issued_at"],
                    record["model_version"],
                    record["content_sha256"],
                    record.get("original_filename"),
                    json.dumps(record.get("policy", {})),
                    record["signature_hex"],
                ),
            )

    def get_record(self, asset_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM provenance_records WHERE asset_id = ?", (asset_id,)).fetchone()
            return self._row_to_record(row) if row else None

    def get_record_by_payload_hex(self, payload_hex: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM provenance_records WHERE payload_hex = ?", (payload_hex.lower(),)
            ).fetchone()
            return self._row_to_record(row) if row else None

    def list_records(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM provenance_records ORDER BY issued_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [self._row_to_record(r) for r in rows]

    def delete_record(self, asset_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM provenance_records WHERE asset_id = ?", (asset_id,))
            return cur.rowcount > 0

    # --- Audit Events ---

    def append_audit_event(self, event: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_events (
                    event_id, event_type, actor, issuer_id, asset_id, status, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event["event_id"],
                    event["event_type"],
                    event["actor"],
                    event.get("issuer_id"),
                    event.get("asset_id"),
                    event["status"],
                    json.dumps(event.get("details", {})),
                    event["created_at"],
                ),
            )

    def list_audit_events(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_events ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            result = []
            for r in rows:
                d = dict(r)
                d["details"] = json.loads(d.pop("details_json"))
                result.append(d)
            return result
