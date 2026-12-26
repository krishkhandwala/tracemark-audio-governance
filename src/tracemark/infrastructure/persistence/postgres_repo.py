"""PostgreSQL provenance repository adapter (production persistence).

Uses psycopg v3 when TRACEMARK_DATABASE_URL is configured (e.g. Railway Postgres,
Supabase, or Neon). Implements the exact same ProvenanceRepository port as SQLite.
"""
from __future__ import annotations

import json
from typing import Any


class PostgresProvenanceRepository:
    def __init__(self, dsn: str):
        import psycopg
        from psycopg.rows import dict_row

        self._psycopg = psycopg
        self._dict_row = dict_row
        self.dsn = dsn
        self._init_schema()

    def _connect(self):
        return self._psycopg.connect(self.dsn, row_factory=self._dict_row)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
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
                    """
                )
            conn.commit()

    def create_issuer(self, issuer_id: str, name: str, organization: str | None, created_at: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO issuers (issuer_id, name, organization, status, created_at) VALUES (%s, %s, %s, 'active', %s)",
                (issuer_id, name, organization, created_at),
            )
            conn.commit()

    def get_issuer(self, issuer_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            return conn.execute("SELECT * FROM issuers WHERE issuer_id = %s", (issuer_id,)).fetchone()

    def list_issuers(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            return conn.execute("SELECT * FROM issuers ORDER BY created_at DESC").fetchall()

    def update_issuer_status(self, issuer_id: str, status: str) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE issuers SET status = %s WHERE issuer_id = %s", (status, issuer_id))
            conn.commit()

    def create_signing_key(
        self, key_id: str, issuer_id: str, public_key_hex: str, private_key_hex: str, status: str, created_at: str
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO signing_keys (key_id, issuer_id, public_key_hex, private_key_hex, status, created_at) VALUES (%s, %s, %s, %s, %s, %s)",
                (key_id, issuer_id, public_key_hex, private_key_hex, status, created_at),
            )
            conn.commit()

    def get_signing_key(self, key_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            return conn.execute("SELECT * FROM signing_keys WHERE key_id = %s", (key_id,)).fetchone()

    def get_active_signing_key(self, issuer_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            return conn.execute(
                "SELECT * FROM signing_keys WHERE issuer_id = %s AND status = 'active' ORDER BY created_at DESC LIMIT 1",
                (issuer_id,),
            ).fetchone()

    def list_signing_keys(self, issuer_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            return conn.execute(
                "SELECT * FROM signing_keys WHERE issuer_id = %s ORDER BY created_at DESC", (issuer_id,)
            ).fetchall()

    def update_signing_key_status(
        self, key_id: str, status: str, revoked_at: str | None = None, revocation_reason: str | None = None
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE signing_keys SET status = %s, revoked_at = COALESCE(%s, revoked_at), revocation_reason = COALESCE(%s, revocation_reason) WHERE key_id = %s",
                (status, revoked_at, revocation_reason, key_id),
            )
            conn.commit()

    def _row_to_record(self, row: dict[str, Any]) -> dict[str, Any]:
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
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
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
            conn.commit()

    def get_record(self, asset_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM provenance_records WHERE asset_id = %s", (asset_id,)).fetchone()
            return self._row_to_record(row) if row else None

    def get_record_by_payload_hex(self, payload_hex: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM provenance_records WHERE payload_hex = %s", (payload_hex.lower(),)
            ).fetchone()
            return self._row_to_record(row) if row else None

    def list_records(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM provenance_records ORDER BY issued_at DESC LIMIT %s", (limit,)
            ).fetchall()
            return [self._row_to_record(r) for r in rows]

    def delete_record(self, asset_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM provenance_records WHERE asset_id = %s", (asset_id,))
            conn.commit()
            return cur.rowcount > 0

    def append_audit_event(self, event: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_events (
                    event_id, event_type, actor, issuer_id, asset_id, status, details_json, created_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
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
            conn.commit()

    def list_audit_events(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_events ORDER BY created_at DESC LIMIT %s", (limit,)
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["details"] = json.loads(d.pop("details_json"))
                out.append(d)
            return out
