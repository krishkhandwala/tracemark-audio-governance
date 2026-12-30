"""SQLite-persisted Security Incident & Alert Triage Engine for Voice AI SOC."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import uuid
from typing import Any


class IncidentRepository:
    """Persisted incident & case management store for blocked/quarantined voice threats."""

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
                CREATE TABLE IF NOT EXISTS voice_incidents (
                    incident_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    status TEXT NOT NULL,
                    action TEXT NOT NULL,
                    risk_score INTEGER NOT NULL,
                    policy_id TEXT NOT NULL,
                    triggered_rules_json TEXT NOT NULL,
                    forensics_json TEXT NOT NULL,
                    analyst_notes TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def create_incident(
        self,
        title: str,
        action: str,
        risk_score: int,
        policy_id: str,
        triggered_rules: list[str],
        forensics: dict[str, Any],
    ) -> dict[str, Any]:
        incident_id = f"inc_{uuid.uuid4().hex[:10]}"
        now = datetime.now(timezone.utc).isoformat()
        if risk_score >= 85:
            severity = "critical"
        elif risk_score >= 65:
            severity = "high"
        elif risk_score >= 40:
            severity = "medium"
        else:
            severity = "low"

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO voice_incidents (
                    incident_id, title, severity, status, action, risk_score,
                    policy_id, triggered_rules_json, forensics_json, analyst_notes,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    incident_id,
                    title,
                    severity,
                    "open",
                    action,
                    int(risk_score),
                    policy_id,
                    json.dumps(triggered_rules),
                    json.dumps(forensics),
                    "",
                    now,
                    now,
                ),
            )
            conn.commit()
        return self.get_incident(incident_id)  # type: ignore[return-value]

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "incident_id": row["incident_id"],
            "title": row["title"],
            "severity": row["severity"],
            "status": row["status"],
            "action": row["action"],
            "risk_score": row["risk_score"],
            "policy_id": row["policy_id"],
            "triggered_rules": json.loads(row["triggered_rules_json"]),
            "forensics": json.loads(row["forensics_json"]),
            "analyst_notes": row["analyst_notes"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def get_incident(self, incident_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM voice_incidents WHERE incident_id = ?", (incident_id,)
            ).fetchone()
        return self._row_to_dict(row) if row else None

    def list_incidents(self, status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM voice_incidents WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM voice_incidents ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def update_incident(
        self,
        incident_id: str,
        status: str | None = None,
        analyst_notes: str | None = None,
    ) -> dict[str, Any] | None:
        existing = self.get_incident(incident_id)
        if not existing:
            return None
        new_status = status or existing["status"]
        new_notes = analyst_notes if analyst_notes is not None else existing["analyst_notes"]
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE voice_incidents
                SET status = ?, analyst_notes = ?, updated_at = ?
                WHERE incident_id = ?
                """,
                (new_status, new_notes, now, incident_id),
            )
            conn.commit()
        return self.get_incident(incident_id)
