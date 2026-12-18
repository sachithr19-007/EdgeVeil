"""SQLite-backed event and risk store for EdgeVeil Modules 7 and 8.

The public interface matches the Module 7 store that it replaces, so the API
endpoints and response formats stay the same. Module 5 validates event
metadata, Module 6 scores it, and this module stores both records in SQLite.

All SQL uses parameter placeholders. Values are never joined into SQL text.
Raw camera frames and unmasked images are never stored.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from threading import RLock
from typing import Any, Mapping, Optional

from config import DatabaseConfig, RiskScoringConfig
from database.database import Database, utc_now_iso
from database.errors import DatabaseCorruptionError, DatabaseError, DuplicateEventError
from database.validation import (
    MetadataValidationError,
    validate_event_payload,
)
from event_classification.event_models import EventRecord, EventType
from event_classification.event_utils import EventValidationError
from risk_scoring.risk_engine import RiskEngine
from risk_scoring.risk_models import RiskAssessment, RiskCategory

_EVENT_COLUMNS = (
    "event_id",
    "event_type",
    "start_timestamp",
    "end_timestamp",
    "track_ids_json",
    "confidence",
    "evidence_json",
    "source_modules_json",
    "zone_id",
    "status",
    "metadata_json",
    "created_at",
)

_RISK_COLUMNS = (
    "assessment_id",
    "event_id",
    "event_type",
    "risk_score",
    "risk_category",
    "base_score",
    "adjustments_json",
    "evidence_summary_json",
    "explanation",
    "assessment_timestamp",
    "confidence",
    "insufficient_evidence",
    "policy_version",
    "missing_evidence_json",
    "created_at",
)


def _dump_json(value: Any, label: str) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise DatabaseError(f"Could not encode {label} as JSON metadata: {exc}") from exc


def _load_json(raw: Any, label: str) -> Any:
    try:
        return json.loads(str(raw))
    except (TypeError, ValueError) as exc:
        raise DatabaseCorruptionError(f"Stored {label} is not valid JSON.") from exc


def _row_to_event(row: sqlite3.Row) -> EventRecord:
    payload = {
        "event_id": row["event_id"],
        "event_type": row["event_type"],
        "start_timestamp": row["start_timestamp"],
        "end_timestamp": row["end_timestamp"],
        "track_ids": _load_json(row["track_ids_json"], "event track_ids"),
        "confidence": row["confidence"],
        "evidence": _load_json(row["evidence_json"], "event evidence"),
        "source_modules": _load_json(row["source_modules_json"], "event source_modules"),
        "zone_id": row["zone_id"],
        "status": row["status"],
        "metadata": _load_json(row["metadata_json"], "event metadata"),
    }
    try:
        return EventRecord.from_dict(payload)
    except EventValidationError as exc:
        raise DatabaseCorruptionError(
            f"Stored event {row['event_id']!r} is invalid: {exc}"
        ) from exc


def _row_to_risk(row: sqlite3.Row) -> RiskAssessment:
    adjustments = _load_json(row["adjustments_json"], "risk adjustments")
    payload = {
        "assessment_id": row["assessment_id"],
        "event_id": row["event_id"],
        "event_type": row["event_type"],
        "risk_score": row["risk_score"],
        "risk_category": row["risk_category"],
        "base_score": row["base_score"],
        "adjustments": adjustments,
        "evidence_summary": _load_json(row["evidence_summary_json"], "risk evidence_summary"),
        "explanation": row["explanation"],
        "assessment_timestamp": row["assessment_timestamp"],
        "confidence": row["confidence"],
        "insufficient_evidence": bool(row["insufficient_evidence"]),
        "policy_version": row["policy_version"],
        "missing_evidence": _load_json(row["missing_evidence_json"], "risk missing_evidence"),
    }
    try:
        return RiskAssessment.from_dict(payload)
    except Exception as exc:
        raise DatabaseCorruptionError(
            f"Stored risk assessment for event {row['event_id']!r} is invalid: {exc}"
        ) from exc


class DatabaseEventStore:
    """SQLite event store with Module 5 validation and Module 6 risk scoring."""

    def __init__(
        self,
        risk_config: Optional[RiskScoringConfig] = None,
        risk_engine: Optional[RiskEngine] = None,
        database: Optional[Database] = None,
        db_path: Optional[str | Path] = None,
        config: Optional[DatabaseConfig] = None,
    ) -> None:
        self.risk_config = risk_config or RiskScoringConfig.from_env()
        self.risk_engine = risk_engine or RiskEngine(self.risk_config)
        if database is not None:
            self.database = database
        elif config is not None:
            self.database = Database(config)
        elif db_path is not None:
            self.database = Database(DatabaseConfig(database_path=Path(db_path)))
        else:
            self.database = Database(DatabaseConfig.from_env())
        self.db_path = self.database.path
        self._lock = RLock()

    # ------------------------------------------------------------------ #
    # Events and risks
    # ------------------------------------------------------------------ #
    def add_event(
        self, payload: Mapping[str, Any]
    ) -> tuple[EventRecord, RiskAssessment]:
        event = EventRecord.from_dict(validate_event_payload(payload))
        with self._lock, self.database.connection() as connection:
            existing = connection.execute(
                "SELECT event_id FROM events WHERE event_id = ?",
                (event.event_id,),
            ).fetchone()
            if existing is not None:
                raise DuplicateEventError(
                    f"Event {event.event_id!r} already exists."
                )
            assessment = self.risk_engine.assess(event)
            now = utc_now_iso()
            try:
                connection.execute(
                    "INSERT INTO events ("
                    + ", ".join(_EVENT_COLUMNS)
                    + ") VALUES ("
                    + ", ".join("?" for _ in _EVENT_COLUMNS)
                    + ")",
                    (
                        event.event_id,
                        event.event_type.value,
                        event.start_timestamp,
                        event.end_timestamp,
                        _dump_json(list(event.track_ids), "track_ids"),
                        float(event.confidence),
                        _dump_json(list(event.evidence), "evidence"),
                        _dump_json(list(event.source_modules), "source_modules"),
                        event.zone_id,
                        event.status.value,
                        _dump_json(dict(event.metadata), "metadata"),
                        now,
                    ),
                )
                connection.execute(
                    "INSERT INTO risk_assessments ("
                    + ", ".join(_RISK_COLUMNS)
                    + ") VALUES ("
                    + ", ".join("?" for _ in _RISK_COLUMNS)
                    + ")",
                    (
                        assessment.assessment_id,
                        assessment.event_id,
                        assessment.event_type,
                        float(assessment.risk_score),
                        assessment.risk_category.value,
                        float(assessment.base_score),
                        _dump_json(
                            [item.to_dict() for item in assessment.adjustments],
                            "adjustments",
                        ),
                        _dump_json(list(assessment.evidence_summary), "evidence_summary"),
                        assessment.explanation,
                        assessment.assessment_timestamp,
                        None if assessment.confidence is None else float(assessment.confidence),
                        int(bool(assessment.insufficient_evidence)),
                        assessment.policy_version,
                        _dump_json(list(assessment.missing_evidence), "missing_evidence"),
                        now,
                    ),
                )
                self._write_audit(
                    connection,
                    "event_created",
                    "event",
                    event.event_id,
                    {
                        "event_type": event.event_type.value,
                        "assessment_id": assessment.assessment_id,
                        "risk_category": assessment.risk_category.value,
                    },
                )
            except sqlite3.IntegrityError as exc:
                raise DuplicateEventError(
                    f"Event {event.event_id!r} already exists."
                ) from exc
            return event, assessment

    def list_events(self, event_type: Optional[str] = None) -> list[EventRecord]:
        query = "SELECT * FROM events"
        params: list[Any] = []
        if event_type is not None:
            wanted = EventType.from_value(event_type).value
            query += " WHERE event_type = ?"
            params.append(wanted)
        query += " ORDER BY rowid ASC"
        with self.database.read_connection() as connection:
            rows = connection.execute(query, params).fetchall()
        return [_row_to_event(row) for row in rows]

    def get_event(self, event_id: str) -> Optional[EventRecord]:
        if not isinstance(event_id, str) or not event_id:
            return None
        with self.database.read_connection() as connection:
            row = connection.execute(
                "SELECT * FROM events WHERE event_id = ?",
                (event_id,),
            ).fetchone()
        return None if row is None else _row_to_event(row)

    def event_exists(self, event_id: str) -> bool:
        if not isinstance(event_id, str) or not event_id:
            return False
        with self.database.read_connection() as connection:
            row = connection.execute(
                "SELECT 1 FROM events WHERE event_id = ?",
                (event_id,),
            ).fetchone()
        return row is not None

    def delete_event(self, event_id: str) -> bool:
        if not isinstance(event_id, str) or not event_id:
            return False
        with self._lock, self.database.connection() as connection:
            cursor = connection.execute(
                "DELETE FROM events WHERE event_id = ?",
                (event_id,),
            )
            deleted = cursor.rowcount > 0
            if deleted:
                self._write_audit(
                    connection, "event_deleted", "event", event_id, {}
                )
            return deleted

    def list_risks(
        self,
        event_type: Optional[str] = None,
        risk_category: Optional[str] = None,
    ) -> list[RiskAssessment]:
        clauses: list[str] = []
        params: list[Any] = []
        if event_type is not None:
            clauses.append("event_type = ?")
            params.append(EventType.from_value(event_type).value)
        if risk_category is not None:
            clauses.append("risk_category = ?")
            params.append(RiskCategory.from_value(risk_category).value)
        query = "SELECT * FROM risk_assessments"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY rowid ASC"
        with self.database.read_connection() as connection:
            rows = connection.execute(query, params).fetchall()
        return [_row_to_risk(row) for row in rows]

    def get_risk(self, event_id: str) -> Optional[RiskAssessment]:
        if not isinstance(event_id, str) or not event_id:
            return None
        with self.database.read_connection() as connection:
            row = connection.execute(
                "SELECT * FROM risk_assessments WHERE event_id = ?",
                (event_id,),
            ).fetchone()
        return None if row is None else _row_to_risk(row)

    @property
    def event_count(self) -> int:
        with self.database.read_connection() as connection:
            row = connection.execute("SELECT COUNT(*) AS count FROM events").fetchone()
        return int(row["count"])

    @property
    def risk_count(self) -> int:
        with self.database.read_connection() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS count FROM risk_assessments"
            ).fetchone()
        return int(row["count"])

    def health(self) -> dict[str, Any]:
        """Small database health report for the API health endpoint."""
        self.database.has_expected_tables()
        return {
            "status": "ok",
            "engine": "sqlite",
            "schema_tables": self.database.table_names(),
            "event_count": self.event_count,
            "risk_count": self.risk_count,
        }

    # ------------------------------------------------------------------ #
    # System settings
    # ------------------------------------------------------------------ #
    @staticmethod
    def _validate_setting_key(key: Any) -> str:
        if not isinstance(key, str) or not key.strip():
            raise MetadataValidationError("Setting key must be a non-empty string.")
        if len(key) > 128:
            raise MetadataValidationError("Setting key must be 128 characters or fewer.")
        return key.strip()

    @staticmethod
    def _validate_setting_value(value: Any) -> str:
        if not isinstance(value, str):
            raise MetadataValidationError("Setting value must be a string.")
        if len(value) > 4096:
            raise MetadataValidationError("Setting value must be 4096 characters or fewer.")
        return value

    def set_setting(self, key: str, value: str) -> dict[str, Any]:
        clean_key = self._validate_setting_key(key)
        clean_value = self._validate_setting_value(value)
        now = utc_now_iso()
        with self._lock, self.database.connection() as connection:
            connection.execute(
                "INSERT INTO system_settings (key, value, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value, "
                "updated_at = excluded.updated_at",
                (clean_key, clean_value, now),
            )
            self._write_audit(
                connection,
                "setting_updated",
                "system_setting",
                clean_key,
                {},
            )
        return {"key": clean_key, "value": clean_value, "updated_at": now}

    def get_setting(self, key: str) -> Optional[str]:
        if not isinstance(key, str) or not key.strip():
            return None
        with self.database.read_connection() as connection:
            row = connection.execute(
                "SELECT value FROM system_settings WHERE key = ?",
                (key.strip(),),
            ).fetchone()
        return None if row is None else str(row["value"])

    def get_setting_record(self, key: str) -> Optional[dict[str, Any]]:
        if not isinstance(key, str) or not key.strip():
            return None
        with self.database.read_connection() as connection:
            row = connection.execute(
                "SELECT key, value, updated_at FROM system_settings WHERE key = ?",
                (key.strip(),),
            ).fetchone()
        if row is None:
            return None
        return {
            "key": str(row["key"]),
            "value": str(row["value"]),
            "updated_at": str(row["updated_at"]),
        }

    def list_settings(self) -> list[dict[str, Any]]:
        with self.database.read_connection() as connection:
            rows = connection.execute(
                "SELECT key, value, updated_at FROM system_settings ORDER BY key ASC"
            ).fetchall()
        return [
            {
                "key": str(row["key"]),
                "value": str(row["value"]),
                "updated_at": str(row["updated_at"]),
            }
            for row in rows
        ]

    def delete_setting(self, key: str) -> bool:
        if not isinstance(key, str) or not key.strip():
            return False
        with self._lock, self.database.connection() as connection:
            cursor = connection.execute(
                "DELETE FROM system_settings WHERE key = ?",
                (key.strip(),),
            )
            deleted = cursor.rowcount > 0
            if deleted:
                self._write_audit(
                    connection,
                    "setting_deleted",
                    "system_setting",
                    key.strip(),
                    {},
                )
            return deleted

    # ------------------------------------------------------------------ #
    # Audit metadata
    # ------------------------------------------------------------------ #
    _SENSITIVE_AUDIT_KEYS = frozenset(
        {
            "password",
            "passwd",
            "secret",
            "token",
            "access_token",
            "refresh_token",
            "api_key",
            "apikey",
            "authorization",
            "auth",
            "cookie",
            "session",
            "session_id",
            "private_key",
            "client_secret",
            "credential",
            "credentials",
        }
    )

    @staticmethod
    def _last_audit_hash(connection: sqlite3.Connection) -> str:
        row = connection.execute(
            "SELECT details_json FROM audit_metadata ORDER BY audit_id DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return "0" * 64
        try:
            details = json.loads(str(row["details_json"]))
        except (TypeError, ValueError):
            return ""
        if not isinstance(details, dict):
            return ""
        return str(details.get("_hash", "") or "")

    @staticmethod
    def _canonical_audit_json(value: Any) -> str:
        return json.dumps(
            value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )

    @staticmethod
    def _sanitize_audit_details(details: Mapping[str, Any]) -> dict[str, Any]:
        cleaned: dict[str, Any] = {}
        for key, value in dict(details).items():
            if not isinstance(key, str) or not key.strip():
                raise MetadataValidationError("Audit detail keys must be non-empty strings.")
            lowered = key.strip().lower()
            if lowered in DatabaseEventStore._SENSITIVE_AUDIT_KEYS or lowered.startswith("raw_"):
                raise MetadataValidationError(
                    f"Audit detail key {key!r} is sensitive and must not be logged."
                )
            if isinstance(value, str) and value.strip().lower().startswith("data:"):
                raise MetadataValidationError("Audit details must not contain data URIs.")
            if isinstance(value, (bytes, bytearray, memoryview)):
                raise MetadataValidationError("Audit details must not contain binary data.")
            cleaned[key.strip()] = value
        cleaned.pop("_hash", None)
        cleaned.pop("_previous_hash", None)
        return cleaned

    @staticmethod
    def _compute_audit_hash(
        timestamp: str,
        action: str,
        entity_type: str,
        entity_id: str,
        details: Mapping[str, Any],
        previous_hash: str,
    ) -> str:
        payload = {
            "timestamp": timestamp,
            "action": action,
            "entity_type": entity_type,
            "entity_id": entity_id,
            "details": DatabaseEventStore._sanitize_audit_details(details),
            "previous_hash": previous_hash,
        }
        return hashlib.sha256(
            DatabaseEventStore._canonical_audit_json(payload).encode("utf-8")
        ).hexdigest()

    @staticmethod
    def _write_audit(
        connection: sqlite3.Connection,
        action: str,
        entity_type: str,
        entity_id: str,
        details: Mapping[str, Any],
        status: str = "success",
    ) -> None:
        timestamp = utc_now_iso()
        safe_details = DatabaseEventStore._sanitize_audit_details(details)
        safe_details.setdefault("status", status)
        previous_hash = DatabaseEventStore._last_audit_hash(connection)
        record_hash = DatabaseEventStore._compute_audit_hash(
            timestamp, action, entity_type, entity_id, safe_details, previous_hash
        )
        safe_details["_previous_hash"] = previous_hash
        safe_details["_hash"] = record_hash
        connection.execute(
            "INSERT INTO audit_metadata "
            "(action, entity_type, entity_id, timestamp, details_json) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                str(action),
                str(entity_type),
                str(entity_id),
                timestamp,
                _dump_json(safe_details, "audit details"),
            ),
        )

    def record_audit(
        self,
        action: str,
        entity_type: str,
        entity_id: str,
        details: Optional[Mapping[str, Any]] = None,
    ) -> int:
        if not isinstance(action, str) or not action.strip():
            raise MetadataValidationError("Audit action must be a non-empty string.")
        if not isinstance(entity_type, str) or not entity_type.strip():
            raise MetadataValidationError("Audit entity_type must be a non-empty string.")
        if not isinstance(entity_id, str) or not entity_id.strip():
            raise MetadataValidationError("Audit entity_id must be a non-empty string.")
        payload = dict(details or {})
        for key in payload:
            lowered = str(key).strip().lower()
            if lowered in self._SENSITIVE_AUDIT_KEYS or lowered.startswith("raw_"):
                raise MetadataValidationError(
                    f"Audit detail key {key!r} is sensitive and must not be logged."
                )
        payload = self._sanitize_audit_details(payload)
        validate_event_payload(payload)
        with self._lock, self.database.connection() as connection:
            timestamp = utc_now_iso()
            payload.setdefault("status", "success")
            previous_hash = self._last_audit_hash(connection)
            record_hash = self._compute_audit_hash(
                timestamp,
                action.strip(),
                entity_type.strip(),
                entity_id.strip(),
                payload,
                previous_hash,
            )
            payload["_previous_hash"] = previous_hash
            payload["_hash"] = record_hash
            cursor = connection.execute(
                "INSERT INTO audit_metadata "
                "(action, entity_type, entity_id, timestamp, details_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    action.strip(),
                    entity_type.strip(),
                    entity_id.strip(),
                    timestamp,
                    _dump_json(payload, "audit details"),
                ),
            )
            return int(cursor.lastrowid)

    def list_audit(
        self,
        entity_type: Optional[str] = None,
        entity_id: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if entity_type is not None:
            clauses.append("entity_type = ?")
            params.append(str(entity_type))
        if entity_id is not None:
            clauses.append("entity_id = ?")
            params.append(str(entity_id))
        query = (
            "SELECT audit_id, action, entity_type, entity_id, timestamp, details_json "
            "FROM audit_metadata"
        )
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY audit_id ASC"
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
                raise MetadataValidationError("limit must be a non-negative integer.")
            query += " LIMIT ?"
            params.append(limit)
        with self.database.read_connection() as connection:
            rows = connection.execute(query, params).fetchall()
        return [
            {
                "audit_id": int(row["audit_id"]),
                "action": str(row["action"]),
                "entity_type": str(row["entity_type"]),
                "entity_id": str(row["entity_id"]),
                "timestamp": str(row["timestamp"]),
                "details": _load_json(row["details_json"], "audit details"),
            }
            for row in rows
        ]

    # ------------------------------------------------------------------ #
    # Maintenance
    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        """Delete events, risk assessments and audit rows. Keep settings."""
        with self._lock, self.database.connection() as connection:
            connection.execute("DELETE FROM risk_assessments")
            connection.execute("DELETE FROM events")
            connection.execute("DELETE FROM audit_metadata")
            self.risk_engine.reset()
