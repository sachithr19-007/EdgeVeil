"""SQLite schema for EdgeVeil Module 8.

All tables hold metadata only. There are no columns for image files, video
files, pixel arrays or binary blobs. The only image reference allowed is an
approved Module 2 masked preview path inside the event metadata JSON.
"""

from __future__ import annotations

SCHEMA_VERSION = 1

SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS events (
        event_id TEXT PRIMARY KEY,
        event_type TEXT NOT NULL,
        start_timestamp TEXT NOT NULL,
        end_timestamp TEXT NOT NULL,
        track_ids_json TEXT NOT NULL,
        confidence REAL NOT NULL,
        evidence_json TEXT NOT NULL,
        source_modules_json TEXT NOT NULL,
        zone_id TEXT NOT NULL,
        status TEXT NOT NULL,
        metadata_json TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_events_event_type
    ON events (event_type)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_events_start_timestamp
    ON events (start_timestamp)
    """,
    """
    CREATE TABLE IF NOT EXISTS risk_assessments (
        assessment_id TEXT PRIMARY KEY,
        event_id TEXT NOT NULL UNIQUE,
        event_type TEXT NOT NULL,
        risk_score REAL NOT NULL,
        risk_category TEXT NOT NULL,
        base_score REAL NOT NULL,
        adjustments_json TEXT NOT NULL,
        evidence_summary_json TEXT NOT NULL,
        explanation TEXT NOT NULL,
        assessment_timestamp TEXT NOT NULL,
        confidence REAL,
        insufficient_evidence INTEGER NOT NULL,
        policy_version TEXT NOT NULL,
        missing_evidence_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        FOREIGN KEY (event_id) REFERENCES events (event_id) ON DELETE CASCADE
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_risk_event_type
    ON risk_assessments (event_type)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_risk_category
    ON risk_assessments (risk_category)
    """,
    """
    CREATE TABLE IF NOT EXISTS system_settings (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS audit_metadata (
        audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
        action TEXT NOT NULL,
        entity_type TEXT NOT NULL,
        entity_id TEXT NOT NULL,
        timestamp TEXT NOT NULL,
        details_json TEXT NOT NULL DEFAULT '{}'
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_audit_entity
    ON audit_metadata (entity_type, entity_id)
    """,
)

EXPECTED_TABLES: tuple[str, ...] = (
    "events",
    "risk_assessments",
    "system_settings",
    "audit_metadata",
)
