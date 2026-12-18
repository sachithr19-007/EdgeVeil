"""Audit record models and helpers for EdgeVeil Module 10.

Audit records are stored in the Module 8 ``audit_metadata`` table. Each record
carries a SHA-256 hash of its content and the previous record's hash, so the
history is tamper-evident.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Optional, Sequence

GENESIS_HASH = "0" * 64

SENSITIVE_KEYS: frozenset[str] = frozenset(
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
        "set_cookie",
        "session",
        "session_id",
        "private_key",
        "client_secret",
        "credential",
        "credentials",
        "raw_frame",
        "raw_frames",
        "raw_image",
        "raw_video",
        "frame",
        "frames",
        "image",
        "image_path",
        "video_path",
        "pixels",
        "base64",
    }
)

HASH_FIELDS: frozenset[str] = frozenset({"_hash", "_previous_hash"})


def utc_now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def sanitize_audit_metadata(metadata: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    """Remove secret and raw-media keys and reject unsafe values."""
    if metadata is None:
        return {}
    if not isinstance(metadata, Mapping):
        raise ValueError("Audit metadata must be a JSON object.")
    cleaned: dict[str, Any] = {}
    for key, value in metadata.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Audit metadata keys must be non-empty strings.")
        lowered = key.strip().lower()
        if lowered in SENSITIVE_KEYS or lowered.startswith("raw_"):
            raise ValueError(
                f"Audit metadata key {key!r} is sensitive and must not be logged."
            )
        if isinstance(value, str) and value.strip().lower().startswith("data:"):
            raise ValueError("Audit metadata must not contain data URIs.")
        if isinstance(value, (bytes, bytearray, memoryview)):
            raise ValueError("Audit metadata must not contain binary data.")
        # Recurse for mappings and sequences.
        if isinstance(value, Mapping):
            cleaned[key.strip()] = sanitize_audit_metadata(value)
        elif isinstance(value, (list, tuple)):
            cleaned[key.strip()] = [
                sanitize_audit_metadata(item) if isinstance(item, Mapping) else item
                for item in value
            ]
        else:
            cleaned[key.strip()] = value
    # Never allow caller-supplied hash fields to override computed ones.
    for field_name in HASH_FIELDS:
        cleaned.pop(field_name, None)
    return cleaned


def compute_record_hash(
    timestamp: str,
    action: str,
    entity_type: str,
    entity_id: str,
    details: Mapping[str, Any],
    previous_hash: str,
) -> str:
    """SHA-256 hash of one canonical audit record."""
    payload = {
        "timestamp": timestamp,
        "action": action,
        "entity_type": entity_type,
        "entity_id": entity_id,
        "details": sanitize_audit_metadata(details),
        "previous_hash": previous_hash,
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def record_hash_matches(
    timestamp: str,
    action: str,
    entity_type: str,
    entity_id: str,
    details: Mapping[str, Any],
    previous_hash: str,
    expected_hash: str,
) -> bool:
    actual = compute_record_hash(
        timestamp, action, entity_type, entity_id, details, previous_hash
    )
    return hashlib.compare_digest(actual, str(expected_hash))


@dataclass(frozen=True)
class AuditRecord:
    """One audit record read back from storage."""

    audit_id: int
    timestamp: str
    action: str
    entity_type: str
    entity_id: str
    status: str
    metadata: dict[str, Any] = field(default_factory=dict)
    previous_hash: str = ""
    record_hash: str = ""

    @property
    def has_hash(self) -> bool:
        return bool(self.record_hash)

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "timestamp": self.timestamp,
            "action": self.action,
            "entity_type": self.entity_type,
            "entity_id": self.entity_id,
            "status": self.status,
            "metadata": dict(self.metadata),
            "previous_hash": self.previous_hash,
            "record_hash": self.record_hash,
        }


def from_storage(row: Mapping[str, Any]) -> AuditRecord:
    details = dict(row.get("details") or {})
    record_hash = str(details.pop("_hash", "") or "")
    previous_hash = str(details.pop("_previous_hash", "") or "")
    status = str(details.pop("status", "success") or "success")
    return AuditRecord(
        audit_id=int(row["audit_id"]),
        timestamp=str(row["timestamp"]),
        action=str(row["action"]),
        entity_type=str(row["entity_type"]),
        entity_id=str(row["entity_id"]),
        status=status,
        metadata=details,
        previous_hash=previous_hash,
        record_hash=record_hash,
    )


@dataclass(frozen=True)
class AuditVerificationResult:
    """Result of verifying one audit chain."""

    ok: bool
    records_checked: int
    first_bad_audit_id: Optional[int] = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": bool(self.ok),
            "records_checked": int(self.records_checked),
            "first_bad_audit_id": self.first_bad_audit_id,
            "reason": self.reason,
        }


def verify_chain(records: Sequence[AuditRecord]) -> AuditVerificationResult:
    """Verify hashes and linkage of an ordered audit chain."""
    previous = GENESIS_HASH
    for record in records:
        if not record.has_hash:
            return AuditVerificationResult(
                ok=False,
                records_checked=0,
                first_bad_audit_id=record.audit_id,
                reason="Audit record has no hash.",
            )
        if record.previous_hash != previous:
            return AuditVerificationResult(
                ok=False,
                records_checked=0,
                first_bad_audit_id=record.audit_id,
                reason="Audit chain linkage is broken.",
            )
        if not record_hash_matches(
            record.timestamp,
            record.action,
            record.entity_type,
            record.entity_id,
            record.metadata,
            record.previous_hash,
            record.record_hash,
        ):
            return AuditVerificationResult(
                ok=False,
                records_checked=0,
                first_bad_audit_id=record.audit_id,
                reason="Audit record hash does not match.",
            )
        previous = record.record_hash
    return AuditVerificationResult(
        ok=True,
        records_checked=len(records),
        reason="Audit chain verified." if records else "Empty audit chain.",
    )