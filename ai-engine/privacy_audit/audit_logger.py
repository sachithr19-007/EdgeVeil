"""Tamper-evident audit logging for EdgeVeil Module 10.

The logger writes to the Module 8 SQLite ``audit_metadata`` table. Each record
gets a SHA-256 hash and the previous record's hash, so changes, deletions or
reordering break verification.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional

from database import DatabaseEventStore
from privacy_audit.audit_models import (
    AuditRecord,
    AuditVerificationResult,
    SENSITIVE_KEYS,
    from_storage,
    sanitize_audit_metadata,
    utc_now_iso,
    verify_chain,
)


class PrivacyAuditError(Exception):
    """Base error for privacy audit logging."""


class SensitiveDataError(PrivacyAuditError):
    """Raised when a caller tries to log sensitive data."""


class AuditLogger:
    """Write and verify tamper-evident audit records."""

    def __init__(
        self,
        store: Optional[DatabaseEventStore] = None,
        db_path: Optional[str | Path] = None,
    ) -> None:
        if store is not None:
            self.store = store
        elif db_path is not None:
            self.store = DatabaseEventStore(db_path=db_path)
        else:
            self.store = DatabaseEventStore()
        # Keep the same method name as the store for API/MQTT callers.
        self.record_audit = self.record

    # ------------------------------------------------------------------ #
    # Core
    # ------------------------------------------------------------------ #
    def record(
        self,
        action: str,
        entity_type: str,
        entity_id: str,
        status: str = "success",
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> int:
        if not isinstance(action, str) or not action.strip():
            raise PrivacyAuditError("action must be a non-empty string.")
        if not isinstance(entity_type, str) or not entity_type.strip():
            raise PrivacyAuditError("entity_type must be a non-empty string.")
        if not isinstance(entity_id, str) or not entity_id.strip():
            raise PrivacyAuditError("entity_id must be a non-empty string.")
        if not isinstance(status, str) or not status.strip():
            raise PrivacyAuditError("status must be a non-empty string.")
        clean_metadata = sanitize_audit_metadata(metadata)
        payload = {"status": status, **clean_metadata}
        try:
            return self.store.record_audit(
                action.strip(),
                entity_type.strip(),
                entity_id.strip(),
                payload,
            )
        except Exception as exc:
            raise PrivacyAuditError(f"Could not write audit record: {exc}") from exc

    def list_records(
        self,
        entity_type: Optional[str] = None,
        entity_id: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> list[AuditRecord]:
        rows = self.store.list_audit(
            entity_type=entity_type,
            entity_id=entity_id,
            limit=limit,
        )
        return [from_storage(row) for row in rows]

    def verify(self) -> AuditVerificationResult:
        rows = self.store.list_audit()
        records = [from_storage(row) for row in rows]
        return verify_chain(records)

    # ------------------------------------------------------------------ #
    # Convenience loggers
    # ------------------------------------------------------------------ #
    def log_face_masking(
        self,
        masked_image_path: Optional[str | Path] = None,
        faces_detected: int = 0,
        privacy_status: str = "unknown",
        masking_method: str = "solid",
    ) -> int:
        entity_id = "masked_image"
        if masked_image_path is not None:
            entity_id = Path(masked_image_path).name or entity_id
        return self.record(
            "face_masked",
            "privacy",
            entity_id,
            status="success",
            metadata={
                "faces_detected": int(faces_detected),
                "privacy_status": str(privacy_status),
                "masking_method": str(masking_method),
            },
        )

    def log_privacy_verification(
        self,
        verification: Optional[Mapping[str, Any]] = None,
    ) -> int:
        data = dict(verification or {})
        safe = {
            key: value
            for key, value in data.items()
            if key in {
                "privacy_status",
                "faces_detected",
                "regions_checked",
                "regions_masked",
                "residual_faces",
                "masking_method",
                "image_width",
                "image_height",
            }
        }
        return self.record(
            "privacy_verified",
            "privacy",
            "masked_image",
            status="success",
            metadata=safe,
        )

    def log_event_created(
        self,
        event_id: str,
        event_type: str,
        risk_category: str,
        assessment_id: str = "",
    ) -> int:
        metadata = {
            "event_type": str(event_type),
            "risk_category": str(risk_category),
        }
        if assessment_id:
            metadata["assessment_id"] = str(assessment_id)
        return self.record(
            "event_created",
            "event",
            str(event_id),
            status="success",
            metadata=metadata,
        )

    def log_event_deleted(self, event_id: str) -> int:
        return self.record(
            "event_deleted",
            "event",
            str(event_id),
            status="success",
            metadata={},
        )

    def log_risk_assessment(
        self,
        assessment_id: str,
        event_id: str,
        risk_category: str,
        risk_score: float,
    ) -> int:
        return self.record(
            "risk_assessed",
            "risk_assessment",
            str(assessment_id),
            status="success",
            metadata={
                "event_id": str(event_id),
                "risk_category": str(risk_category),
                "risk_score": float(risk_score),
            },
        )

    def log_api_access(
        self,
        method: str,
        path: str,
        status_code: int,
    ) -> int:
        return self.record(
            "api_access",
            "api",
            str(path),
            status="success" if int(status_code) < 400 else "error",
            metadata={
                "method": str(method).upper(),
                "status_code": int(status_code),
            },
        )

    def log_api_error(
        self,
        method: str,
        path: str,
        status_code: int,
        error_code: str = "",
    ) -> int:
        metadata = {
            "method": str(method).upper(),
            "status_code": int(status_code),
        }
        if error_code:
            metadata["error_code"] = str(error_code)
        return self.record(
            "api_error",
            "api",
            str(path),
            status="error",
            metadata=metadata,
        )

    def log_mqtt_publish(
        self,
        topic: str,
        message_type: str,
        status: str = "success",
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> int:
        payload = {"message_type": str(message_type)}
        if metadata:
            payload.update(sanitize_audit_metadata(metadata))
        return self.record(
            "mqtt_published",
            "mqtt",
            str(topic),
            status=status,
            metadata=payload,
        )

    def log_mqtt_receive(
        self,
        topic: str,
        message_type: str,
        status: str = "success",
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> int:
        payload = {"message_type": str(message_type)}
        if metadata:
            payload.update(sanitize_audit_metadata(metadata))
        return self.record(
            "mqtt_received",
            "mqtt",
            str(topic),
            status=status,
            metadata=payload,
        )

    def log_config_change(
        self,
        key: str,
        status: str = "updated",
    ) -> int:
        return self.record(
            "config_changed",
            "config",
            str(key),
            status=status,
            metadata={},
        )