"""EdgeVeil Module 10: privacy and tamper-evident audit logging.

The module stores audit records in the Module 8 SQLite ``audit_metadata`` table.
Each record has a SHA-256 hash and the previous record's hash. Changing,
deleting or reordering a record breaks verification.

Only metadata is logged. Raw frames, unmasked images, passwords, tokens and
other sensitive payloads are rejected.

Public interface::

    from privacy_audit import AuditLogger

    logger = AuditLogger(db_path="data/edgeveil.db")
    logger.log_event_created("evt_0001", "NIGHT_TIME_PRESENCE", "MODERATE", "risk_0001")
    result = logger.verify()
    print(result.ok, result.records_checked)
"""

from privacy_audit.audit_logger import (
    AuditLogger,
    PrivacyAuditError,
    SensitiveDataError,
)
from privacy_audit.audit_models import (
    AuditRecord,
    AuditVerificationResult,
    SENSITIVE_KEYS,
    from_storage,
    sanitize_audit_metadata,
    verify_chain,
)

__all__ = [
    "AuditLogger",
    "AuditRecord",
    "AuditVerificationResult",
    "PrivacyAuditError",
    "SENSITIVE_KEYS",
    "SensitiveDataError",
    "from_storage",
    "sanitize_audit_metadata",
    "verify_chain",
]