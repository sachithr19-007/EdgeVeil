"""Request validation for the EdgeVeil backend API (Module 7).

The shared privacy checks live in ``database.validation`` so the API and the
SQLite store apply the same rules. The API accepts metadata only. Raw camera
frames, pixel arrays, binary data and raw image paths are rejected. Only
approved Module 2 masked-image references are accepted.
"""

from __future__ import annotations

from database.validation import (
    FORBIDDEN_KEYS,
    MASKED_REFERENCE_KEYS,
    MetadataValidationError,
    check_key,
    validate_event_payload,
    validate_masked_references,
)

ApiValidationError = MetadataValidationError

__all__ = [
    "ApiValidationError",
    "FORBIDDEN_KEYS",
    "MASKED_REFERENCE_KEYS",
    "check_key",
    "validate_event_payload",
    "validate_masked_references",
]
