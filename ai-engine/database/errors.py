"""Error types for EdgeVeil Module 8 database storage."""

from __future__ import annotations


class DatabaseError(Exception):
    """Base error for database operations."""


class DuplicateEventError(DatabaseError):
    """Raised when an event with the same event_id already exists."""


class DatabaseCorruptionError(DatabaseError):
    """Raised when a stored row cannot be decoded safely."""
