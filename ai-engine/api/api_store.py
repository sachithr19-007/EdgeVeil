"""Storage adapter for the EdgeVeil backend API (Module 7).

Storage moved to SQLite in Module 8. ``EventStore`` is kept as an alias of the
SQLite-backed ``DatabaseEventStore`` so existing imports keep working. The API
endpoints and response formats do not change.
"""

from __future__ import annotations

from database.errors import DatabaseError, DuplicateEventError
from database.event_store import DatabaseEventStore

EventStore = DatabaseEventStore

__all__ = [
    "DatabaseError",
    "DatabaseEventStore",
    "DuplicateEventError",
    "EventStore",
]
