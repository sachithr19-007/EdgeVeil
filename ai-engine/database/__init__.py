"""EdgeVeil Module 8: SQLite database management.

This package stores Module 5 event records and Module 6 risk assessments in a
local SQLite file, with system settings and audit metadata tables. SQLite is in
the Python standard library, so no new dependency is needed. The database is
lightweight and suitable for a Raspberry Pi 4B.

Only metadata is stored. Raw camera frames and unmasked images are never stored.

Public interface::

    from config import DatabaseConfig
    from database import Database, DatabaseEventStore

    store = DatabaseEventStore(db_path=DatabaseConfig.from_env().database_path)
    event, assessment = store.add_event(event_payload)

No MQTT and no dashboard are included here.
"""

from database.database import Database
from database.errors import (
    DatabaseCorruptionError,
    DatabaseError,
    DuplicateEventError,
)
from database.event_store import DatabaseEventStore
from database.schema import EXPECTED_TABLES, SCHEMA_VERSION
from database.validation import (
    MetadataValidationError,
    validate_event_payload,
)

# The Module 7 API used the name EventStore. Keep the name as an alias.
EventStore = DatabaseEventStore

__all__ = [
    "Database",
    "DatabaseCorruptionError",
    "DatabaseError",
    "DatabaseEventStore",
    "DuplicateEventError",
    "EventStore",
    "EXPECTED_TABLES",
    "MetadataValidationError",
    "SCHEMA_VERSION",
    "validate_event_payload",
]
