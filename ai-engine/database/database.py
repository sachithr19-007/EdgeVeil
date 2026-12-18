"""SQLite connection and schema management for EdgeVeil Module 8.

One short-lived connection is opened per operation. This keeps the code simple,
works well on a Raspberry Pi 4B and releases the database file after each call.
SQLite is part of the Python standard library, so no extra package is needed.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

from config import DatabaseConfig
from database.errors import DatabaseError
from database.schema import EXPECTED_TABLES, SCHEMA_STATEMENTS


def utc_now_iso() -> str:
    """Current UTC time as an ISO 8601 string with a trailing Z."""
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


class Database:
    """Create the SQLite file, schema and safe connections."""

    def __init__(self, config: Optional[DatabaseConfig] = None) -> None:
        self.config = config or DatabaseConfig.from_env()
        self.path: Path = Path(self.config.database_path)
        self.initialize()

    @property
    def timeout_seconds(self) -> float:
        return float(self.config.busy_timeout_ms) / 1000.0

    def _connect(self) -> sqlite3.Connection:
        try:
            connection = sqlite3.connect(
                str(self.path),
                timeout=self.timeout_seconds,
                isolation_level=None,
            )
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute(f"PRAGMA busy_timeout = {int(self.config.busy_timeout_ms)}")
            return connection
        except (sqlite3.Error, OSError) as exc:
            raise DatabaseError(f"Could not open database {self.path}: {exc}") from exc

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a connection inside a transaction. Rollback on error."""
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.execute("COMMIT")
        except DatabaseError:
            try:
                connection.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        except sqlite3.Error as exc:
            try:
                connection.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise DatabaseError(f"Database operation failed: {exc}") from exc
        except Exception:
            try:
                connection.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            connection.close()

    @contextmanager
    def read_connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a read-only connection with no transaction."""
        connection = self._connect()
        try:
            connection.execute("PRAGMA query_only = ON")
            yield connection
        except sqlite3.Error as exc:
            raise DatabaseError(f"Database read failed: {exc}") from exc
        finally:
            connection.close()

    def initialize(self) -> None:
        """Create the parent folder and tables when missing. Safe to repeat."""
        parent = self.path.parent
        try:
            if str(parent) not in ("", "."):
                parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise DatabaseError(
                f"Could not create database folder {parent}: {exc}"
            ) from exc

        connection = None
        try:
            connection = self._connect()
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute("BEGIN IMMEDIATE")
            for statement in SCHEMA_STATEMENTS:
                connection.execute(statement)
            connection.execute(f"PRAGMA user_version = 1")
            connection.execute("COMMIT")
        except sqlite3.Error as exc:
            if connection is not None:
                try:
                    connection.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
            raise DatabaseError(f"Could not initialize database {self.path}: {exc}") from exc
        finally:
            if connection is not None:
                connection.close()

    def table_names(self) -> list[str]:
        with self.read_connection() as connection:
            rows = connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
            ).fetchall()
        return [str(row["name"]) for row in rows]

    def has_expected_tables(self) -> bool:
        names = set(self.table_names())
        return all(name in names for name in EXPECTED_TABLES)
