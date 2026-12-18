"""Shared helpers for EdgeVeil Module 6 risk scoring.

Pure standard-library code: time parsing, night-window checks, deterministic
assessment IDs, safe number handling and JSON output. Risk scoring never reads,
stores or writes camera frames.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, time, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any, Mapping, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
class RiskScoringError(Exception):
    """Base error for the risk scoring module."""


class RiskValidationError(RiskScoringError, ValueError):
    """An event, assessment or configuration value is not valid."""


RISK_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "PACKAGE_DELIVERED",
        "PACKAGE_REMOVED",
        "NIGHT_TIME_PRESENCE",
        "DOORSTEP_LOITERING",
        "NORMAL_VISITOR",
        "UNKNOWN_ACTIVITY",
    }
)


# --------------------------------------------------------------------------- #
# Number helpers
# --------------------------------------------------------------------------- #
def finite_number(value: Any, field_name: str) -> float:
    """Return a finite float. Reject booleans, strings and NaN/infinity."""
    if isinstance(value, bool):
        raise RiskValidationError(f"{field_name} must be a number, not a bool.")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise RiskValidationError(f"{field_name} must be a number, got {value!r}.") from exc
    if not math.isfinite(number):
        raise RiskValidationError(f"{field_name} must be finite, got {value!r}.")
    return number


def clamp_score(value: float, minimum: float = 0.0, maximum: float = 100.0) -> float:
    """Keep a score inside the closed range [minimum, maximum]."""
    return max(float(minimum), min(float(maximum), float(value)))


def round_half_up(value: float) -> int:
    """Round to the nearest integer, with halves away from zero.

    Python's built-in ``round`` uses banker's rounding. A documented half-up
    rule is easier to predict and test.
    """
    number = float(value)
    if number >= 0:
        return int(math.floor(number + 0.5))
    return int(math.ceil(number - 0.5))


def clean_number(value: float) -> int | float:
    """JSON-friendly number: integral floats become ints, others keep 4 decimals."""
    number = round(float(value), 4)
    if number.is_integer():
        return int(number)
    return number


# --------------------------------------------------------------------------- #
# Time helpers
# --------------------------------------------------------------------------- #
def ensure_aware(moment: datetime) -> datetime:
    """Return a timezone-aware datetime. A naive value is taken as UTC."""
    if not isinstance(moment, datetime):
        raise RiskValidationError(f"Expected a datetime, got {type(moment).__name__}.")
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment


def parse_risk_timestamp(value: Any, field_name: str = "timestamp") -> datetime:
    """Read an ISO 8601 timestamp into a timezone-aware datetime."""
    if isinstance(value, datetime):
        return ensure_aware(value)
    if not isinstance(value, str) or not value.strip():
        raise RiskValidationError(
            f"{field_name} must be an ISO 8601 string, got {value!r}."
        )
    raw = value.strip()
    if raw.endswith(("Z", "z")):
        raw = raw[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise RiskValidationError(
            f"Invalid ISO 8601 {field_name}: {value!r}."
        ) from exc
    return ensure_aware(parsed)


def format_risk_timestamp(moment: datetime) -> str:
    """ISO 8601 UTC string with milliseconds."""
    return ensure_aware(moment).astimezone(timezone.utc).isoformat(timespec="milliseconds")


def parse_hhmm(value: Any, field_name: str = "time") -> time:
    """Parse ``HH:MM`` or ``HH:MM:SS`` into a ``datetime.time``."""
    if isinstance(value, time):
        return value
    if not isinstance(value, str) or not value.strip():
        raise RiskValidationError(
            f"{field_name} must be a time like 22:00, got {value!r}."
        )
    text = value.strip()
    parts = text.split(":")
    if len(parts) not in (2, 3) or not all(part.isdigit() for part in parts):
        raise RiskValidationError(
            f"{field_name} must be a time like 22:00, got {value!r}."
        )
    numbers = [int(part) for part in parts]
    if len(numbers) == 2:
        numbers.append(0)
    hour, minute, second = numbers
    try:
        return time(hour=hour, minute=minute, second=second)
    except ValueError as exc:
        raise RiskValidationError(
            f"{field_name} is not a valid clock time: {value!r}."
        ) from exc


_OFFSET_PATTERN = re.compile(r"^([+-])(\d{2}):?(\d{2})$")


def resolve_timezone(name: Any) -> tzinfo:
    """Resolve ``UTC``, a fixed offset like ``+02:00`` or an IANA zone name."""
    if isinstance(name, tzinfo):
        return name
    if not isinstance(name, str) or not name.strip():
        raise RiskValidationError(
            f"timezone must be a name like 'UTC' or 'Europe/London', got {name!r}."
        )
    text = name.strip()
    if text.upper() in {"UTC", "Z", "GMT"}:
        return timezone.utc
    match = _OFFSET_PATTERN.match(text)
    if match:
        sign, hours_text, minutes_text = match.groups()
        hours, minutes = int(hours_text), int(minutes_text)
        if hours > 23 or minutes > 59:
            raise RiskValidationError(f"Invalid timezone offset {name!r}.")
        delta = timedelta(hours=hours, minutes=minutes)
        if sign == "-":
            delta = -delta
        return timezone(delta)
    try:
        return ZoneInfo(text)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise RiskValidationError(
            f"Unknown timezone {name!r}. Use 'UTC', a fixed offset like '+02:00', "
            "or an IANA zone name installed in this Python."
        ) from exc


def night_window_contains(
    moment: datetime,
    night_start: Any,
    night_end: Any,
    timezone_name: Any,
) -> bool:
    """True when the local clock time falls in the night window.

    Start is inclusive, end is exclusive. A window that crosses midnight is
    supported.
    """
    start = parse_hhmm(night_start, "night_start")
    end = parse_hhmm(night_end, "night_end")
    if start == end:
        raise RiskValidationError("night_start and night_end must differ.")
    current = (
        ensure_aware(moment)
        .astimezone(resolve_timezone(timezone_name))
        .timetz()
        .replace(tzinfo=None)
    )
    if start < end:
        return start <= current < end
    return current >= start or current < end


def describe_night_window(
    night_start: Any, night_end: Any, timezone_name: Any
) -> str:
    """Short text such as ``22:00-06:00 UTC``."""
    start = parse_hhmm(night_start, "night_start")
    end = parse_hhmm(night_end, "night_end")
    tz = resolve_timezone(timezone_name)
    tz_name = getattr(tz, "key", None) or timezone_name
    return f"{start.strftime('%H:%M')}-{end.strftime('%H:%M')} {tz_name}"


def utc_now() -> datetime:
    """Current UTC time with timezone."""
    return datetime.now(timezone.utc)


# --------------------------------------------------------------------------- #
# Identity and output
# --------------------------------------------------------------------------- #
def make_assessment_id(
    event_id: str,
    policy_version: str,
    assessment_timestamp: str,
    risk_score: Any = "",
) -> str:
    """Deterministic assessment ID from the event, policy and timestamp."""
    parts = (
        str(event_id),
        str(policy_version),
        str(assessment_timestamp),
        str(risk_score),
    )
    digest = hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"risk_{digest}"


def write_risk_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Write UTF-8 JSON, creating the parent folder. Returns the resolved path."""
    target = Path(path).expanduser()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
    except OSError as exc:
        raise RiskScoringError(f"Could not write risk report {target}: {exc}") from exc
    return target.resolve()
