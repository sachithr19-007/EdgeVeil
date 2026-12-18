"""Shared helpers for EdgeVeil Module 5 event classification.

This file holds pure standard-library helpers: errors, timezone-aware timestamp
parsing, night-window checks, zone geometry, deterministic event IDs, a metadata
privacy check and JSON output. It imports nothing from Modules 1-4, so the event
engine stays independent of detector, privacy, tracking and serial code.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, time, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
class EventClassificationError(Exception):
    """Base error for the event classification module."""


class EventValidationError(EventClassificationError, ValueError):
    """An input record, timestamp or configuration value is not valid."""


# --------------------------------------------------------------------------- #
# Time helpers
# --------------------------------------------------------------------------- #
def ensure_aware(moment: datetime) -> datetime:
    """Return a timezone-aware datetime. A naive value is taken as UTC."""
    if not isinstance(moment, datetime):
        raise EventValidationError(
            f"Expected a datetime, got {type(moment).__name__}."
        )
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment


def parse_event_timestamp(value: Any, field_name: str = "timestamp") -> datetime:
    """Read an ISO 8601 timestamp into a timezone-aware datetime.

    ``Z`` is accepted. A timestamp without a timezone is taken as UTC, the same
    convention Modules 1-4 use. Raises ``EventValidationError`` for anything
    else, so an invalid timestamp never creates an event.
    """
    if isinstance(value, datetime):
        return ensure_aware(value)
    if not isinstance(value, str) or not value.strip():
        raise EventValidationError(
            f"{field_name} must be an ISO 8601 string, got {value!r}."
        )
    raw = value.strip()
    if raw.endswith(("Z", "z")):
        raw = raw[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise EventValidationError(
            f"Invalid ISO 8601 {field_name}: {value!r}."
        ) from exc
    return ensure_aware(parsed)


def format_event_timestamp(moment: datetime) -> str:
    """ISO 8601 UTC string with milliseconds, for example ``...T23:30:00.000+00:00``."""
    return ensure_aware(moment).astimezone(timezone.utc).isoformat(timespec="milliseconds")


def parse_hhmm(value: Any, field_name: str = "time") -> time:
    """Parse ``HH:MM`` or ``HH:MM:SS`` into a ``datetime.time``."""
    if isinstance(value, time):
        return value
    if not isinstance(value, str) or not value.strip():
        raise EventValidationError(
            f"{field_name} must be a time like 22:00, got {value!r}."
        )
    text = value.strip()
    parts = text.split(":")
    if len(parts) not in (2, 3) or not all(part.isdigit() for part in parts):
        raise EventValidationError(
            f"{field_name} must be a time like 22:00, got {value!r}."
        )
    numbers = [int(part) for part in parts]
    if len(numbers) == 2:
        numbers.append(0)
    hour, minute, second = numbers
    try:
        return time(hour=hour, minute=minute, second=second)
    except ValueError as exc:
        raise EventValidationError(
            f"{field_name} is not a valid clock time: {value!r}."
        ) from exc


_OFFSET_PATTERN = re.compile(r"^([+-])(\d{2}):?(\d{2})$")


def resolve_timezone(name: Any) -> tzinfo:
    """Resolve a timezone name: ``UTC``, a fixed offset like ``+02:00`` or an IANA name."""
    if isinstance(name, tzinfo):
        return name
    if not isinstance(name, str) or not name.strip():
        raise EventValidationError(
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
            raise EventValidationError(f"Invalid timezone offset {name!r}.")
        delta = timedelta(hours=hours, minutes=minutes)
        if sign == "-":
            delta = -delta
        return timezone(delta)
    try:
        return ZoneInfo(text)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise EventValidationError(
            f"Unknown timezone {name!r}. Use 'UTC', a fixed offset like '+02:00', "
            f"or an IANA zone name installed in this Python."
        ) from exc


def local_clock_time(moment: datetime, timezone_name: Any) -> time:
    """Clock time of ``moment`` in the configured timezone."""
    return ensure_aware(moment).astimezone(resolve_timezone(timezone_name)).timetz().replace(
        tzinfo=None
    )


def night_window_contains(
    moment: datetime,
    night_start: Any,
    night_end: Any,
    timezone_name: Any,
) -> bool:
    """True when the local clock time falls inside the night window.

    The window includes the start time and excludes the end time. A window that
    crosses midnight (start > end), for example 22:00 to 06:00, is supported.
    """
    start = parse_hhmm(night_start, "night_start")
    end = parse_hhmm(night_end, "night_end")
    if start == end:
        raise EventValidationError("night_start and night_end must differ.")
    current = local_clock_time(moment, timezone_name)
    if start < end:
        return start <= current < end
    return current >= start or current < end


def describe_night_window(
    night_start: Any,
    night_end: Any,
    timezone_name: Any,
) -> str:
    """Short text for evidence, for example ``22:00-06:00 UTC``."""
    start = parse_hhmm(night_start, "night_start")
    end = parse_hhmm(night_end, "night_end")
    tz = resolve_timezone(timezone_name)
    tz_name = getattr(tz, "key", None) or timezone_name
    return f"{start.strftime('%H:%M')}-{end.strftime('%H:%M')} {tz_name}"


def utc_now() -> datetime:
    """Current UTC time with timezone."""
    return datetime.now(timezone.utc)


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #
def box_center(box: Sequence[float]) -> tuple[float, float]:
    """Centre of a box ``(x1, y1, x2, y2)``."""
    x1, y1, x2, y2 = box
    return (float(x1) + float(x2)) / 2.0, (float(y1) + float(y2)) / 2.0


def valid_box(box: Any) -> bool:
    """True for four finite numbers with x2 > x1 and y2 > y1."""
    if not isinstance(box, (tuple, list)) or len(box) != 4:
        return False
    try:
        values = [float(value) for value in box]
    except (TypeError, ValueError):
        return False
    if any(not math.isfinite(value) for value in values):
        return False
    return values[2] > values[0] and values[3] > values[1]


def box_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Intersection over union of two boxes. 0.0 when they do not overlap."""
    ax1, ay1, ax2, ay2 = (float(value) for value in box_a)
    bx1, by1, bx2, by2 = (float(value) for value in box_b)
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
    intersection = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return float(intersection / union) if union > 0 else 0.0


# --------------------------------------------------------------------------- #
# Privacy-safe metadata
# --------------------------------------------------------------------------- #
_FORBIDDEN_METADATA_KEYS = frozenset(
    {
        "frame",
        "frames",
        "pixels",
        "image_data",
        "video_data",
        "frame_data",
        "image_path",
        "video_path",
        "raw_image_path",
        "raw_video_path",
        "raw_frame",
        "raw_frames",
        "raw_image",
        "raw_video",
    }
)


def _check_metadata_value(value: Any, where: str) -> None:
    if value is None or isinstance(value, (bool, str)):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise EventValidationError(f"{where} must not contain NaN or infinity.")
        return
    if isinstance(value, (bytes, bytearray, memoryview)):
        raise EventValidationError(
            f"{where} contains binary data. Events carry metadata only, never frames."
        )
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise EventValidationError(f"{where} has a non-string key: {key!r}.")
            _check_metadata_key(key, where)
            _check_metadata_value(item, f"{where}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _check_metadata_value(item, f"{where}[{index}]")
        return
    raise EventValidationError(
        f"{where} contains {type(value).__name__}, which is not JSON metadata. "
        f"Events must not hold frames or pixel arrays."
    )


def _check_metadata_key(key: str, where: str) -> None:
    lowered = key.strip().lower()
    if lowered in _FORBIDDEN_METADATA_KEYS or lowered.startswith("raw_"):
        raise EventValidationError(
            f"{where} key {key!r} is not allowed. Events carry metadata only and "
            f"may reference a Module 2 masked preview only through 'masked_preview_path'."
        )


def assert_metadata_only(metadata: Mapping[str, Any], where: str = "metadata") -> None:
    """Reject raw frame, pixel or binary values inside event metadata.

    Allowed values are JSON primitives, lists and mappings. Keys such as
    ``raw_frame``, ``frame``, ``pixels``, ``image_path`` or ``raw_image_path`` are
    rejected. A masked preview from Module 2 uses ``masked_preview_path``.
    """
    if not isinstance(metadata, Mapping):
        raise EventValidationError(f"{where} must be a mapping, got {type(metadata).__name__}.")
    for key, value in metadata.items():
        if not isinstance(key, str) or not key.strip():
            raise EventValidationError(f"{where} keys must be non-empty strings.")
        _check_metadata_key(key, where)
        _check_metadata_value(value, f"{where}.{key}")


def normalize_class_name(value: Any) -> str:
    """Lower-case, trimmed class name used for rule matching."""
    if not isinstance(value, str):
        raise EventValidationError(f"Class name must be a string, got {value!r}.")
    text = value.strip().lower()
    if not text:
        raise EventValidationError("Class name must not be empty.")
    return text


# --------------------------------------------------------------------------- #
# Event identity
# --------------------------------------------------------------------------- #
def make_event_id(
    event_type: str,
    start: datetime,
    end: datetime,
    identity: str = "",
    track_ids: Iterable[int] = (),
) -> str:
    """Deterministic event ID from the type, time span, identity and track IDs."""
    parts = (
        str(event_type),
        format_event_timestamp(start),
        format_event_timestamp(end),
        str(identity),
        ",".join(str(int(track_id)) for track_id in track_ids),
    )
    digest = hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"evt_{digest}"


def write_event_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Write UTF-8 JSON, creating the parent folder. Returns the resolved path."""
    target = Path(path).expanduser()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
    except OSError as exc:
        raise EventClassificationError(f"Could not write event report {target}: {exc}") from exc
    return target.resolve()
