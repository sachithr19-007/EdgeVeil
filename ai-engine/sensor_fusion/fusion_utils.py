"""Small helpers for EdgeVeil Module 4: wire format, JSON files, camera hand-off.

The wire format is one JSON object per line, sent by the ESP32::

    {"pir": true, "mmwave": false, "timestamp": "2026-12-14T18:30:00Z"}

``timestamp`` is optional. Without it the receive time is used. One message
carries both sensor values, so the two readings share one timestamp and can be
compared directly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from sensor_fusion.sensor_models import (
    FusionDecision,
    SensorError,
    SensorErrorCode,
    SensorMessageError,
    SensorReading,
    SensorType,
    ensure_aware,
    format_timestamp,
    parse_timestamp,
)

# Accepted key aliases. The firmware may use any of them.
_PIR_KEYS = ("pir", "pir_active", "motion")
_MMWAVE_KEYS = ("mmwave", "mm_wave", "radar", "presence")


@dataclass(frozen=True, slots=True)
class ParsedMessage:
    """One decoded ESP32 line, before the processor sees it."""

    readings: tuple[SensorReading, ...]
    timestamp: datetime
    raw: Mapping[str, Any]
    error: Optional[SensorError] = None

    @property
    def ok(self) -> bool:
        return self.error is None


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise SensorMessageError(f"Value must be true or false, got {value!r}.")


def _first_present(payload: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in payload:
            return payload[key]
    return None


def parse_sensor_message(
    line: str | bytes,
    now: Optional[datetime] = None,
    default_confidence: Optional[float] = None,
) -> ParsedMessage:
    """Decode one JSON-line message into one reading per sensor.

    A message must contain at least one known sensor key. An absent sensor key
    produces no reading for that sensor, so the engine keeps its last state.

    Raises:
        SensorMessageError: the line is not a JSON object, a sensor value has the
            wrong type, or no sensor key is present.
    """
    if isinstance(line, bytes):
        try:
            text = line.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SensorMessageError("Message is not valid UTF-8.") from exc
    else:
        text = str(line)
    text = text.strip()
    if not text:
        raise SensorMessageError("Empty message.")

    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SensorMessageError(f"Invalid JSON: {exc.msg} at position {exc.pos}.") from exc
    if not isinstance(payload, dict):
        raise SensorMessageError(f"Expected a JSON object, got {type(payload).__name__}.")

    received = ensure_aware(now or datetime.now(timezone.utc))
    raw_timestamp = payload.get("timestamp", payload.get("ts"))
    timestamp = parse_timestamp(raw_timestamp) if raw_timestamp is not None else received

    message_confidence = payload.get("confidence", default_confidence)
    readings: list[SensorReading] = []
    pairs = (
        (SensorType.PIR, _PIR_KEYS, "pir_confidence"),
        (SensorType.MMWAVE, _MMWAVE_KEYS, "mmwave_confidence"),
    )
    for sensor, keys, confidence_key in pairs:
        value = _first_present(payload, keys)
        if value is None:
            continue
        active = _coerce_bool(value)
        confidence = payload.get(confidence_key, message_confidence)
        readings.append(
            SensorReading(
                sensor=sensor,
                active=active,
                timestamp=timestamp,
                confidence=None if confidence is None else float(confidence),
                received_at=received,
            )
        )

    if not readings:
        raise SensorMessageError(
            "Message has no sensor value. Expected 'pir' and/or 'mmwave'."
        )
    return ParsedMessage(readings=tuple(readings), timestamp=timestamp, raw=payload)


def build_sensor_message(
    pir: Optional[bool] = None,
    mmwave: Optional[bool] = None,
    timestamp: Optional[datetime | str] = None,
    confidence: Optional[float] = None,
) -> str:
    """Build one protocol line. Used by the simulator and by firmware tests."""
    payload: dict[str, Any] = {}
    if pir is not None:
        payload["pir"] = bool(pir)
    if mmwave is not None:
        payload["mmwave"] = bool(mmwave)
    if timestamp is not None:
        payload["timestamp"] = (
            format_timestamp(timestamp) if isinstance(timestamp, datetime) else str(timestamp)
        )
    if confidence is not None:
        payload["confidence"] = float(confidence)
    return json.dumps(payload, separators=(",", ":"))


def invalid_message_error(line: str | bytes, reason: str) -> SensorError:
    """Error record for one bad line, with a short excerpt and no payload dump."""
    if isinstance(line, bytes):
        excerpt = line[:60].decode("utf-8", errors="replace")
    else:
        excerpt = str(line)[:60]
    return SensorError(
        code=SensorErrorCode.INVALID_MESSAGE.value,
        message=f"{reason} Message: {excerpt!r}",
        sensor=None,
        timestamp=format_timestamp(datetime.now(timezone.utc)),
    )


# --------------------------------------------------------------------------- #
# Camera hand-off
# --------------------------------------------------------------------------- #
def apply_fusion_decision(decision: FusionDecision, controller: Any) -> Any:
    """Wake or sleep the camera for one decision.

    Args:
        decision: Result from the fusion engine.
        controller: Any object with ``wake_camera`` and ``sleep_camera``.

    Returns:
        The ``CameraEvent`` from the controller, or None when the camera does
        not change state.
    """
    if decision.action == "wake":
        return controller.wake_camera(decision.reason, decision.timestamp)
    if decision.action == "sleep":
        return controller.sleep_camera(decision.reason, decision.timestamp)
    return None


# --------------------------------------------------------------------------- #
# Files
# --------------------------------------------------------------------------- #
def write_json_file(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Write UTF-8 JSON and make the parent folder. Returns the path."""
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return target.resolve()
