"""Data records for EdgeVeil Module 4 sensor fusion.

A reading is a small immutable record: which sensor, whether it saw activity, the
device timestamp, an optional confidence and a status. A fusion decision is also
a record, so it can be logged, tested and given to a camera controller.

This module stores no frame, image or personal data. Module 4 knows only motion
(PIR) and human presence (mmWave).

It imports nothing from ``detection``, ``privacy`` or ``tracking``, so the sensor
path stays independent of the AI path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Mapping, Optional


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
class SensorFusionError(Exception):
    """Base error for the sensor fusion module."""


class SensorMessageError(SensorFusionError, ValueError):
    """One incoming sensor message is not valid."""


# --------------------------------------------------------------------------- #
# Enumerations
# --------------------------------------------------------------------------- #
class SensorType(str, Enum):
    """The two sensors this module fuses."""

    PIR = "pir"
    MMWAVE = "mmwave"

    @classmethod
    def from_value(cls, value: Any) -> "SensorType":
        """Accept a name, an alias or an enum member."""
        if isinstance(value, cls):
            return value
        text = str(value).strip().lower()
        aliases = {
            "pir": cls.PIR,
            "motion": cls.PIR,
            "mmwave": cls.MMWAVE,
            "mm_wave": cls.MMWAVE,
            "radar": cls.MMWAVE,
            "presence": cls.MMWAVE,
        }
        try:
            return aliases[text]
        except KeyError:
            raise ValueError(
                f"Unknown sensor type {value!r}. Use 'pir' or 'mmwave'."
            ) from None


class SensorState(str, Enum):
    """What a sensor says right now.

    ``UNKNOWN`` is not a negative reading. A missing, disconnected, timed-out or
    stale sensor is ``UNKNOWN``, never ``INACTIVE``.
    """

    ACTIVE = "active"
    INACTIVE = "inactive"
    UNKNOWN = "unknown"

    @classmethod
    def from_value(cls, value: Any) -> "SensorState":
        if isinstance(value, cls):
            return value
        text = str(value).strip().lower()
        aliases = {"active": cls.ACTIVE, "on": cls.ACTIVE, "true": cls.ACTIVE,
                   "inactive": cls.INACTIVE, "off": cls.INACTIVE, "false": cls.INACTIVE,
                   "unknown": cls.UNKNOWN}
        try:
            return aliases[text]
        except KeyError:
            raise ValueError(f"Unknown sensor state {value!r}.") from None


class FusionMode(str, Enum):
    """How the two sensors must agree before the camera wakes."""

    STRICT = "strict"
    STANDARD = "standard"
    SENSITIVE = "sensitive"

    @classmethod
    def from_value(cls, value: Any) -> "FusionMode":
        if isinstance(value, cls):
            return value
        text = str(value).strip().lower()
        try:
            return cls(text)
        except ValueError:
            modes = ", ".join(mode.value for mode in cls)
            raise ValueError(f"Unknown fusion mode {value!r}. Use one of: {modes}.") from None


class SensorStatus(str, Enum):
    """Health of one sensor at a point in time."""

    OK = "ok"
    STALE = "stale"
    TIMEOUT = "timeout"
    UNAVAILABLE = "unavailable"
    DISCONNECTED = "disconnected"
    INVALID = "invalid"


class SensorErrorCode(str, Enum):
    """Reason an input was rejected or a sensor is not usable."""

    INVALID_MESSAGE = "invalid_message"
    INVALID_TIMESTAMP = "invalid_timestamp"
    INVALID_VALUE = "invalid_value"
    FUTURE_TIMESTAMP = "future_timestamp"
    STALE_READING = "stale_reading"
    DUPLICATE_READING = "duplicate_reading"
    SENSOR_TIMEOUT = "sensor_timeout"
    SENSOR_UNAVAILABLE = "sensor_unavailable"
    SENSOR_DISCONNECTED = "sensor_disconnected"
    SERIAL_ERROR = "serial_error"


# --------------------------------------------------------------------------- #
# Time helpers
# --------------------------------------------------------------------------- #
def ensure_aware(moment: Any) -> datetime:
    """Return a timezone-aware datetime. A naive value is taken as UTC."""
    if not isinstance(moment, datetime):
        raise SensorMessageError(f"Expected a datetime, got {type(moment).__name__}.")
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment


def format_timestamp(moment: datetime) -> str:
    """ISO 8601 string in UTC with milliseconds, for example ``...T18:30:00.000+00:00``."""
    return ensure_aware(moment).isoformat(timespec="milliseconds")


def parse_timestamp(text: Any) -> datetime:
    """Read an ISO 8601 timestamp. ``Z`` is accepted.

    Raises:
        SensorMessageError: the text is not a timestamp.
    """
    if isinstance(text, datetime):
        return ensure_aware(text)
    if not isinstance(text, str) or not text.strip():
        raise SensorMessageError(f"Timestamp must be an ISO 8601 string, got {text!r}.")
    raw = text.strip()
    if raw.endswith(("Z", "z")):
        raw = raw[:-1] + "+00:00"
    try:
        return ensure_aware(datetime.fromisoformat(raw))
    except ValueError as exc:
        raise SensorMessageError(f"Invalid ISO 8601 timestamp: {text!r}.") from exc


# --------------------------------------------------------------------------- #
# Error record
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class SensorError:
    """One rejected input or sensor problem. Kept for reports, never for pixels."""

    code: str
    message: str
    sensor: Optional[SensorType] = None
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.code:
            raise ValueError("SensorError.code must not be empty.")
        if self.sensor is not None and not isinstance(self.sensor, SensorType):
            object.__setattr__(self, "sensor", SensorType.from_value(self.sensor))

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "sensor": self.sensor.value if self.sensor else None,
            "timestamp": self.timestamp,
        }


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class SensorReading:
    """One sensor sample.

    Attributes:
        sensor: ``pir`` or ``mmwave``.
        active: True when the sensor reports activity, False for a clear frame.
            A sample that could not be read is not a reading; it is rejected.
        timestamp: Device time. Naive values are taken as UTC.
        confidence: Optional 0.0 - 1.0 score from the sensor firmware.
        status: ``ok`` for a normal sample.
        received_at: Time the processor received the sample. Defaults to
            ``timestamp``.
    """

    sensor: SensorType
    active: bool
    timestamp: datetime
    confidence: Optional[float] = None
    status: SensorStatus = SensorStatus.OK
    received_at: Optional[datetime] = None

    def __post_init__(self) -> None:
        if not isinstance(self.sensor, SensorType):
            object.__setattr__(self, "sensor", SensorType.from_value(self.sensor))
        if not isinstance(self.active, bool):
            raise SensorMessageError(
                f"active must be True or False, got {self.active!r}."
            )
        object.__setattr__(self, "timestamp", ensure_aware(self.timestamp))
        if not isinstance(self.status, SensorStatus):
            object.__setattr__(self, "status", SensorStatus(str(self.status).strip().lower()))
        if self.confidence is not None:
            value = float(self.confidence)
            if math.isnan(value) or not 0.0 <= value <= 1.0:
                raise SensorMessageError(
                    f"confidence must be in [0, 1], got {self.confidence!r}."
                )
            object.__setattr__(self, "confidence", value)
        if self.received_at is not None:
            object.__setattr__(self, "received_at", ensure_aware(self.received_at))
        if self.status is not SensorStatus.OK and self.sensor is None:  # pragma: no cover
            raise ValueError("A reading needs a sensor.")

    @property
    def state(self) -> SensorState:
        """Active or inactive. Unknown is not possible for a stored reading."""
        return SensorState.ACTIVE if self.active else SensorState.INACTIVE

    @property
    def signature(self) -> tuple[str, bool, str]:
        """Identity used to drop duplicate messages."""
        return (self.sensor.value, self.active, self.timestamp.isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "sensor": self.sensor.value,
            "active": bool(self.active),
            "state": self.state.value,
            "timestamp": format_timestamp(self.timestamp),
            "received_at": format_timestamp(self.received_at or self.timestamp),
            "confidence": None if self.confidence is None else round(self.confidence, 4),
            "status": self.status.value,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], now: Optional[datetime] = None) -> "SensorReading":
        """Build a reading from a mapping such as a decoded JSON message.

        Raises:
            SensorMessageError: a field is missing or has the wrong type.
        """
        if not isinstance(payload, Mapping):
            raise SensorMessageError(f"Expected a JSON object, got {type(payload).__name__}.")

        sensor_value = payload.get("sensor", payload.get("type"))
        if sensor_value is None:
            raise SensorMessageError("Missing field 'sensor'.")
        try:
            sensor = SensorType.from_value(sensor_value)
        except ValueError as exc:
            raise SensorMessageError(str(exc)) from exc

        active = payload.get("active", payload.get("state", payload.get("value")))
        if active is None:
            raise SensorMessageError("Missing field 'active'.")
        if isinstance(active, str):
            try:
                active = SensorState.from_value(active)
            except ValueError as exc:
                raise SensorMessageError(str(exc)) from exc
            if active is SensorState.UNKNOWN:
                raise SensorMessageError("'unknown' is not a valid sensor value.")
            active = active is SensorState.ACTIVE
        elif isinstance(active, int) and not isinstance(active, bool):
            active = bool(active)
        if not isinstance(active, bool):
            raise SensorMessageError(f"Field 'active' must be true or false, got {active!r}.")

        raw_timestamp = payload.get("timestamp", payload.get("ts"))
        timestamp = parse_timestamp(raw_timestamp) if raw_timestamp is not None else ensure_aware(
            now or datetime.now(timezone.utc)
        )

        confidence = payload.get("confidence")
        return cls(
            sensor=sensor,
            active=active,
            timestamp=timestamp,
            confidence=None if confidence is None else float(confidence),
            received_at=ensure_aware(now) if now else None,
        )


# --------------------------------------------------------------------------- #
# Health and snapshot
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class SensorHealth:
    """What the processor knows about one sensor now."""

    sensor: SensorType
    status: SensorStatus
    available: bool
    state: SensorState
    last_reading_timestamp: Optional[str] = None
    age_seconds: Optional[float] = None
    error_count: int = 0
    last_error: Optional[SensorError] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sensor": self.sensor.value,
            "status": self.status.value,
            "available": bool(self.available),
            "state": self.state.value,
            "last_reading_timestamp": self.last_reading_timestamp,
            "age_seconds": None if self.age_seconds is None else round(self.age_seconds, 3),
            "error_count": int(self.error_count),
            "last_error": self.last_error.to_dict() if self.last_error else None,
        }


@dataclass(frozen=True, slots=True)
class SensorSnapshot:
    """Both sensor states at one moment. This is the fusion engine input."""

    timestamp: datetime
    health: Mapping[SensorType, SensorHealth]

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", ensure_aware(self.timestamp))

    def state(self, sensor: SensorType) -> SensorState:
        entry = self.health.get(sensor)
        return entry.state if entry else SensorState.UNKNOWN

    def status(self, sensor: SensorType) -> SensorStatus:
        entry = self.health.get(sensor)
        return entry.status if entry else SensorStatus.UNAVAILABLE

    @property
    def pir_state(self) -> SensorState:
        return self.state(SensorType.PIR)

    @property
    def mmwave_state(self) -> SensorState:
        return self.state(SensorType.MMWAVE)

    @property
    def freshest_age_seconds(self) -> Optional[float]:
        ages = [entry.age_seconds for entry in self.health.values() if entry.age_seconds is not None]
        return min(ages) if ages else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": format_timestamp(self.timestamp),
            "sensors": {
                sensor.value: self.health[sensor].to_dict()
                for sensor in SensorType
                if sensor in self.health
            },
        }


# --------------------------------------------------------------------------- #
# Decision
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class FusionDecision:
    """Structured result of one fusion evaluation.

    Attributes:
        wake_camera: True when the camera should be awake now.
        sleep_camera: True on the decision that puts the camera to sleep.
        action: ``wake``, ``keep_awake``, ``sleep`` or ``stay_asleep``.
        mode: Fusion mode that produced the decision.
        pir_state, mmwave_state: ``active``, ``inactive`` or ``unknown``.
        reason: Fusion reason, for example ``strict_agreement``.
        sensor_reason: The sensor logic before the camera hold was applied.
        confidence: 0.0 - 1.0 agreement score, from the configured weights.
        agreement: True when both sensors agreed, False when one sensor acted,
            None when there was not enough data.
        timestamp: Decision time, ISO 8601 UTC.
        sensor_health: Health record of both sensors.
        decision_latency_ms: Time taken to compute this decision.
        sensor_age_ms: Age of the freshest sensor reading.
        holding: True when the camera stays awake because of the hold window.
    """

    wake_camera: bool
    action: str
    mode: str
    pir_state: str
    mmwave_state: str
    reason: str
    sensor_reason: str
    confidence: float
    agreement: Optional[bool]
    timestamp: str
    sensor_health: tuple[dict[str, Any], ...] = ()
    decision_latency_ms: float = 0.0
    sensor_age_ms: Optional[float] = None
    holding: bool = False
    sleep_camera: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "wake_camera": bool(self.wake_camera),
            "sleep_camera": bool(self.sleep_camera),
            "action": self.action,
            "mode": self.mode,
            "pir_state": self.pir_state,
            "mmwave_state": self.mmwave_state,
            "reason": self.reason,
            "sensor_reason": self.sensor_reason,
            "confidence": round(float(self.confidence), 4),
            "agreement": self.agreement,
            "timestamp": self.timestamp,
            "decision_latency_ms": round(float(self.decision_latency_ms), 4),
            "sensor_age_ms": None if self.sensor_age_ms is None else round(self.sensor_age_ms, 2),
            "holding": bool(self.holding),
            "sensor_health": list(self.sensor_health),
        }


@dataclass(slots=True)
class FusionStats:
    """Counters for one fusion engine instance."""

    decisions: int = 0
    wake_commands: int = 0
    sleep_commands: int = 0
    agreements: int = 0
    active_decisions: int = 0
    latency_total_ms: float = 0.0

    @property
    def average_decision_latency_ms(self) -> float:
        return self.latency_total_ms / self.decisions if self.decisions else 0.0

    @property
    def agreement_rate(self) -> float:
        """Agreements divided by decisions where at least one sensor was active."""
        return self.agreements / self.active_decisions if self.active_decisions else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "decisions": int(self.decisions),
            "wake_commands": int(self.wake_commands),
            "sleep_commands": int(self.sleep_commands),
            "agreements": int(self.agreements),
            "active_decisions": int(self.active_decisions),
            "agreement_rate": round(self.agreement_rate, 4),
            "average_decision_latency_ms": round(self.average_decision_latency_ms, 4),
        }
