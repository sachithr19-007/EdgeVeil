"""Sensor reading validation for EdgeVeil Module 4.

The processor is the only place that decides whether a reading is usable. It
checks the shape, the timestamp, staleness, sensors that never report, and
duplicate messages, and it keeps the last valid reading per sensor.

Rules that matter for safety:

* A disconnected, missing, timed-out or stale sensor reports ``unknown``, never
  ``inactive``. A broken sensor must not look like an empty doorway.
* A reading older than ``stale_reading_seconds`` is rejected.
* A timestamp too far in the future is rejected.
* A repeated message is dropped, so rapid repeats do not inflate a count.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Mapping, Optional

from config import SensorFusionConfig
from sensor_fusion.sensor_models import (
    SensorError,
    SensorErrorCode,
    SensorFusionError,
    SensorHealth,
    SensorReading,
    SensorSnapshot,
    SensorState,
    SensorStatus,
    SensorType,
    ensure_aware,
    format_timestamp,
)

LOGGER = logging.getLogger(__name__)


def _utc_now() -> datetime:
    from datetime import timezone

    return datetime.now(timezone.utc)


@dataclass(frozen=True, slots=True)
class IngestOutcome:
    """Result of one ``ingest`` call.

    Attributes:
        accepted: True when the reading became the new sensor state.
        reason: ``accepted``, ``stale``, ``duplicate``, ``invalid``, ``future``,
            ``disconnected`` or ``unavailable``.
        reading: The stored reading when accepted.
        error: The error record when rejected.
    """

    accepted: bool
    reason: str
    reading: Optional[SensorReading] = None
    error: Optional[SensorError] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": bool(self.accepted),
            "reason": self.reason,
            "reading": self.reading.to_dict() if self.reading else None,
            "error": self.error.to_dict() if self.error else None,
        }


@dataclass(slots=True)
class SensorProcessingStats:
    """Counters for the sensor processor."""

    messages_received: int = 0
    accepted: int = 0
    rejected_stale: int = 0
    rejected_duplicate: int = 0
    rejected_invalid: int = 0
    rejected_future: int = 0
    rejected_disconnected: int = 0
    sensor_errors: int = 0
    timeouts_observed: int = 0
    accepted_by_sensor: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "messages_received": int(self.messages_received),
            "accepted": int(self.accepted),
            "rejected_stale": int(self.rejected_stale),
            "rejected_duplicate": int(self.rejected_duplicate),
            "rejected_invalid": int(self.rejected_invalid),
            "rejected_future": int(self.rejected_future),
            "rejected_disconnected": int(self.rejected_disconnected),
            "rejected_total": int(
                self.rejected_stale
                + self.rejected_duplicate
                + self.rejected_invalid
                + self.rejected_future
                + self.rejected_disconnected
            ),
            "sensor_errors": int(self.sensor_errors),
            "timeouts_observed": int(self.timeouts_observed),
            "accepted_by_sensor": dict(self.accepted_by_sensor),
        }


class SensorProcessor:
    """Validate readings and hold the current state of both sensors.

    Args:
        config: Fusion settings: timeouts, stale threshold and clock skew.
        clock: Callable that returns "now". Tests pass a fixed clock, so timing
            behaviour is deterministic and needs no real delay.
    """

    def __init__(
        self,
        config: Optional[SensorFusionConfig] = None,
        clock: Optional[Callable[[], datetime]] = None,
    ) -> None:
        self.config = config or SensorFusionConfig.from_env()
        self._clock = clock or _utc_now
        self.stats = SensorProcessingStats()
        self._readings: dict[SensorType, SensorReading] = {}
        self._connected: dict[SensorType, bool] = {sensor: True for sensor in SensorType}
        self._errors: dict[SensorType, int] = {sensor: 0 for sensor in SensorType}
        self._last_error: dict[SensorType, Optional[SensorError]] = {
            sensor: None for sensor in SensorType
        }

    # ------------------------------------------------------------------ #
    # Input
    # ------------------------------------------------------------------ #
    def now(self) -> datetime:
        """Current time from the injected clock."""
        return ensure_aware(self._clock())

    def ingest(self, reading: SensorReading, now: Optional[datetime] = None) -> IngestOutcome:
        """Validate one reading and store it when it is usable.

        Raises:
            SensorFusionError: ``reading`` is not a ``SensorReading``.
        """
        if not isinstance(reading, SensorReading):
            raise SensorFusionError(
                f"ingest expects a SensorReading, got {type(reading).__name__}. "
                f"Use ingest_payload for a decoded JSON message."
            )

        moment = ensure_aware(now or self.now())
        self.stats.messages_received += 1
        sensor = reading.sensor

        if not self._connected.get(sensor, True):
            return self._reject(
                reading,
                "disconnected",
                SensorErrorCode.SENSOR_DISCONNECTED,
                f"{sensor.value} is disconnected; its reading is not used.",
                moment,
            )

        age = (moment - reading.timestamp).total_seconds()
        if age < -self.config.max_future_skew_seconds:
            return self._reject(
                reading,
                "future",
                SensorErrorCode.FUTURE_TIMESTAMP,
                f"{sensor.value} timestamp is {-age:.1f} s in the future; "
                f"limit is {self.config.max_future_skew_seconds:.1f} s.",
                moment,
            )

        if age > self.config.stale_reading_seconds:
            return self._reject(
                reading,
                "stale",
                SensorErrorCode.STALE_READING,
                f"{sensor.value} reading is {age:.1f} s old; "
                f"stale limit is {self.config.stale_reading_seconds:.1f} s.",
                moment,
            )

        previous = self._readings.get(sensor)
        if previous is not None and (
            previous.signature == reading.signature
            or (previous.timestamp == reading.timestamp and previous.active == reading.active)
        ):
            self.stats.rejected_duplicate += 1
            return IngestOutcome(
                accepted=False,
                reason="duplicate",
                error=SensorError(
                    code=SensorErrorCode.DUPLICATE_READING.value,
                    message=(
                        f"Duplicate {sensor.value} reading for "
                        f"{format_timestamp(reading.timestamp)}."
                    ),
                    sensor=sensor,
                    timestamp=format_timestamp(moment),
                ),
            )

        if reading.received_at is None:
            object.__setattr__(reading, "received_at", moment)
        self._readings[sensor] = reading
        self._errors[sensor] = 0
        self.stats.accepted += 1
        self.stats.accepted_by_sensor[sensor.value] = (
            self.stats.accepted_by_sensor.get(sensor.value, 0) + 1
        )
        return IngestOutcome(accepted=True, reason="accepted", reading=reading)

    def ingest_payload(
        self, payload: Mapping[str, Any], now: Optional[datetime] = None
    ) -> IngestOutcome:
        """Build one reading from a mapping and ingest it.

        Invalid mappings are rejected with ``reason='invalid'``, not raised, so a
        bad serial message never stops the listener.
        """
        moment = ensure_aware(now or self.now())
        try:
            reading = SensorReading.from_dict(payload, now=moment)
        except (ValueError, TypeError) as exc:
            self.stats.messages_received += 1
            self.stats.rejected_invalid += 1
            self.stats.sensor_errors += 1
            return IngestOutcome(
                accepted=False,
                reason="invalid",
                error=SensorError(
                    code=SensorErrorCode.INVALID_VALUE.value,
                    message=str(exc),
                    sensor=None,
                    timestamp=format_timestamp(moment),
                ),
            )
        return self.ingest(reading, now=moment)

    def _reject(
        self,
        reading: SensorReading,
        reason: str,
        code: SensorErrorCode,
        message: str,
        moment: datetime,
        status: SensorStatus = SensorStatus.INVALID,
    ) -> IngestOutcome:
        del status
        if reason == "stale":
            self.stats.rejected_stale += 1
        elif reason == "future":
            self.stats.rejected_future += 1
        elif reason == "disconnected":
            self.stats.rejected_disconnected += 1
        else:  # pragma: no cover - other paths count themselves
            self.stats.rejected_invalid += 1
        self.stats.sensor_errors += 1
        error = SensorError(
            code=code.value,
            message=message,
            sensor=reading.sensor,
            timestamp=format_timestamp(moment),
        )
        self._errors[reading.sensor] = self._errors.get(reading.sensor, 0) + 1
        self._last_error[reading.sensor] = error
        LOGGER.debug("Rejected %s reading: %s", reading.sensor.value, message)
        return IngestOutcome(accepted=False, reason=reason, error=error)

    # ------------------------------------------------------------------ #
    # Connection state
    # ------------------------------------------------------------------ #
    def set_connected(
        self, sensor: SensorType, connected: bool, reason: str = ""
    ) -> Optional[SensorError]:
        """Mark a sensor as connected or disconnected.

        A disconnect does not create a reading. The sensor state becomes
        ``unknown`` until a fresh reading arrives.
        """
        sensor = SensorType.from_value(sensor)
        self._connected[sensor] = bool(connected)
        if connected:
            LOGGER.info("%s connected.", sensor.value)
            return None
        error = SensorError(
            code=SensorErrorCode.SENSOR_DISCONNECTED.value,
            message=reason or f"{sensor.value} disconnected.",
            sensor=sensor,
            timestamp=format_timestamp(self.now()),
        )
        self._errors[sensor] = self._errors.get(sensor, 0) + 1
        self._last_error[sensor] = error
        self.stats.sensor_errors += 1
        LOGGER.warning("%s", error.message)
        return error

    def record_error(self, error: SensorError) -> None:
        """Store an error made outside ``ingest``, for example a serial error."""
        self.stats.sensor_errors += 1
        if error.sensor is not None:
            self._errors[error.sensor] = self._errors.get(error.sensor, 0) + 1
            self._last_error[error.sensor] = error

    # ------------------------------------------------------------------ #
    # State
    # ------------------------------------------------------------------ #
    def health(self, sensor: SensorType, now: Optional[datetime] = None) -> SensorHealth:
        """Health and state of one sensor at ``now``."""
        sensor = SensorType.from_value(sensor)
        moment = ensure_aware(now or self.now())
        reading = self._readings.get(sensor)
        last_error = self._last_error.get(sensor)
        error_count = self._errors.get(sensor, 0)

        if not self._connected.get(sensor, True):
            return SensorHealth(
                sensor=sensor,
                status=SensorStatus.DISCONNECTED,
                available=False,
                state=SensorState.UNKNOWN,
                last_reading_timestamp=(
                    format_timestamp(reading.timestamp) if reading else None
                ),
                age_seconds=None,
                error_count=error_count,
                last_error=last_error,
            )

        if reading is None:
            return SensorHealth(
                sensor=sensor,
                status=SensorStatus.UNAVAILABLE,
                available=False,
                state=SensorState.UNKNOWN,
                age_seconds=None,
                error_count=error_count,
                last_error=last_error,
            )

        age = max(0.0, (moment - reading.timestamp).total_seconds())
        if age > self.config.sensor_timeout_seconds:
            self.stats.timeouts_observed += 1
            return SensorHealth(
                sensor=sensor,
                status=SensorStatus.TIMEOUT,
                available=False,
                state=SensorState.UNKNOWN,
                last_reading_timestamp=format_timestamp(reading.timestamp),
                age_seconds=age,
                error_count=error_count,
                last_error=last_error,
            )
        if age > self.config.stale_reading_seconds:
            return SensorHealth(
                sensor=sensor,
                status=SensorStatus.STALE,
                available=True,
                state=SensorState.UNKNOWN,
                last_reading_timestamp=format_timestamp(reading.timestamp),
                age_seconds=age,
                error_count=error_count,
                last_error=last_error,
            )
        return SensorHealth(
            sensor=sensor,
            status=SensorStatus.OK,
            available=True,
            state=reading.state,
            last_reading_timestamp=format_timestamp(reading.timestamp),
            age_seconds=age,
            error_count=error_count,
            last_error=last_error,
        )

    def state(self, sensor: SensorType, now: Optional[datetime] = None) -> SensorState:
        return self.health(sensor, now=now).state

    def snapshot(self, now: Optional[datetime] = None) -> SensorSnapshot:
        """Both sensors at one moment, ready for the fusion engine."""
        moment = ensure_aware(now or self.now())
        return SensorSnapshot(
            timestamp=moment,
            health={sensor: self.health(sensor, now=moment) for sensor in SensorType},
        )

    def last_reading(self, sensor: SensorType) -> Optional[SensorReading]:
        return self._readings.get(SensorType.from_value(sensor))

    def is_connected(self, sensor: SensorType) -> bool:
        return bool(self._connected.get(SensorType.from_value(sensor), True))

    def reset(self) -> None:
        """Forget all readings and counters. Used before a new simulation run."""
        self._readings.clear()
        self._errors = {sensor: 0 for sensor in SensorType}
        self._last_error = {sensor: None for sensor in SensorType}
        self._connected = {sensor: True for sensor in SensorType}
        self.stats = SensorProcessingStats()
