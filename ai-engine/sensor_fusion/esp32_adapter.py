"""ESP32 serial adapter for EdgeVeil Module 4.

The adapter reads newline-delimited JSON from the ESP32, validates each line,
turns it into sensor readings and gives them to ``SensorProcessor``. It handles a
missing port, a broken cable and a firmware restart with clear error messages and
a bounded reconnect loop.

Protocol, one JSON object per line, UTF-8::

    {"pir": true, "mmwave": true, "timestamp": "2026-12-14T18:30:00Z"}

* ``pir`` and ``mmwave`` are booleans (0 and 1 are also accepted). At least one
  is required per line.
* ``timestamp`` is optional ISO 8601 UTC. Without it the receive time is used.
* ``confidence`` is optional, 0.0 - 1.0, and applies to both sensors.
  ``pir_confidence`` and ``mmwave_confidence`` override it per sensor.
* Unknown keys are ignored, so the firmware can add fields later.

No firmware was present in the repository when this module was written, so this
protocol is the contract the firmware must follow. If the firmware already sends
another format, change ``parse_sensor_message`` in ``fusion_utils.py`` only.

``pyserial`` is imported only when a real port is opened, so the simulator and
the tests need no hardware and no serial package.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Optional

from config import SensorFusionConfig
from sensor_fusion.fusion_utils import ParsedMessage, invalid_message_error, parse_sensor_message
from sensor_fusion.sensor_models import (
    SensorError,
    SensorErrorCode,
    SensorFusionError,
    SensorMessageError,
    SensorReading,
    format_timestamp,
)
from sensor_fusion.sensor_processor import SensorProcessor

LOGGER = logging.getLogger(__name__)

# Upper bound for one poll, so a chatty or broken firmware cannot loop forever.
MAX_LINES_PER_POLL = 200


class SensorSerialError(SensorFusionError, RuntimeError):
    """The serial port could not be opened, read or written."""


# --------------------------------------------------------------------------- #
# Transports
# --------------------------------------------------------------------------- #
class SerialTransport:
    """Minimal serial interface. One implementation per environment."""

    @property
    def is_open(self) -> bool:
        raise NotImplementedError

    def open(self) -> None:
        raise NotImplementedError

    def readline(self, timeout: Optional[float] = None) -> bytes:
        """Read one line. Return ``b''`` on timeout."""
        raise NotImplementedError

    def write(self, data: bytes) -> None:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError


class PySerialTransport(SerialTransport):
    """Real serial port through ``pyserial``."""

    def __init__(self, port: str, baud_rate: int = 115200, timeout: float = 1.0) -> None:
        self.port = port
        self.baud_rate = int(baud_rate)
        self.timeout = float(timeout)
        self._serial: Any = None

    @property
    def is_open(self) -> bool:
        return bool(self._serial is not None and getattr(self._serial, "is_open", False))

    def open(self) -> None:
        try:
            import serial  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - depends on the machine
            raise SensorSerialError(
                "pyserial is not installed. Run 'pip install pyserial' to read the "
                "ESP32 port. The simulator needs no serial package."
            ) from exc
        try:
            self._serial = serial.Serial(
                port=self.port,
                baudrate=self.baud_rate,
                timeout=self.timeout,
            )
        except Exception as exc:  # serial.SerialException and OS errors
            self._serial = None
            raise SensorSerialError(
                f"Could not open serial port {self.port!r} at {self.baud_rate} baud: {exc}. "
                f"Check the COM port, close other serial monitors and try again."
            ) from exc
        LOGGER.info("Serial port %s open at %d baud.", self.port, self.baud_rate)

    def readline(self, timeout: Optional[float] = None) -> bytes:
        if self._serial is None:
            raise SensorSerialError("Serial port is not open.")
        if timeout is not None:
            self._serial.timeout = float(timeout)
            self._serial.write_timeout = float(timeout)
        try:
            return self._serial.readline() or b""
        except Exception as exc:
            raise SensorSerialError(f"Serial read failed: {exc}") from exc

    def write(self, data: bytes) -> None:
        if self._serial is None:
            raise SensorSerialError("Serial port is not open.")
        try:
            self._serial.write(data)
        except Exception as exc:
            raise SensorSerialError(f"Serial write failed: {exc}") from exc

    def close(self) -> None:
        if self._serial is not None:
            try:
                self._serial.close()
            finally:
                self._serial = None


class MockSerialTransport(SerialTransport):
    """In-memory serial port for tests. No hardware, no delay.

    Args:
        lines: Queued lines. Strings are encoded as UTF-8.
        fail_after: Raise ``SensorSerialError`` on the read after this many
            successful reads. Simulates a pulled cable.
        fail_on_open: Raise on the first ``open`` call.
    """

    def __init__(
        self,
        lines: Iterable[str | bytes] = (),
        fail_after: Optional[int] = None,
        fail_on_open: bool = False,
    ) -> None:
        self._lines: list[bytes] = [
            line.encode("utf-8") if isinstance(line, str) else line for line in lines
        ]
        self.fail_after = fail_after
        self.fail_on_open = fail_on_open
        self.reads = 0
        self.open_count = 0
        self.close_count = 0
        self.written: list[bytes] = []
        self._open = False

    @property
    def is_open(self) -> bool:
        return self._open

    def open(self) -> None:
        self.open_count += 1
        if self.fail_on_open:
            raise SensorSerialError("Mock port refuses to open.")
        self._open = True

    def readline(self, timeout: Optional[float] = None) -> bytes:
        if not self._open:
            raise SensorSerialError("Mock port is closed.")
        if self.fail_after is not None and self.reads >= self.fail_after:
            raise SensorSerialError("Mock cable pulled.")
        if not self._lines:
            return b""
        self.reads += 1
        return self._lines.pop(0)

    def write(self, data: bytes) -> None:
        if not self._open:
            raise SensorSerialError("Mock port is closed.")
        self.written.append(data)

    def close(self) -> None:
        self.close_count += 1
        self._open = False

    def push(self, line: str | bytes) -> None:
        """Add a line, for a firmware that keeps sending."""
        self._lines.append(line.encode("utf-8") if isinstance(line, str) else line)


# --------------------------------------------------------------------------- #
# Adapter
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class AdapterStats:
    """Counters for one adapter instance."""

    connect_attempts: int = 0
    connect_successes: int = 0
    reconnect_attempts: int = 0
    read_errors: int = 0
    message_errors: int = 0
    messages: int = 0
    readings_accepted: int = 0
    readings_rejected: int = 0
    last_error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        payload = {key: getattr(self, key) for key in self.__slots__ if key != "last_error"}
        payload["last_error"] = self.last_error
        return payload


class Esp32Adapter:
    """Read the ESP32 sensor stream and feed the sensor processor.

    Args:
        config: Port, baud rate, reconnect interval and timeouts.
        processor: Sensor processor. A new one is built when omitted.
        transport: Serial transport. ``PySerialTransport`` from the config is
            used when omitted.
        transport_factory: Callable that returns a new transport, used on
            reconnect. Defaults to ``PySerialTransport`` with the config values.
        clock: "now" source. Tests pass a fixed clock.
        sleep: Sleep function. Tests pass a no-op, so no test waits.
    """

    def __init__(
        self,
        config: Optional[SensorFusionConfig] = None,
        processor: Optional[SensorProcessor] = None,
        transport: Optional[SerialTransport] = None,
        transport_factory: Optional[Callable[[], SerialTransport]] = None,
        clock: Optional[Callable[[], datetime]] = None,
        sleep: Optional[Callable[[float], None]] = None,
    ) -> None:
        self.config = config or SensorFusionConfig.from_env()
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._sleep = sleep or time.sleep
        self.processor = processor or SensorProcessor(self.config, clock=self._clock)
        self.transport = transport
        self._factory = transport_factory or self._default_transport_factory
        self.stats = AdapterStats()
        self.errors: list[SensorError] = []
        self._connected = False
        self._last_attempt: Optional[datetime] = None

    def _default_transport_factory(self) -> SerialTransport:
        return PySerialTransport(
            port=self.config.serial_port,
            baud_rate=self.config.baud_rate,
            timeout=self.config.serial_timeout_seconds,
        )

    # ------------------------------------------------------------------ #
    # Connection
    # ------------------------------------------------------------------ #
    @property
    def is_connected(self) -> bool:
        return self._connected and bool(self.transport and self.transport.is_open)

    @property
    def port(self) -> str:
        return self.config.serial_port

    def connect(self) -> bool:
        """Open the port. Return True on success, False when it must wait.

        Reconnect attempts are spaced by ``reconnect_interval_seconds``. The
        limit ``max_reconnect_attempts`` (0 means no limit) stops endless retries.
        """
        if self.is_connected:
            return True

        moment = self._now()
        if self._last_attempt is not None:
            elapsed = (moment - self._last_attempt).total_seconds()
            if elapsed < self.config.reconnect_interval_seconds:
                LOGGER.warning(
                    "Reconnect in %.1f s.",
                    self.config.reconnect_interval_seconds - elapsed,
                )
                return False

        is_reconnect = self.stats.connect_attempts > 0
        if (
            is_reconnect
            and self.config.max_reconnect_attempts
            and self.stats.reconnect_attempts + 1 > self.config.max_reconnect_attempts
        ):
            self.stats.last_error = "reconnect attempt limit reached"
            LOGGER.error(
                "Reconnect limit reached (%d). Check the ESP32 and the COM port.",
                self.config.max_reconnect_attempts,
            )
            return False

        self._last_attempt = moment
        self.stats.connect_attempts += 1
        if is_reconnect:
            self.stats.reconnect_attempts += 1

        transport = self.transport or self._factory()
        try:
            transport.open()
        except SensorSerialError as exc:
            self._connected = False
            self.transport = None
            self._record_error(
                SensorErrorCode.SERIAL_ERROR,
                str(exc),
                timestamp=self._now(),
            )
            return False

        self.transport = transport
        self._connected = True
        self.stats.connect_successes += 1
        self.stats.last_error = None
        self.processor.set_connected("pir", True)
        self.processor.set_connected("mmwave", True)
        LOGGER.info("ESP32 connected on %s.", self.port)
        return True

    def disconnect(self, reason: str = "Adapter closed.") -> None:
        """Close the port and mark both sensors unknown."""
        if self.transport is not None:
            try:
                self.transport.close()
            except SensorSerialError:
                pass
        self.transport = None
        if self._connected:
            for sensor in ("pir", "mmwave"):
                self.processor.set_connected(sensor, False, reason=reason)
            LOGGER.warning("ESP32 disconnected: %s", reason)
        self._connected = False

    def close(self) -> None:
        self.disconnect()

    # ------------------------------------------------------------------ #
    # Reading
    # ------------------------------------------------------------------ #
    def poll(self, max_messages: Optional[int] = None) -> list[SensorReading]:
        """Read and ingest available lines. Return the accepted readings.

        The call never blocks for long: it reads until the queue is empty or the
        limit is reached. Serial errors disconnect the adapter, so the next
        ``connect`` can retry.
        """
        limit = max_messages if max_messages is not None else MAX_LINES_PER_POLL
        if not self.is_connected:
            return []

        accepted: list[SensorReading] = []
        transport = self.transport
        assert transport is not None

        for _ in range(limit):
            try:
                line = transport.readline(self.config.serial_timeout_seconds)
            except SensorSerialError as exc:
                self.stats.read_errors += 1
                self.stats.last_error = str(exc)
                self._record_error(SensorErrorCode.SERIAL_ERROR, str(exc), timestamp=self._now())
                self.disconnect(reason=f"Serial read failed: {exc}")
                break

            if not line:
                break
            self.stats.messages += 1
            accepted.extend(self._ingest_line(line))

        return accepted

    def _ingest_line(self, line: bytes) -> list[SensorReading]:
        now = self._now()
        try:
            parsed: ParsedMessage = parse_sensor_message(line, now=now)
        except SensorMessageError as exc:
            self.stats.message_errors += 1
            error = invalid_message_error(line, str(exc))
            self.errors.append(error)
            self.processor.record_error(error)
            self.stats.last_error = error.message
            LOGGER.warning("%s", error.message)
            return []

        readings: list[SensorReading] = []
        for reading in parsed.readings:
            outcome = self.processor.ingest(reading, now=now)
            if outcome.accepted and outcome.reading is not None:
                self.stats.readings_accepted += 1
                readings.append(outcome.reading)
            else:
                self.stats.readings_rejected += 1
        return readings

    def send_command(self, payload: str) -> None:
        """Send one command line to the firmware, for example ``{"cmd":"ping"}``."""
        if not self.is_connected or self.transport is None:
            raise SensorSerialError("Cannot send a command: the ESP32 is not connected.")
        data = (payload if payload.endswith("\n") else payload + "\n").encode("utf-8")
        try:
            self.transport.write(data)
        except SensorSerialError as exc:
            self._record_error(SensorErrorCode.SERIAL_ERROR, str(exc), timestamp=self._now())
            raise

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _now(self) -> datetime:
        return self._clock()

    def _record_error(
        self,
        code: SensorErrorCode,
        message: str,
        timestamp: Optional[datetime] = None,
    ) -> SensorError:
        error = SensorError(
            code=code.value,
            message=message,
            sensor=None,
            timestamp=format_timestamp(timestamp or self._now()),
        )
        self.errors.append(error)
        self.stats.last_error = message
        self.processor.record_error(error)
        return error

    def status(self) -> dict[str, Any]:
        """Connection status and counters, for reports and a health endpoint."""
        return {
            "connected": self.is_connected,
            "port": self.port,
            "baud_rate": self.config.baud_rate,
            "stats": self.stats.to_dict(),
            "sensors": {
                sensor.value: health.to_dict()
                for sensor, health in self.processor.snapshot().health.items()
            },
        }
