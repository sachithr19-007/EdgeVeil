"""Unit tests for the ESP32 serial adapter (EdgeVeil Module 4).

All tests use ``MockSerialTransport`` and a fixed clock. No serial port, no
ESP32 and no real delay is used.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

AI_ENGINE_DIR = Path(__file__).resolve().parents[1]
if str(AI_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_ENGINE_DIR))

from config import SensorFusionConfig  # noqa: E402
from sensor_fusion.esp32_adapter import (  # noqa: E402
    Esp32Adapter,
    MockSerialTransport,
    PySerialTransport,
    SensorSerialError,
)
from sensor_fusion.fusion_utils import build_sensor_message, parse_sensor_message  # noqa: E402
from sensor_fusion.sensor_models import (  # noqa: E402
    SensorMessageError,
    SensorState,
    SensorType,
)
from sensor_fusion.sensor_processor import SensorProcessor  # noqa: E402

T = datetime(2026, 12, 14, 18, 30, 0, tzinfo=timezone.utc)


def config(**kwargs: object) -> SensorFusionConfig:
    settings: dict[str, object] = {
        "serial_port": "COM9",
        "reconnect_interval_seconds": 2.0,
        "serial_timeout_seconds": 0.1,
    }
    settings.update(kwargs)
    return SensorFusionConfig(**settings)  # type: ignore[arg-type]


class Clock:
    """Mutable fixed clock, so a test can move time forward."""

    def __init__(self) -> None:
        self.now = T

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now = self.now + timedelta(seconds=seconds)


def adapter_with(
    transport: MockSerialTransport,
    clock: Clock | None = None,
    factory: object = None,
    **config_kwargs: object,
) -> Esp32Adapter:
    clock = clock or Clock()
    processor = SensorProcessor(config(**config_kwargs), clock=clock)
    return Esp32Adapter(
        config=config(**config_kwargs),
        processor=processor,
        transport=transport,
        transport_factory=factory,  # type: ignore[arg-type]
        clock=clock,
        sleep=lambda seconds: None,
    )


# --------------------------------------------------------------------------- #
# Message parsing
# --------------------------------------------------------------------------- #
def test_parse_message_with_both_sensors() -> None:
    parsed = parse_sensor_message(
        '{"pir": true, "mmwave": false, "timestamp": "2026-12-14T18:30:00Z"}', now=T
    )

    assert parsed.ok is True
    assert len(parsed.readings) == 2
    assert parsed.timestamp == T
    by_sensor = {reading.sensor: reading for reading in parsed.readings}
    assert by_sensor[SensorType.PIR].active is True
    assert by_sensor[SensorType.MMWAVE].active is False


def test_parse_message_without_timestamp_uses_receive_time() -> None:
    parsed = parse_sensor_message(b'{"mmwave": 1}', now=T)

    assert parsed.timestamp == T
    assert parsed.readings[0].timestamp == T
    assert parsed.readings[0].sensor is SensorType.MMWAVE


def test_parse_message_accepts_aliases_and_confidence() -> None:
    parsed = parse_sensor_message('{"motion": true, "radar": true, "confidence": 0.75}', now=T)

    assert {reading.sensor for reading in parsed.readings} == {SensorType.PIR, SensorType.MMWAVE}
    assert all(reading.confidence == pytest.approx(0.75) for reading in parsed.readings)


def test_build_and_parse_round_trip() -> None:
    line = build_sensor_message(pir=True, mmwave=True, timestamp=T)

    parsed = parse_sensor_message(line, now=T)

    assert parsed.raw["pir"] is True
    assert parsed.raw["mmwave"] is True


@pytest.mark.parametrize(
    "line",
    [
        "",
        "not json",
        "[1, 2, 3]",
        '{"temperature": 21}',
        '{"pir": "yes"}',
        '{"pir": 7}',
        '{"pir": true, "timestamp": "soon"}',
        b"\xff\xfe",
    ],
)
def test_parse_message_rejects_bad_lines(line: str | bytes) -> None:
    with pytest.raises(SensorMessageError):
        parse_sensor_message(line, now=T)


# --------------------------------------------------------------------------- #
# Adapter
# --------------------------------------------------------------------------- #
def test_adapter_connects_and_reads() -> None:
    transport = MockSerialTransport(
        [
            '{"pir": true, "mmwave": true, "timestamp": "2026-12-14T18:30:00Z"}',
            '{"pir": false, "mmwave": false, "timestamp": "2026-12-14T18:30:01Z"}',
        ]
    )
    adapter = adapter_with(transport)

    assert adapter.connect() is True
    assert adapter.is_connected is True
    readings = adapter.poll()

    assert len(readings) == 4
    assert adapter.stats.messages == 2
    assert adapter.stats.readings_accepted == 4
    assert adapter.processor.state("pir", now=T) is SensorState.INACTIVE
    assert adapter.status()["connected"] is True


def test_adapter_rejects_invalid_line_and_keeps_running() -> None:
    transport = MockSerialTransport(
        [
            '{"pir": "maybe"}',
            '{"pir": true, "mmwave": true, "timestamp": "2026-12-14T18:30:00Z"}',
        ]
    )
    adapter = adapter_with(transport)
    adapter.connect()

    readings = adapter.poll()

    assert adapter.stats.message_errors == 1
    assert len(readings) == 2
    assert adapter.processor.stats.sensor_errors == 1
    assert adapter.errors[0].code == "invalid_message"


def test_adapter_drops_stale_reading() -> None:
    clock = Clock()
    transport = MockSerialTransport(['{"pir": true, "mmwave": true, "timestamp": "2026-12-14T18:29:00Z"}'])
    adapter = adapter_with(transport, clock)
    adapter.connect()

    readings = adapter.poll()

    assert readings == []
    assert adapter.stats.readings_rejected == 2
    assert adapter.processor.stats.rejected_stale == 2


def test_read_error_disconnects_and_marks_sensors_unknown() -> None:
    transport = MockSerialTransport(
        ['{"pir": true, "mmwave": true, "timestamp": "2026-12-14T18:30:00Z"}'],
        fail_after=1,
    )
    adapter = adapter_with(transport)
    adapter.connect()

    # The line is read, then the next read fails, so one poll reports both.
    readings = adapter.poll()

    assert len(readings) == 2
    assert adapter.is_connected is False
    assert adapter.stats.read_errors == 1
    assert adapter.processor.state("pir", now=T) is SensorState.UNKNOWN
    assert adapter.processor.state("mmwave", now=T) is SensorState.UNKNOWN


def test_reconnect_waits_for_the_interval() -> None:
    clock = Clock()
    first = MockSerialTransport(fail_after=0)
    factory_calls: list[int] = []

    def factory() -> MockSerialTransport:
        factory_calls.append(1)
        return MockSerialTransport()

    adapter = Esp32Adapter(
        config=config(reconnect_interval_seconds=2.0),
        processor=SensorProcessor(config(), clock=clock),
        transport=first,
        transport_factory=factory,
        clock=clock,
    )
    adapter.connect()
    assert adapter.is_connected is True

    adapter.poll()  # first read fails, because fail_after=0
    assert adapter.is_connected is False

    assert adapter.connect() is False  # too soon
    clock.advance(2.5)
    assert adapter.connect() is True
    assert adapter.stats.reconnect_attempts == 1
    assert factory_calls == [1]


def test_reconnect_limit_stops_retries() -> None:
    clock = Clock()

    class BrokenTransport(MockSerialTransport):
        def open(self) -> None:
            self.open_count += 1
            raise SensorSerialError("no such port")

    adapter = Esp32Adapter(
        config=config(max_reconnect_attempts=1, reconnect_interval_seconds=1.0),
        processor=SensorProcessor(config(), clock=clock),
        transport_factory=lambda: BrokenTransport(),
        clock=clock,
    )

    assert adapter.connect() is False
    clock.advance(1.5)
    assert adapter.connect() is False
    clock.advance(1.5)
    assert adapter.connect() is False
    assert adapter.stats.last_error == "reconnect attempt limit reached"
    assert adapter.stats.connect_attempts == 2


def test_unopenable_port_reports_clear_error() -> None:
    transport = MockSerialTransport(fail_on_open=True)
    adapter = adapter_with(transport)

    assert adapter.connect() is False
    assert adapter.is_connected is False
    assert adapter.stats.last_error is not None
    assert "refuses to open" in adapter.stats.last_error
    assert adapter.errors[0].code == "serial_error"


def test_missing_pyserial_message(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "serial", None)
    transport = PySerialTransport("COM9", 115200, 0.1)

    with pytest.raises(SensorSerialError, match="pyserial is not installed"):
        transport.open()


def test_send_command_writes_a_line() -> None:
    transport = MockSerialTransport()
    adapter = adapter_with(transport)
    adapter.connect()

    adapter.send_command('{"cmd":"ping"}')

    assert transport.written == [b'{"cmd":"ping"}\n']


def test_send_command_requires_connection() -> None:
    adapter = adapter_with(MockSerialTransport())

    with pytest.raises(SensorSerialError, match="not connected"):
        adapter.send_command("ping")


def test_poll_when_disconnected_returns_empty() -> None:
    adapter = adapter_with(MockSerialTransport(['{"pir": true}']))

    assert adapter.poll() == []


def test_close_disconnects() -> None:
    transport = MockSerialTransport()
    adapter = adapter_with(transport)
    adapter.connect()

    adapter.close()

    assert adapter.is_connected is False
    assert transport.close_count == 1
    assert adapter.status()["sensors"]["pir"]["state"] == "unknown"
