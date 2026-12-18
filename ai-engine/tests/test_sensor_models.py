"""Unit tests for the sensor records (EdgeVeil Module 4)."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

AI_ENGINE_DIR = Path(__file__).resolve().parents[1]
if str(AI_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_ENGINE_DIR))

from sensor_fusion.sensor_models import (  # noqa: E402
    FusionDecision,
    FusionMode,
    SensorError,
    SensorHealth,
    SensorMessageError,
    SensorReading,
    SensorSnapshot,
    SensorState,
    SensorStatus,
    SensorType,
    ensure_aware,
    format_timestamp,
    parse_timestamp,
)

T = datetime(2026, 12, 14, 18, 30, 0, tzinfo=timezone.utc)


def test_sensor_type_accepts_names_and_aliases() -> None:
    assert SensorType.from_value("pir") is SensorType.PIR
    assert SensorType.from_value("MOTION") is SensorType.PIR
    assert SensorType.from_value("mmWave") is SensorType.MMWAVE
    assert SensorType.from_value("radar") is SensorType.MMWAVE
    assert SensorType.from_value(SensorType.PIR) is SensorType.PIR


def test_sensor_type_rejects_unknown_name() -> None:
    with pytest.raises(ValueError, match="Unknown sensor type"):
        SensorType.from_value("temperature")


def test_fusion_mode_from_value() -> None:
    assert FusionMode.from_value("Strict") is FusionMode.STRICT
    assert FusionMode.from_value("standard") is FusionMode.STANDARD
    assert FusionMode.from_value("sensitive") is FusionMode.SENSITIVE
    with pytest.raises(ValueError, match="Unknown fusion mode"):
        FusionMode.from_value("always")


def test_reading_state_and_signature() -> None:
    reading = SensorReading(sensor="pir", active=True, timestamp=T)

    assert reading.state is SensorState.ACTIVE
    assert reading.signature == ("pir", True, T.isoformat())
    assert SensorReading(sensor="pir", active=False, timestamp=T).state is SensorState.INACTIVE


def test_reading_naive_timestamp_is_utc() -> None:
    reading = SensorReading(sensor="mmwave", active=False, timestamp=datetime(2026, 12, 14, 18, 30))

    assert reading.timestamp.tzinfo is timezone.utc


def test_reading_rejects_bad_confidence() -> None:
    with pytest.raises(SensorMessageError, match="confidence"):
        SensorReading(sensor="pir", active=True, timestamp=T, confidence=1.5)
    with pytest.raises(SensorMessageError, match="confidence"):
        SensorReading(sensor="pir", active=True, timestamp=T, confidence=float("nan"))


def test_reading_rejects_non_boolean_active() -> None:
    with pytest.raises(SensorMessageError, match="active"):
        SensorReading(sensor="pir", active="yes", timestamp=T)  # type: ignore[arg-type]


def test_reading_from_dict_uses_field_aliases() -> None:
    reading = SensorReading.from_dict(
        {"type": "radar", "state": "active", "ts": "2026-12-14T18:30:00Z", "confidence": 0.8},
        now=T,
    )

    assert reading.sensor is SensorType.MMWAVE
    assert reading.active is True
    assert reading.timestamp == T
    assert reading.confidence == pytest.approx(0.8)
    assert reading.received_at == T


def test_reading_from_dict_without_timestamp_uses_now() -> None:
    reading = SensorReading.from_dict({"sensor": "pir", "active": 1}, now=T)

    assert reading.timestamp == T
    assert reading.active is True


@pytest.mark.parametrize(
    "payload",
    [
        {"active": True},
        {"sensor": "pir"},
        {"sensor": "door", "active": True},
        {"sensor": "pir", "active": "maybe"},
        {"sensor": "pir", "active": True, "timestamp": "yesterday"},
    ],
)
def test_reading_from_dict_rejects_bad_payload(payload: dict[str, object]) -> None:
    with pytest.raises(SensorMessageError):
        SensorReading.from_dict(payload, now=T)


def test_parse_and_format_timestamp() -> None:
    assert format_timestamp(T) == "2026-12-14T18:30:00.000+00:00"
    assert parse_timestamp("2026-12-14T18:30:00Z") == T
    assert parse_timestamp("2026-12-14T18:30:00+00:00") == T
    with pytest.raises(SensorMessageError, match="Invalid ISO 8601"):
        parse_timestamp("not a time")
    with pytest.raises(SensorMessageError, match="ISO 8601"):
        parse_timestamp(None)


def test_ensure_aware_requires_datetime() -> None:
    with pytest.raises(SensorMessageError):
        ensure_aware("2026-12-14")


def test_snapshot_missing_sensor_is_unknown() -> None:
    snapshot = SensorSnapshot(
        timestamp=T,
        health={
            SensorType.PIR: SensorHealth(
                sensor=SensorType.PIR,
                status=SensorStatus.UNAVAILABLE,
                available=False,
                state=SensorState.UNKNOWN,
            )
        },
    )

    assert snapshot.pir_state is SensorState.UNKNOWN
    assert snapshot.mmwave_state is SensorState.UNKNOWN
    assert snapshot.status(SensorType.MMWAVE) is SensorStatus.UNAVAILABLE
    assert snapshot.freshest_age_seconds is None


def test_snapshot_freshest_age() -> None:
    snapshot = SensorSnapshot(
        timestamp=T,
        health={
            SensorType.PIR: SensorHealth(
                sensor=SensorType.PIR,
                status=SensorStatus.OK,
                available=True,
                state=SensorState.ACTIVE,
                age_seconds=0.4,
            ),
            SensorType.MMWAVE: SensorHealth(
                sensor=SensorType.MMWAVE,
                status=SensorStatus.OK,
                available=True,
                state=SensorState.INACTIVE,
                age_seconds=0.2,
            ),
        },
    )

    assert snapshot.freshest_age_seconds == pytest.approx(0.2)
    assert "pir" in snapshot.to_dict()["sensors"]


def test_sensor_error_dict() -> None:
    error = SensorError(code="stale_reading", message="old", sensor="pir", timestamp=format_timestamp(T))

    assert error.to_dict()["sensor"] == "pir"
    assert error.to_dict()["code"] == "stale_reading"
    with pytest.raises(ValueError, match="must not be empty"):
        SensorError(code="", message="x")


def test_fusion_decision_dict() -> None:
    decision = FusionDecision(
        wake_camera=True,
        action="wake",
        mode="strict",
        pir_state="active",
        mmwave_state="active",
        reason="strict_agreement",
        sensor_reason="strict_agreement",
        confidence=1.0,
        agreement=True,
        timestamp=format_timestamp(T),
        decision_latency_ms=0.05,
    )

    payload = decision.to_dict()
    assert payload["wake_camera"] is True
    assert payload["sleep_camera"] is False
    assert payload["agreement"] is True
    assert payload["mode"] == "strict"
    assert payload["decision_latency_ms"] == pytest.approx(0.05)
    assert payload["pir_state"] == "active"


def test_sensor_health_dict_marks_unavailable() -> None:
    health = SensorHealth(
        sensor=SensorType.PIR,
        status=SensorStatus.DISCONNECTED,
        available=False,
        state=SensorState.UNKNOWN,
        age_seconds=None,
        error_count=2,
        last_error=SensorError(code="sensor_disconnected", message="cable pulled"),
    )

    payload = health.to_dict()
    assert payload["available"] is False
    assert payload["state"] == "unknown"
    assert payload["error_count"] == 2
    assert payload["last_error"]["code"] == "sensor_disconnected"


def test_reading_to_dict_has_no_pixels_or_identity() -> None:
    payload = SensorReading(
        sensor="mmwave", active=True, timestamp=T, confidence=0.5, received_at=T + timedelta(seconds=1)
    ).to_dict()

    assert set(payload) == {
        "sensor",
        "active",
        "state",
        "timestamp",
        "received_at",
        "confidence",
        "status",
    }
    assert "image" not in payload
