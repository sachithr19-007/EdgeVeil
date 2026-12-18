"""Unit tests for the sensor processor (EdgeVeil Module 4)."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

AI_ENGINE_DIR = Path(__file__).resolve().parents[1]
if str(AI_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_ENGINE_DIR))

from config import SensorFusionConfig  # noqa: E402
from sensor_fusion.sensor_models import (  # noqa: E402
    SensorFusionError,
    SensorReading,
    SensorState,
    SensorStatus,
    SensorType,
)
from sensor_fusion.sensor_processor import SensorProcessor  # noqa: E402

T = datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)


def reading(
    sensor: str = "pir",
    active: bool = True,
    offset: float = 0.0,
    confidence: float | None = None,
) -> SensorReading:
    return SensorReading(
        sensor=SensorType.from_value(sensor),
        active=active,
        timestamp=T + timedelta(seconds=offset),
        confidence=confidence,
    )


@pytest.fixture()
def processor() -> SensorProcessor:
    return SensorProcessor(
        SensorFusionConfig(stale_reading_seconds=5.0, sensor_timeout_seconds=10.0),
        clock=lambda: T,
    )


def test_accepts_valid_reading(processor: SensorProcessor) -> None:
    outcome = processor.ingest(reading(), now=T)

    assert outcome.accepted is True
    assert outcome.reason == "accepted"
    assert processor.state("pir", now=T) is SensorState.ACTIVE
    assert processor.stats.accepted == 1
    assert processor.stats.accepted_by_sensor["pir"] == 1


def test_rejects_stale_reading(processor: SensorProcessor) -> None:
    outcome = processor.ingest(reading(offset=-6), now=T)

    assert outcome.accepted is False
    assert outcome.reason == "stale"
    assert outcome.error is not None
    assert outcome.error.code == "stale_reading"
    assert processor.state("pir", now=T) is SensorState.UNKNOWN
    assert processor.stats.rejected_stale == 1


def test_rejects_future_timestamp(processor: SensorProcessor) -> None:
    outcome = processor.ingest(reading(offset=30), now=T)

    assert outcome.accepted is False
    assert outcome.reason == "future"
    assert processor.stats.rejected_future == 1


def test_rejects_duplicate_reading(processor: SensorProcessor) -> None:
    assert processor.ingest(reading(), now=T).accepted is True

    duplicate = processor.ingest(reading(), now=T + timedelta(seconds=0.05))

    assert duplicate.accepted is False
    assert duplicate.reason == "duplicate"
    assert processor.stats.rejected_duplicate == 1
    assert processor.stats.accepted == 1


def test_same_value_with_new_timestamp_is_not_a_duplicate(processor: SensorProcessor) -> None:
    processor.ingest(reading(), now=T)
    outcome = processor.ingest(reading(offset=1), now=T + timedelta(seconds=1))

    assert outcome.accepted is True
    assert processor.stats.accepted == 2


def test_sensor_timeout_is_unknown_not_inactive(processor: SensorProcessor) -> None:
    processor.ingest(reading(active=False), now=T)

    health = processor.health("pir", now=T + timedelta(seconds=11))

    assert health.status is SensorStatus.TIMEOUT
    assert health.state is SensorState.UNKNOWN
    assert health.available is False
    assert processor.stats.timeouts_observed >= 1


def test_stale_health_is_unknown(processor: SensorProcessor) -> None:
    processor.ingest(reading(active=True), now=T)

    health = processor.health("pir", now=T + timedelta(seconds=6))

    assert health.status is SensorStatus.STALE
    assert health.state is SensorState.UNKNOWN
    assert health.available is True
    assert health.age_seconds == pytest.approx(6.0)


def test_missing_sensor_is_unavailable_and_unknown(processor: SensorProcessor) -> None:
    health = processor.health("mmwave", now=T)

    assert health.status is SensorStatus.UNAVAILABLE
    assert health.available is False
    assert health.state is SensorState.UNKNOWN
    assert processor.state("mmwave", now=T) is SensorState.UNKNOWN


def test_disconnected_sensor_is_unknown_and_reading_rejected(processor: SensorProcessor) -> None:
    error = processor.set_connected("mmwave", False, reason="cable pulled")

    assert error is not None
    assert processor.state("mmwave", now=T) is SensorState.UNKNOWN
    assert processor.health("mmwave", now=T).status is SensorStatus.DISCONNECTED

    outcome = processor.ingest(reading("mmwave"), now=T)

    assert outcome.accepted is False
    assert outcome.reason == "disconnected"
    assert processor.stats.rejected_disconnected == 1


def test_reconnect_accepts_readings_again(processor: SensorProcessor) -> None:
    processor.set_connected("pir", False)
    processor.set_connected("pir", True)

    outcome = processor.ingest(reading(), now=T)

    assert outcome.accepted is True
    assert processor.state("pir", now=T) is SensorState.ACTIVE


def test_snapshot_holds_both_sensors(processor: SensorProcessor) -> None:
    processor.ingest(reading("pir", True), now=T)
    processor.ingest(reading("mmwave", False), now=T)

    snapshot = processor.snapshot(now=T)

    assert snapshot.pir_state is SensorState.ACTIVE
    assert snapshot.mmwave_state is SensorState.INACTIVE
    assert snapshot.status("pir") is SensorStatus.OK


def test_invalid_payload_is_rejected_not_raised(processor: SensorProcessor) -> None:
    outcome = processor.ingest_payload({"sensor": "pir", "active": "perhaps"}, now=T)

    assert outcome.accepted is False
    assert outcome.reason == "invalid"
    assert processor.stats.rejected_invalid == 1
    assert processor.stats.sensor_errors == 1


def test_valid_payload_is_accepted(processor: SensorProcessor) -> None:
    outcome = processor.ingest_payload(
        {"sensor": "mmwave", "active": True, "timestamp": T.isoformat()}, now=T
    )

    assert outcome.accepted is True
    assert processor.state("mmwave", now=T) is SensorState.ACTIVE


def test_ingest_rejects_wrong_type(processor: SensorProcessor) -> None:
    with pytest.raises(SensorFusionError, match="SensorReading"):
        processor.ingest({"sensor": "pir"})  # type: ignore[arg-type]


def test_stats_report_counts(processor: SensorProcessor) -> None:
    processor.ingest(reading(), now=T)
    processor.ingest(reading(), now=T)
    processor.ingest(reading(offset=-60, active=False), now=T)
    processor.ingest_payload({"bad": "payload"}, now=T)
    processor.set_connected("mmwave", False)

    stats = processor.stats.to_dict()

    assert stats["messages_received"] == 4
    assert stats["accepted"] == 1
    assert stats["rejected_duplicate"] == 1
    assert stats["rejected_stale"] == 1
    assert stats["rejected_invalid"] == 1
    assert stats["rejected_total"] == 3
    assert stats["sensor_errors"] >= 3


def test_reset_clears_state(processor: SensorProcessor) -> None:
    processor.ingest(reading(), now=T)
    processor.set_connected("pir", False)

    processor.reset()

    assert processor.state("pir", now=T) is SensorState.UNKNOWN
    assert processor.stats.accepted == 0
    assert processor.is_connected("pir") is True


def test_record_error_increments_counters(processor: SensorProcessor) -> None:
    from sensor_fusion.sensor_models import SensorError

    processor.record_error(SensorError(code="serial_error", message="port closed", sensor="pir"))

    health = processor.health("pir", now=T)
    assert health.error_count == 1
    assert health.last_error is not None
    assert processor.stats.sensor_errors == 1
