"""Unit tests for the fusion engine (EdgeVeil Module 4).

Every test uses a fixed clock and hand-built snapshots, so no test waits.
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
from sensor_fusion.camera_controller import MockCameraController  # noqa: E402
from sensor_fusion.fusion_engine import FusionEngine  # noqa: E402
from sensor_fusion.sensor_models import (  # noqa: E402
    SensorHealth,
    SensorSnapshot,
    SensorState,
    SensorStatus,
    SensorType,
)

T = datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)
ACTIVE = SensorState.ACTIVE
INACTIVE = SensorState.INACTIVE
UNKNOWN = SensorState.UNKNOWN


def snapshot(pir: SensorState, mmwave: SensorState, seconds: float = 0.0) -> SensorSnapshot:
    moment = T + timedelta(seconds=seconds)
    health = {}
    for sensor, state in ((SensorType.PIR, pir), (SensorType.MMWAVE, mmwave)):
        status = SensorStatus.OK if state is not UNKNOWN else SensorStatus.UNAVAILABLE
        health[sensor] = SensorHealth(
            sensor=sensor,
            status=status,
            available=state is not UNKNOWN,
            state=state,
            age_seconds=0.05,
        )
    return SensorSnapshot(timestamp=moment, health=health)


def engine(mode: str = "strict", camera: MockCameraController | None = None, **kwargs: object) -> FusionEngine:
    config = SensorFusionConfig(
        fusion_mode=mode,
        agreement_window_seconds=3.0,
        confirmation_window_seconds=2.0,
        camera_hold_seconds=10.0,
        **kwargs,  # type: ignore[arg-type]
    )
    return FusionEngine(config, camera_controller=camera)


# --------------------------------------------------------------------------- #
# Strict mode
# --------------------------------------------------------------------------- #
def test_strict_both_active_wakes() -> None:
    decision = engine("strict").evaluate(snapshot(ACTIVE, ACTIVE))

    assert decision.wake_camera is True
    assert decision.action == "wake"
    assert decision.reason == "strict_agreement"
    assert decision.agreement is True
    assert decision.confidence == pytest.approx(1.0)
    assert decision.mode == "strict"


def test_strict_single_sensor_does_not_wake() -> None:
    decision = engine("strict").evaluate(snapshot(ACTIVE, INACTIVE))

    assert decision.wake_camera is False
    assert decision.reason == "waiting_for_second_sensor"


def test_strict_agreement_inside_window_wakes() -> None:
    fusion = engine("strict")
    fusion.evaluate(snapshot(ACTIVE, INACTIVE, 0.0))

    decision = fusion.evaluate(snapshot(ACTIVE, ACTIVE, 2.0))

    assert decision.wake_camera is True
    assert decision.reason == "strict_agreement"


def test_strict_agreement_outside_window_does_not_wake() -> None:
    fusion = engine("strict")
    fusion.evaluate(snapshot(ACTIVE, INACTIVE, 0.0))

    decision = fusion.evaluate(snapshot(ACTIVE, ACTIVE, 5.0))

    assert decision.wake_camera is False
    assert decision.reason == "strict_agreement_window_expired"


def test_strict_with_unknown_sensor_does_not_wake() -> None:
    decision = engine("strict").evaluate(snapshot(UNKNOWN, ACTIVE))

    assert decision.wake_camera is False
    assert decision.reason == "waiting_for_second_sensor"


# --------------------------------------------------------------------------- #
# Standard mode
# --------------------------------------------------------------------------- #
def test_standard_both_active_wakes_at_once() -> None:
    decision = engine("standard").evaluate(snapshot(ACTIVE, ACTIVE))

    assert decision.wake_camera is True
    assert decision.reason == "both_sensors_agree"
    assert decision.agreement is True


def test_standard_waits_for_confirmation() -> None:
    fusion = engine("standard")
    decision = fusion.evaluate(snapshot(ACTIVE, INACTIVE, 0.0))

    assert decision.wake_camera is False
    assert decision.reason == "awaiting_confirmation"

    decision = fusion.evaluate(snapshot(ACTIVE, INACTIVE, 1.9))
    assert decision.wake_camera is False

    decision = fusion.evaluate(snapshot(ACTIVE, ACTIVE, 2.0))
    assert decision.wake_camera is True
    assert decision.reason == "both_sensors_agree"


def test_standard_fallback_wakes_after_confirmation_window() -> None:
    fusion = engine("standard")
    fusion.evaluate(snapshot(ACTIVE, INACTIVE, 0.0))

    decision = fusion.evaluate(snapshot(ACTIVE, INACTIVE, 2.0))

    assert decision.wake_camera is True
    assert decision.reason == "standard_single_sensor_fallback"
    assert decision.agreement is False
    assert decision.confidence == pytest.approx(0.6)


def test_standard_without_fallback_stays_asleep() -> None:
    fusion = engine("standard", standard_fallback_to_single_sensor=False)
    fusion.evaluate(snapshot(INACTIVE, ACTIVE, 0.0))

    decision = fusion.evaluate(snapshot(INACTIVE, ACTIVE, 5.0))

    assert decision.wake_camera is False
    assert decision.reason == "standard_confirmation_expired"


# --------------------------------------------------------------------------- #
# Sensitive mode
# --------------------------------------------------------------------------- #
def test_sensitive_either_sensor_wakes() -> None:
    fusion = engine("sensitive")

    assert fusion.evaluate(snapshot(ACTIVE, INACTIVE)).wake_camera is True
    fusion.reset()
    assert fusion.evaluate(snapshot(INACTIVE, ACTIVE)).wake_camera is True


def test_sensitive_single_sensor_has_lower_confidence() -> None:
    decision = engine("sensitive").evaluate(snapshot(INACTIVE, ACTIVE))

    assert decision.reason == "sensitive_single_sensor"
    assert decision.agreement is False
    assert decision.confidence == pytest.approx(0.6)


def test_sensitive_both_sensors_is_agreement() -> None:
    decision = engine("sensitive").evaluate(snapshot(ACTIVE, ACTIVE))

    assert decision.reason == "sensitive_both_sensors"
    assert decision.agreement is True


# --------------------------------------------------------------------------- #
# No data and camera hold
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("mode", ["strict", "standard", "sensitive"])
def test_no_sensor_data_does_not_wake(mode: str) -> None:
    decision = engine(mode).evaluate(snapshot(UNKNOWN, UNKNOWN))

    assert decision.wake_camera is False
    assert decision.reason == "no_sensor_data"
    assert decision.agreement is None


@pytest.mark.parametrize("mode", ["strict", "standard", "sensitive"])
def test_inactive_sensors_never_wake(mode: str) -> None:
    decision = engine(mode).evaluate(snapshot(INACTIVE, INACTIVE))

    assert decision.wake_camera is False
    assert decision.reason == "no_activity"


def test_camera_hold_keeps_camera_awake_then_sleeps() -> None:
    camera = MockCameraController()
    fusion = engine("sensitive", camera=camera)

    assert fusion.evaluate(snapshot(ACTIVE, ACTIVE, 0.0)).action == "wake"
    assert fusion.evaluate(snapshot(ACTIVE, ACTIVE, 0.1)).action == "keep_awake"

    hold = fusion.evaluate(snapshot(INACTIVE, INACTIVE, 3.0))
    assert hold.wake_camera is True
    assert hold.holding is True
    assert hold.reason == "camera_hold"
    assert hold.sensor_reason == "no_activity"

    sleeping = fusion.evaluate(snapshot(INACTIVE, INACTIVE, 10.2))
    assert sleeping.wake_camera is False
    assert sleeping.action == "sleep"
    assert sleeping.sleep_camera is True
    assert fusion.is_awake is False


def test_camera_events_are_recorded() -> None:
    camera = MockCameraController()
    fusion = engine("sensitive", camera=camera)

    fusion.evaluate(snapshot(ACTIVE, INACTIVE, 0.0))
    fusion.evaluate(snapshot(ACTIVE, INACTIVE, 1.0))
    fusion.evaluate(snapshot(INACTIVE, INACTIVE, 11.2))

    assert camera.wake_count == 1
    assert camera.sleep_count == 1
    assert [event.action for event in camera.events] == ["wake", "sleep"]
    assert camera.events[0].reason == "sensitive_single_sensor"
    assert camera.events[1].timestamp.endswith("+00:00")


def test_decision_reports_health_and_latency() -> None:
    decision = engine("standard").evaluate(snapshot(ACTIVE, ACTIVE))

    payload = decision.to_dict()
    assert payload["decision_latency_ms"] >= 0.0
    assert payload["sensor_age_ms"] == pytest.approx(50.0)
    assert len(payload["sensor_health"]) == 2
    assert {entry["sensor"] for entry in payload["sensor_health"]} == {"pir", "mmwave"}
    assert payload["pir_state"] == "active"
    assert payload["mmwave_state"] == "active"


def test_fusion_stats_count_agreement() -> None:
    fusion = engine("strict")
    fusion.evaluate(snapshot(ACTIVE, ACTIVE))
    fusion.evaluate(snapshot(ACTIVE, INACTIVE, 4.0))
    fusion.evaluate(snapshot(INACTIVE, INACTIVE, 6.0))

    stats = fusion.stats_dict()

    assert stats["decisions"] == 3
    assert stats["agreements"] == 1
    assert stats["active_decisions"] == 2
    assert stats["agreement_rate"] == pytest.approx(0.5)
    assert stats["wake_commands"] == 1
    assert stats["mode"] == "strict"


def test_reset_clears_timing_state() -> None:
    camera = MockCameraController()
    fusion = engine("strict", camera=camera)
    fusion.evaluate(snapshot(ACTIVE, ACTIVE))

    fusion.reset()

    assert fusion.is_awake is False
    assert fusion.stats.decisions == 0
    decision = fusion.evaluate(snapshot(ACTIVE, ACTIVE))
    assert decision.action == "wake"


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def test_invalid_mode_is_rejected_by_config() -> None:
    with pytest.raises(ValueError, match="fusion_mode"):
        SensorFusionConfig(fusion_mode="always")


def test_stale_threshold_must_not_exceed_timeout() -> None:
    with pytest.raises(ValueError, match="stale_reading_seconds"):
        SensorFusionConfig(stale_reading_seconds=20.0, sensor_timeout_seconds=10.0)


def test_negative_window_is_rejected() -> None:
    with pytest.raises(ValueError, match="agreement_window_seconds"):
        SensorFusionConfig(agreement_window_seconds=-1.0)


def test_config_reads_mode_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EDGEVEIL_FUSION_MODE", "Sensitive")
    monkeypatch.setenv("EDGEVEIL_AGREEMENT_WINDOW", "4.5")
    monkeypatch.setenv("EDGEVEIL_FUSION_FALLBACK", "0")

    config = SensorFusionConfig.from_env()

    assert config.fusion_mode == "sensitive"
    assert config.agreement_window_seconds == pytest.approx(4.5)
    assert config.standard_fallback_to_single_sensor is False
