"""Unit tests for the camera controllers (EdgeVeil Module 4)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

AI_ENGINE_DIR = Path(__file__).resolve().parents[1]
if str(AI_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_ENGINE_DIR))

from sensor_fusion.camera_controller import (  # noqa: E402
    CameraController,
    MockCameraController,
    RaspberryPiCameraController,
)
from sensor_fusion.fusion_utils import apply_fusion_decision  # noqa: E402
from sensor_fusion.sensor_models import FusionDecision  # noqa: E402

STAMP = "2026-12-14T18:30:00.000+00:00"


def decision(action: str, reason: str = "test") -> FusionDecision:
    return FusionDecision(
        wake_camera=action in {"wake", "keep_awake"},
        sleep_camera=action == "sleep",
        action=action,
        mode="standard",
        pir_state="active",
        mmwave_state="inactive",
        reason=reason,
        sensor_reason=reason,
        confidence=0.6,
        agreement=False,
        timestamp=STAMP,
    )


def test_mock_starts_asleep() -> None:
    camera = MockCameraController()

    assert isinstance(camera, CameraController)
    assert camera.is_awake is False
    assert camera.events == []


def test_mock_wake_records_event_once() -> None:
    camera = MockCameraController()

    event = camera.wake_camera("both_sensors_agree", STAMP)
    second = camera.wake_camera("again", STAMP)

    assert event is not None
    assert event.action == "wake"
    assert event.timestamp == STAMP
    assert second is None
    assert camera.is_awake is True
    assert camera.wake_count == 1
    assert len(camera.events) == 1


def test_mock_sleep_records_event_once() -> None:
    camera = MockCameraController(awake=True)

    event = camera.sleep_camera("no_activity", STAMP)
    second = camera.sleep_camera("again", STAMP)

    assert event is not None
    assert event.action == "sleep"
    assert second is None
    assert camera.is_awake is False
    assert camera.sleep_count == 1


def test_apply_decision_wakes_and_sleeps() -> None:
    camera = MockCameraController()

    assert apply_fusion_decision(decision("wake", "strict_agreement"), camera) is not None
    assert camera.is_awake is True
    assert apply_fusion_decision(decision("keep_awake"), camera) is None
    assert apply_fusion_decision(decision("sleep", "camera_hold"), camera) is not None
    assert camera.is_awake is False
    assert camera.wake_count == 1
    assert camera.sleep_count == 1


def test_apply_decision_ignores_hold() -> None:
    camera = MockCameraController()

    assert camera.apply_decision(decision("stay_asleep")) is None
    assert camera.events == []


def test_reset_clears_events() -> None:
    camera = MockCameraController()
    camera.wake_camera("test", STAMP)

    camera.reset()

    assert camera.events == []
    assert camera.is_awake is False


def test_to_dict_reports_counts() -> None:
    camera = MockCameraController()
    camera.wake_camera("test", STAMP)
    camera.sleep_camera("test", STAMP)

    payload = camera.to_dict()

    assert payload["wake_count"] == 1
    assert payload["sleep_count"] == 1
    assert payload["awake"] is False
    assert payload["events"][0]["action"] == "wake"


def test_raspberry_pi_controller_is_a_placeholder() -> None:
    camera = RaspberryPiCameraController()

    with pytest.raises(NotImplementedError, match="placeholder"):
        camera.wake_camera("test", STAMP)
    with pytest.raises(NotImplementedError, match="placeholder"):
        camera.sleep_camera("test", STAMP)
    assert camera.is_awake is False
