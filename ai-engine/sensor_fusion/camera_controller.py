"""Camera control interface for EdgeVeil Module 4.

The fusion engine never touches hardware. It only calls ``wake_camera()`` and
``sleep_camera()`` on a controller. That keeps the fusion logic testable on
Windows and makes the Raspberry Pi step a separate, small piece.

Three controllers are available:

* ``MockCameraController`` - records every wake and sleep. Used by tests and by
  the simulator.
* ``RaspberryPiCameraController`` - placeholder. It raises ``NotImplementedError``
  until the real camera service and GPIO wiring are added.
* Your own subclass of ``CameraController`` - for example one that calls
  ``rpicam-still`` or a systemd unit.

No GPIO library is imported on Windows.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional

from sensor_fusion.sensor_models import FusionDecision, format_timestamp

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class CameraEvent:
    """One recorded camera state change."""

    action: str
    timestamp: str
    reason: str = ""
    mode: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "timestamp": self.timestamp,
            "reason": self.reason,
            "mode": self.mode,
        }


def _now_timestamp() -> str:
    return format_timestamp(datetime.now(timezone.utc))


class CameraController(ABC):
    """Interface between a fusion decision and the camera."""

    def __init__(self) -> None:
        self._awake = False

    @property
    def is_awake(self) -> bool:
        return self._awake

    @abstractmethod
    def wake_camera(self, reason: str = "", timestamp: Optional[str] = None) -> Optional[CameraEvent]:
        """Turn the camera on. Return an event, or None when already awake."""

    @abstractmethod
    def sleep_camera(self, reason: str = "", timestamp: Optional[str] = None) -> Optional[CameraEvent]:
        """Turn the camera off. Return an event, or None when already asleep."""

    def apply_decision(self, decision: FusionDecision) -> Optional[CameraEvent]:
        """Apply the action of one fusion decision."""
        if decision.action == "wake":
            return self.wake_camera(decision.reason, decision.timestamp)
        if decision.action == "sleep":
            return self.sleep_camera(decision.reason, decision.timestamp)
        return None

    def close(self) -> None:
        """Release hardware handles. The base class has nothing to release."""


class MockCameraController(CameraController):
    """Camera controller for tests and simulation. Records every event."""

    def __init__(self, awake: bool = False) -> None:
        super().__init__()
        self._awake = bool(awake)
        self.events: list[CameraEvent] = []

    def wake_camera(self, reason: str = "", timestamp: Optional[str] = None) -> Optional[CameraEvent]:
        if self._awake:
            return None
        self._awake = True
        event = CameraEvent(action="wake", timestamp=timestamp or _now_timestamp(), reason=reason)
        self.events.append(event)
        LOGGER.debug("Mock camera woke: %s", reason)
        return event

    def sleep_camera(self, reason: str = "", timestamp: Optional[str] = None) -> Optional[CameraEvent]:
        if not self._awake:
            return None
        self._awake = False
        event = CameraEvent(action="sleep", timestamp=timestamp or _now_timestamp(), reason=reason)
        self.events.append(event)
        LOGGER.debug("Mock camera slept: %s", reason)
        return event

    @property
    def wake_count(self) -> int:
        return sum(1 for event in self.events if event.action == "wake")

    @property
    def sleep_count(self) -> int:
        return sum(1 for event in self.events if event.action == "sleep")

    def reset(self) -> None:
        self.events.clear()
        self._awake = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "awake": bool(self._awake),
            "wake_count": self.wake_count,
            "sleep_count": self.sleep_count,
            "events": [event.to_dict() for event in self.events],
        }


class RaspberryPiCameraController(CameraController):
    """Placeholder for the Raspberry Pi camera.

    The Pi side is not built yet. Wake and sleep raise ``NotImplementedError``
    with the steps that are still missing, so a hardware run fails loudly
    instead of pretending the camera changed state.

    The future implementation should:
        1. Start or stop the camera capture process (``rpicam-vid`` or a systemd
           unit) instead of writing GPIO pins from Python.
        2. Confirm the change, for example by checking that frames arrive.
        3. Keep the camera asleep by default, so no frame is captured without a
           sensor decision.
    """

    def __init__(self, camera_command: Optional[str] = None) -> None:
        super().__init__()
        self.camera_command = camera_command

    def wake_camera(self, reason: str = "", timestamp: Optional[str] = None) -> Optional[CameraEvent]:
        raise NotImplementedError(
            "RaspberryPiCameraController is a placeholder. Implement the camera "
            "process start here before running on the Pi. Fusion decisions are "
            "available and tested with MockCameraController."
        )

    def sleep_camera(self, reason: str = "", timestamp: Optional[str] = None) -> Optional[CameraEvent]:
        raise NotImplementedError(
            "RaspberryPiCameraController is a placeholder. Implement the camera "
            "process stop here before running on the Pi."
        )
