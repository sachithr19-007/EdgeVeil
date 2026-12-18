"""Fusion logic for EdgeVeil Module 4.

The engine takes one ``SensorSnapshot`` and returns one ``FusionDecision``. It is
deterministic: give it the same states and the same ``now``, and it returns the
same decision. That is what makes the tests and the simulator reproducible.

Modes:

* ``strict``    - wake only when both sensors report activity and their
                  activations are inside ``agreement_window_seconds``.
* ``standard``  - wake when both sensors agree. A single sensor starts a
                  ``confirmation_window_seconds`` timer. When the timer runs out,
                  ``standard_fallback_to_single_sensor`` decides whether the
                  camera wakes anyway.
* ``sensitive`` - wake as soon as either sensor reports activity.

A camera that is awake stays awake for ``camera_hold_seconds`` after the last
activity, so a short gap between two people does not stop and restart capture.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta
from typing import Any, Optional

from config import SensorFusionConfig
from sensor_fusion.camera_controller import CameraController
from sensor_fusion.sensor_models import (
    FusionDecision,
    FusionMode,
    FusionStats,
    SensorSnapshot,
    SensorState,
    SensorType,
    ensure_aware,
    format_timestamp,
)

LOGGER = logging.getLogger(__name__)

# Reasons that can appear in a decision.
REASON_AGREEMENT = "both_sensors_agree"
REASON_STRICT = "strict_agreement"
REASON_STRICT_WINDOW_EXPIRED = "strict_agreement_window_expired"
REASON_WAITING = "waiting_for_second_sensor"
REASON_AWAITING_CONFIRMATION = "awaiting_confirmation"
REASON_FALLBACK = "standard_single_sensor_fallback"
REASON_CONFIRMATION_EXPIRED = "standard_confirmation_expired"
REASON_SENSITIVE_BOTH = "sensitive_both_sensors"
REASON_SENSITIVE_ONE = "sensitive_single_sensor"
REASON_NO_ACTIVITY = "no_activity"
REASON_NO_DATA = "no_sensor_data"
REASON_HOLD = "camera_hold"


class FusionEngine:
    """Combine the two sensor states into camera wake and sleep decisions.

    Args:
        config: Timing windows, mode and confidence weights.
        camera_controller: Optional controller. When given, the engine applies
            every wake or sleep transition to it.
    """

    def __init__(
        self,
        config: Optional[SensorFusionConfig] = None,
        camera_controller: Optional[CameraController] = None,
    ) -> None:
        self.config = config or SensorFusionConfig.from_env()
        self.mode = FusionMode.from_value(self.config.fusion_mode)
        self.camera = camera_controller
        self.stats = FusionStats()
        self.last_decision: Optional[FusionDecision] = None
        self._active_since: dict[SensorType, Optional[datetime]] = {
            sensor: None for sensor in SensorType
        }
        self._pending_since: Optional[datetime] = None
        self._awake = False
        self._awake_until: Optional[datetime] = None

    # ------------------------------------------------------------------ #
    # State
    # ------------------------------------------------------------------ #
    @property
    def is_awake(self) -> bool:
        return self._awake

    @property
    def agreement_window_seconds(self) -> float:
        return self.config.agreement_window_seconds

    def reset(self) -> None:
        """Forget timing state and counters."""
        self._active_since = {sensor: None for sensor in SensorType}
        self._pending_since = None
        self._awake = False
        self._awake_until = None
        self.stats = FusionStats()
        self.last_decision = None

    # ------------------------------------------------------------------ #
    # Decision
    # ------------------------------------------------------------------ #
    def evaluate(
        self, snapshot: SensorSnapshot, now: Optional[datetime] = None
    ) -> FusionDecision:
        """Compute one decision from a snapshot and apply it to the camera."""
        started = time.perf_counter()
        moment = ensure_aware(now or snapshot.timestamp)
        pir_state = snapshot.state(SensorType.PIR)
        mmwave_state = snapshot.state(SensorType.MMWAVE)
        self._track_activation(SensorType.PIR, pir_state, moment)
        self._track_activation(SensorType.MMWAVE, mmwave_state, moment)

        trigger, sensor_reason, confidence, agreement = self._sensor_trigger(
            pir_state, mmwave_state, moment
        )

        self.stats.decisions += 1
        if agreement:
            self.stats.agreements += 1
        if pir_state is SensorState.ACTIVE or mmwave_state is SensorState.ACTIVE:
            self.stats.active_decisions += 1

        if trigger:
            self._awake_until = moment + timedelta(seconds=self.config.camera_hold_seconds)

        holding = bool(
            not trigger
            and self._awake_until is not None
            and moment <= self._awake_until
        )
        wake = trigger or holding
        if not wake:
            self._awake_until = None

        if wake and not self._awake:
            action = "wake"
        elif wake:
            action = "keep_awake"
        elif self._awake:
            action = "sleep"
        else:
            action = "stay_asleep"

        self._awake = wake
        if action == "wake":
            self.stats.wake_commands += 1
        elif action == "sleep":
            self.stats.sleep_commands += 1

        latency_ms = (time.perf_counter() - started) * 1000.0
        self.stats.latency_total_ms += latency_ms

        freshest_age = snapshot.freshest_age_seconds
        decision = FusionDecision(
            wake_camera=wake,
            sleep_camera=action == "sleep",
            action=action,
            mode=self.mode.value,
            pir_state=pir_state.value,
            mmwave_state=mmwave_state.value,
            reason=REASON_HOLD if holding else sensor_reason,
            sensor_reason=sensor_reason,
            confidence=confidence,
            agreement=agreement,
            timestamp=format_timestamp(moment),
            sensor_health=tuple(
                snapshot.health[sensor].to_dict()
                for sensor in SensorType
                if sensor in snapshot.health
            ),
            decision_latency_ms=latency_ms,
            sensor_age_ms=None if freshest_age is None else freshest_age * 1000.0,
            holding=holding,
        )
        self.last_decision = decision

        if action in {"wake", "sleep"}:
            LOGGER.info("Camera %s: %s (mode=%s).", action, decision.reason, decision.mode)
        if self.camera is not None:
            self.camera.apply_decision(decision)

        return decision

    # ------------------------------------------------------------------ #
    # Internal logic
    # ------------------------------------------------------------------ #
    def _track_activation(
        self, sensor: SensorType, state: SensorState, moment: datetime
    ) -> None:
        if state is SensorState.ACTIVE:
            if self._active_since[sensor] is None:
                self._active_since[sensor] = moment
        else:
            self._active_since[sensor] = None

    def _agreement_delta_seconds(self) -> Optional[float]:
        pir_since = self._active_since[SensorType.PIR]
        mmwave_since = self._active_since[SensorType.MMWAVE]
        if pir_since is None or mmwave_since is None:
            return None
        return abs((pir_since - mmwave_since).total_seconds())

    def _sensor_trigger(
        self,
        pir_state: SensorState,
        mmwave_state: SensorState,
        moment: datetime,
    ) -> tuple[bool, str, float, Optional[bool]]:
        """Return (trigger, reason, confidence, agreement)."""
        pir_on = pir_state is SensorState.ACTIVE
        mmwave_on = mmwave_state is SensorState.ACTIVE
        any_known = (
            pir_state is not SensorState.UNKNOWN or mmwave_state is not SensorState.UNKNOWN
        )
        both_on = pir_on and mmwave_on
        agreement_confidence = float(self.config.agreement_confidence)
        single_confidence = float(self.config.single_sensor_confidence)

        if self.mode is FusionMode.SENSITIVE:
            if both_on:
                return True, REASON_SENSITIVE_BOTH, agreement_confidence, True
            if pir_on or mmwave_on:
                return True, REASON_SENSITIVE_ONE, single_confidence, False
            if not any_known:
                return False, REASON_NO_DATA, 0.0, None
            return False, REASON_NO_ACTIVITY, 0.0, False

        if self.mode is FusionMode.STRICT:
            if both_on:
                delta = self._agreement_delta_seconds()
                if delta is not None and delta <= self.config.agreement_window_seconds:
                    return True, REASON_STRICT, agreement_confidence, True
                return False, REASON_STRICT_WINDOW_EXPIRED, 0.0, False
            if not any_known:
                return False, REASON_NO_DATA, 0.0, None
            if pir_on or mmwave_on:
                return False, REASON_WAITING, 0.0, False
            return False, REASON_NO_ACTIVITY, 0.0, False

        # STANDARD
        if both_on:
            self._pending_since = None
            return True, REASON_AGREEMENT, agreement_confidence, True
        if pir_on or mmwave_on:
            if self._pending_since is None:
                self._pending_since = moment
            elapsed = (moment - self._pending_since).total_seconds()
            if elapsed >= self.config.confirmation_window_seconds:
                if self.config.standard_fallback_to_single_sensor:
                    return True, REASON_FALLBACK, single_confidence, False
                return False, REASON_CONFIRMATION_EXPIRED, 0.0, False
            return False, REASON_AWAITING_CONFIRMATION, 0.0, False
        self._pending_since = None
        if not any_known:
            return False, REASON_NO_DATA, 0.0, None
        return False, REASON_NO_ACTIVITY, 0.0, False

    # ------------------------------------------------------------------ #
    # Reports
    # ------------------------------------------------------------------ #
    def stats_dict(self) -> dict[str, Any]:
        payload = self.stats.to_dict()
        payload["mode"] = self.mode.value
        payload["awake"] = self._awake
        payload["active_since_seconds"] = {
            sensor.value: (
                format_timestamp(moment) if moment else None
            )
            for sensor, moment in self._active_since.items()
        }
        return payload
