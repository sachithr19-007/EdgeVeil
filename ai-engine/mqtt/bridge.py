"""Bridge from MQTT sensor messages to Module 4 sensor fusion (Module 9).

PIR and mmWave messages become Module 4 ``SensorReading`` records, pass through
``SensorProcessor`` (validation, stale checks, duplicate checks, timeouts) and
then feed ``FusionEngine``. Malformed or rejected messages never raise and never
must reach the fusion engine as false state.
"""

from __future__ import annotations

import json
from collections import deque
from datetime import datetime
from typing import Any, Mapping, Optional

from config import SensorFusionConfig
from mqtt.topics import MqttTopics
from sensor_fusion.fusion_engine import FusionEngine
from sensor_fusion.fusion_utils import parse_sensor_message
from sensor_fusion.sensor_models import (
    FusionDecision,
    SensorMessageError,
    SensorReading,
    SensorType,
)
from sensor_fusion.sensor_processor import IngestOutcome, SensorProcessor


_PIR_ALIASES = {"pir", "hc-sr501", "hc_sr501", "hcsr501", "motion", "pir_sensor"}
_MMWAVE_ALIASES = {"mmwave", "mm_wave", "mm-wave", "radar", "presence", "ld2410", "human_presence"}


def _normalize_sensor_payload(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    """Map ESP32 sensor payloads to the canonical Module 4 sensor form."""
    if not isinstance(payload, Mapping) or "sensor" not in payload:
        return payload
    data = dict(payload)
    raw_sensor = data.get("sensor")
    if raw_sensor is None:
        return payload
    sensor_key = str(raw_sensor).strip().lower()
    sensor = None
    if sensor_key in _PIR_ALIASES:
        sensor = "pir"
    elif sensor_key in _MMWAVE_ALIASES:
        sensor = "mmwave"
    if sensor is None:
        return payload
    data["sensor"] = sensor

    if "active" not in data:
        keys = ("pir", "motion", "pir_active") if sensor == "pir" else (
            "mmwave", "mm_wave", "radar", "presence"
        )
        for key in keys:
            if key not in data:
                continue
            value = data[key]
            if isinstance(value, bool):
                data["active"] = value
                break
            if isinstance(value, int) and value in (0, 1):
                data["active"] = bool(value)
                break

    data.setdefault("original_payload", dict(payload))
    if data.get("mode") is not None and str(data.get("mode")).strip():
        data["mode"] = str(data["mode"]).strip().upper()
    elif sensor == "pir" and not any(
        key in data for key in ("mmwave", "mm_wave", "radar", "presence")
    ):
        data["mode"] = "PIR_ONLY"
    return data


class SensorFusionBridge:
    """Turn incoming MQTT sensor payloads into Module 4 fusion decisions."""

    def __init__(
        self,
        sensor_config: Optional[SensorFusionConfig] = None,
        processor: Optional[SensorProcessor] = None,
        engine: Optional[FusionEngine] = None,
        camera_controller: Optional[Any] = None,
        topics: Optional[MqttTopics] = None,
        clock: Optional[Any] = None,
    ) -> None:
        self.config = sensor_config or SensorFusionConfig.from_env()
        self.processor = processor or SensorProcessor(self.config, clock=clock)
        self.engine = engine or FusionEngine(
            self.config, camera_controller=camera_controller
        )
        self.topics = topics
        self.last_decision: Optional[FusionDecision] = None
        self.errors: deque[str] = deque(maxlen=100)
        self.stats = {
            "accepted": 0,
            "rejected": 0,
            "duplicates": 0,
            "errors": 0,
            "decisions": 0,
        }

    def reset(self) -> None:
        self.processor.reset()
        self.engine.reset()
        self.last_decision = None
        self.errors.clear()
        self.stats = {
            "accepted": 0,
            "rejected": 0,
            "duplicates": 0,
            "errors": 0,
            "decisions": 0,
        }

    def _record_error(self, message: str) -> None:
        self.stats["errors"] += 1
        self.errors.append(message[:200])

    def _check_topic_sensor(self, topic: Optional[str], reading: SensorReading) -> None:
        if self.topics is None or topic is None:
            return
        if topic == self.topics.sensor_pir and reading.sensor is not SensorType.PIR:
            raise SensorMessageError("PIR topic received a non-PIR sensor reading.")
        if topic == self.topics.sensor_mmwave and reading.sensor is not SensorType.MMWAVE:
            raise SensorMessageError("mmWave topic received a non-mmWave sensor reading.")

    def _readings_from_payload(
        self,
        payload: Mapping[str, Any],
        topic: Optional[str],
        now: datetime,
    ) -> tuple[SensorReading, ...]:
        if "sensor" in payload:
            normalized = _normalize_sensor_payload(payload)
            reading = SensorReading.from_dict(normalized, now=now)
            self._check_topic_sensor(topic, reading)
            return (reading,)
        # Legacy Module 4 combined format: {"pir": true, "mmwave": false}.
        parsed = parse_sensor_message(json.dumps(payload), now=now)
        return parsed.readings

    def handle_payload(
        self,
        payload: Mapping[str, Any],
        topic: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> Optional[FusionDecision]:
        """Ingest one decoded sensor payload and evaluate fusion when accepted."""
        moment = now or self.processor.now()
        try:
            readings = self._readings_from_payload(payload, topic, moment)
        except (SensorMessageError, ValueError, TypeError) as exc:
            self._record_error(str(exc))
            return None

        accepted_any = False
        for reading in readings:
            try:
                outcome: IngestOutcome = self.processor.ingest(reading, now=moment)
            except Exception as exc:  # pragma: no cover - defensive
                self._record_error(str(exc))
                continue
            if outcome.accepted:
                self.stats["accepted"] += 1
                accepted_any = True
            else:
                code = outcome.error.code if outcome.error is not None else ""
                if outcome.reason == "duplicate" or code == "duplicate_reading":
                    self.stats["duplicates"] += 1
                else:
                    self.stats["rejected"] += 1

        if not accepted_any:
            return None
        snapshot = self.processor.snapshot(now=moment)
        decision = self.engine.evaluate(snapshot, now=moment)
        self.last_decision = decision
        self.stats["decisions"] += 1
        return decision
