from __future__ import annotations

from mqtt.bridge import SensorFusionBridge


ESP32_PIR_ACTIVE = {
    "device": "ESP32",
    "sensor": "HC-SR501",
    "motion": True,
    "pir": True,
    "mode": "PIR_ONLY",
    "night": False,
    "rtc_available": False,
}


def test_actual_esp32_pir_payload_is_normalized_and_accepted():
    bridge = SensorFusionBridge()
    decision = bridge.handle_payload(ESP32_PIR_ACTIVE, topic="edgeveil/sensors/pir")
    assert decision is not None
    assert decision.pir_state == "active"
    assert decision.mmwave_state == "unknown"
    assert bridge.stats["accepted"] == 1


def test_actual_esp32_pir_inactive_payload_is_accepted():
    bridge = SensorFusionBridge()
    payload = {**ESP32_PIR_ACTIVE, "motion": False, "pir": False}
    decision = bridge.handle_payload(payload, topic="edgeveil/sensors/pir")
    assert decision is not None
    assert decision.pir_state == "inactive"
    assert decision.mmwave_state == "unknown"


def test_invalid_sensor_payload_does_not_raise():
    bridge = SensorFusionBridge()
    decision = bridge.handle_payload({"sensor": "UNKNOWN", "motion": True}, topic="edgeveil/sensors/pir")
    assert decision is None
    assert bridge.stats["errors"] == 1