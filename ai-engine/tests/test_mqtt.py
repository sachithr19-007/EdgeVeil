"""Tests for EdgeVeil Module 9: MQTT communication."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from api import EventStore, create_app
from config import (
    ApiConfig,
    MqttConfig,
    RiskScoringConfig,
    SensorFusionConfig,
)
from database import DatabaseEventStore
from event_classification.event_models import EventRecord
from event_classification.event_utils import EventValidationError
from mqtt import (
    MqttClient,
    MqttConnectionError,
    MqttError,
    MqttMessageError,
    MqttPublishError,
    MqttService,
    MqttTopics,
    MockMqttClient,
    SensorFusionBridge,
    build_detection_event_message,
    build_device_health_message,
    build_mmwave_message,
    build_pir_message,
    build_risk_alert_message,
    build_system_status_message,
    decode_message,
    encode_message,
    parse_command,
    parse_detection_event,
    parse_risk_alert,
    parse_system_status,
)
from mqtt.client import _reason_failed
from mqtt.messages import MqttMessageError as MsgError
from risk_scoring.risk_models import RiskAssessment


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def make_event(event_id: str = "evt_mqtt_0001", **overrides):
    payload = {
        "event_id": event_id,
        "event_type": "DOORSTEP_LOITERING",
        "start_timestamp": "2026-01-01T23:00:00+00:00",
        "end_timestamp": "2026-01-01T23:02:00+00:00",
        "track_ids": [1],
        "confidence": 0.8,
        "evidence": ["person loitering at doorstep"],
        "source_modules": ["detection"],
        "zone_id": "doorstep",
        "status": "confirmed",
        "metadata": {"face_count": 1},
    }
    payload.update(overrides)
    return payload


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def test_mqtt_config_defaults():
    config = MqttConfig()
    assert config.broker_host == "127.0.0.1"
    assert config.broker_port == 1883
    assert config.qos == 1
    assert config.topic_prefix == "edgeveil"
    assert config.tls_enabled is False


def test_mqtt_config_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("EDGEVEIL_MQTT_HOST", "broker.example")
    monkeypatch.setenv("EDGEVEIL_MQTT_PORT", "8883")
    monkeypatch.setenv("EDGEVEIL_MQTT_QOS", "2")
    monkeypatch.setenv("EDGEVEIL_MQTT_TOPIC_PREFIX", "site-a")
    monkeypatch.setenv("EDGEVEIL_MQTT_TLS", "1")
    monkeypatch.setenv("EDGEVEIL_MQTT_TLS_CA_CERTS", str(tmp_path / "ca.crt"))
    config = MqttConfig.from_env()
    assert config.broker_host == "broker.example"
    assert config.broker_port == 8883
    assert config.qos == 2
    assert config.topic_prefix == "site-a"
    assert config.tls_enabled is True
    assert config.tls_ca_certs == (tmp_path / "ca.crt").resolve()


def test_mqtt_config_validation():
    with pytest.raises(ValueError):
        MqttConfig(broker_port=0)
    with pytest.raises(ValueError):
        MqttConfig(qos=3)
    with pytest.raises(ValueError):
        MqttConfig(topic_prefix="bad/prefix+")
    with pytest.raises(ValueError):
        MqttConfig(reconnect_max_delay=0.5, reconnect_min_delay=1.0)
    with pytest.raises(ValueError):
        MqttConfig(tls_insecure=True, broker_port=1883, topic_prefix="x", max_message_bytes=100)


# --------------------------------------------------------------------------- #
# Topics
# --------------------------------------------------------------------------- #
def test_mqtt_topics_default():
    topics = MqttTopics.from_config(MqttConfig())
    assert topics.events == "edgeveil/events"
    assert topics.risk_alerts == "edgeveil/risks/alerts"
    assert topics.sensor_pir == "edgeveil/sensors/pir"
    assert topics.sensor_mmwave == "edgeveil/sensors/mmwave"
    assert topics.commands == "edgeveil/commands"
    assert topics.system_status == "edgeveil/system/status"
    assert topics.device_health == "edgeveil/device/health"
    assert set(topics.subscribed_topics) == {
        topics.sensor_pir,
        topics.sensor_mmwave,
        topics.commands,
        topics.system_status,
    }


def test_mqtt_topics_overrides():
    config = MqttConfig(
        topic_prefix="site",
        topic_events="custom/events",
        topic_sensor_pir="custom/pir",
    )
    topics = MqttTopics.from_config(config)
    assert topics.events == "custom/events"
    assert topics.sensor_pir == "custom/pir"
    assert topics.sensor_mmwave == "site/sensors/mmwave"


# --------------------------------------------------------------------------- #
# Message encode and decode
# --------------------------------------------------------------------------- #
def test_encode_decode_round_trip():
    payload = build_pir_message(True, timestamp="2026-01-01T12:00:00Z", confidence=0.9, device_id="esp32-01")
    data = encode_message(payload, max_bytes=1024)
    decoded = decode_message(data, max_bytes=1024)
    assert decoded == payload
    assert decoded["schema"] == "edgeveil.sensor.v1"
    assert decoded["type"] == "sensor_reading"
    assert decoded["sensor"] == "pir"


def test_decode_rejects_invalid_json():
    with pytest.raises(MqttMessageError):
        decode_message(b"{bad json")


def test_decode_rejects_non_object():
    with pytest.raises(MqttMessageError):
        decode_message(b"[1, 2, 3]")


def test_decode_rejects_empty():
    with pytest.raises(MqttMessageError):
        decode_message(b"   ")


def test_decode_rejects_oversized():
    with pytest.raises(MqttMessageError):
        decode_message(b"x" * 100, max_bytes=10)


def test_encode_rejects_raw_frame_key():
    with pytest.raises(MqttMessageError):
        encode_message({"type": "event", "raw_frame": "abc"})


def test_encode_rejects_data_uri():
    with pytest.raises(MqttMessageError):
        encode_message({"type": "event", "masked_preview_path": "data:image/png;base64,AAAA"})


def test_encode_rejects_unapproved_masked_reference():
    with pytest.raises(MqttMessageError):
        encode_message({"type": "event", "masked_preview_path": "input/raw.jpg"})


def test_encode_rejects_nan():
    with pytest.raises(MqttMessageError):
        encode_message({"type": "event", "value": float("nan")})


def test_encode_rejects_oversized():
    with pytest.raises(MqttMessageError):
        encode_message({"type": "event", "value": "x" * 1000}, max_bytes=10)


# --------------------------------------------------------------------------- #
# Message builders and parsers
# --------------------------------------------------------------------------- #
def test_build_pir_and_mmwave_messages():
    pir = build_pir_message(True, confidence=0.8)
    assert pir["sensor"] == "pir"
    assert pir["active"] is True
    mmwave = build_mmwave_message(False)
    assert mmwave["sensor"] == "mmwave"
    assert mmwave["active"] is False


def test_build_sensor_reading_validation():
    with pytest.raises(MqttMessageError):
        build_pir_message("yes")
    with pytest.raises(MqttMessageError):
        build_mmwave_message(True, confidence=2.0)
    with pytest.raises(MqttMessageError):
        build_mmwave_message(True, device_id="  ")


def test_build_detection_event_message_from_record():
    record = EventRecord.from_dict(make_event())
    payload = build_detection_event_message(record)
    assert payload["type"] == "event"
    assert payload["event"]["event_id"] == "evt_mqtt_0001"
    parsed = parse_detection_event(payload)
    assert parsed.event_id == record.event_id


def test_build_detection_event_message_from_mapping():
    payload = build_detection_event_message(make_event())
    assert payload["event"]["event_type"] == "DOORSTEP_LOITERING"
    parsed = parse_detection_event(payload)
    assert parsed.event_id == "evt_mqtt_0001"


def test_build_detection_event_rejects_raw_metadata():
    payload = make_event(metadata={"raw_frame": "x"})
    with pytest.raises(MqttMessageError):
        build_detection_event_message(payload)


def test_build_risk_alert_message():
    assessment = RiskAssessment.from_dict(
        {
            "assessment_id": "risk_0001",
            "event_id": "evt_mqtt_0001",
            "event_type": "DOORSTEP_LOITERING",
            "risk_score": 75.0,
            "risk_category": "HIGH",
            "base_score": 40.0,
            "adjustments": [],
            "evidence_summary": ["loitering"],
            "explanation": "high risk",
            "assessment_timestamp": "2026-01-01T23:02:00+00:00",
            "confidence": 0.8,
            "insufficient_evidence": False,
            "policy_version": "1.0",
            "missing_evidence": [],
        }
    )
    payload = build_risk_alert_message(assessment)
    assert payload["type"] == "risk_alert"
    parsed = parse_risk_alert(payload)
    assert parsed.assessment_id == "risk_0001"
    assert parsed.risk_category.value == "HIGH"


def test_build_risk_alert_message_event_id_mismatch():
    assessment = RiskAssessment.from_dict(
        {
            "assessment_id": "risk_0001",
            "event_id": "evt_other",
            "event_type": "DOORSTEP_LOITERING",
            "risk_score": 75.0,
            "risk_category": "HIGH",
            "base_score": 40.0,
            "adjustments": [],
            "evidence_summary": ["x"],
            "explanation": "x",
            "assessment_timestamp": "2026-01-01T23:02:00+00:00",
            "confidence": None,
            "insufficient_evidence": False,
            "policy_version": "1.0",
            "missing_evidence": [],
        }
    )
    with pytest.raises(MqttMessageError):
        build_risk_alert_message(assessment, event_id="evt_mqtt_0001")


def test_build_device_health_message():
    payload = build_device_health_message("esp32-01", "online", details={"battery": 90})
    assert payload["type"] == "device_health"
    assert payload["device_id"] == "esp32-01"
    assert payload["details"] == {"battery": 90}


def test_build_command_message():
    payload = build_system_status_message("ok", details={"uptime": 10})
    assert payload["type"] == "system_status"
    parsed = parse_system_status(payload)
    assert parsed.status == "ok"
    assert parsed.details == {"uptime": 10}


def test_parse_command_valid():
    payload = {
        "type": "command",
        "command": "set_mode",
        "command_id": "cmd-1",
        "parameters": {"mode": "away"},
        "timestamp": "2026-01-01T12:00:00Z",
    }
    command = parse_command(payload)
    assert command.command == "set_mode"
    assert command.parameters == {"mode": "away"}


def test_parse_command_invalid():
    with pytest.raises(MqttMessageError):
        parse_command({"type": "command", "command": ""})
    with pytest.raises(MqttMessageError):
        parse_command({"type": "command", "command": "x", "parameters": "bad"})


def test_parse_risk_alert_invalid():
    with pytest.raises(MqttMessageError):
        parse_risk_alert({"type": "risk_alert", "risk_assessment": {"bad": "x"}})


def test_parse_detection_event_wrong_type():
    with pytest.raises(MqttMessageError):
        parse_detection_event({"type": "command", "event": make_event()})


# --------------------------------------------------------------------------- #
# Mock client
# --------------------------------------------------------------------------- #
def test_mock_client_connect_publish_subscribe():
    client = MockMqttClient(MqttConfig())
    client.connect()
    assert client.connected is True
    assert set(client.subscriptions) == set(MqttTopics.from_config(MqttConfig()).subscribed_topics)
    client.publish("edgeveil/events", build_pir_message(True))
    assert len(client.published) == 1
    assert client.published[0].topic == "edgeveil/events"
    assert client.published[0].decode()["sensor"] == "pir"


def test_mock_client_publish_not_connected_raises():
    client = MockMqttClient(MqttConfig())
    with pytest.raises(MqttConnectionError):
        client.publish("edgeveil/events", build_pir_message(True))


def test_mock_client_connect_failure():
    client = MockMqttClient(MqttConfig(), fail_connects=1)
    with pytest.raises(MqttConnectionError):
        client.connect()
    assert client.connected is False
    client.connect()
    assert client.connected is True


def test_mock_client_inject_message():
    received = []

    def handler(topic, payload):
        received.append((topic, payload))

    client = MockMqttClient(MqttConfig(), on_message=handler)
    client.connect()
    assert client.inject_message("edgeveil/sensors/pir", encode_message(build_pir_message(True))) is True
    assert received and received[0][0] == "edgeveil/sensors/pir"


def test_mock_client_simulate_disconnect_reconnects():
    client = MockMqttClient(MqttConfig())
    client.connect()
    subscriptions_before = dict(client.subscriptions)
    client.simulate_disconnect(auto_reconnect=True)
    assert client.connected is True
    assert client.reconnect_attempts == 1
    assert client.subscriptions == subscriptions_before
    assert client.stats["reconnects"] == 1


def test_mock_client_simulate_disconnect_no_reconnect():
    client = MockMqttClient(MqttConfig())
    client.connect()
    client.simulate_disconnect(auto_reconnect=False)
    assert client.connected is False
    assert client.reconnect_attempts == 0


# --------------------------------------------------------------------------- #
# Real Paho wrapper with fake client
# --------------------------------------------------------------------------- #
class FakeInfo:
    rc = 0


class FakePaho:
    def __init__(self):
        self.on_connect = None
        self.on_disconnect = None
        self.on_message = None
        self.connected_args = None
        self.subscribed = []
        self.published = []
        self.loop_started = False
        self.loop_stopped = False
        self.reconnect = None
        self.tls = None
        self.insecure = None
        self.auth = None

    def username_pw_set(self, username, password=None):
        self.auth = (username, password)

    def tls_set(self, **kwargs):
        self.tls = kwargs

    def tls_insecure_set(self, value):
        self.insecure = value

    def reconnect_delay_set(self, min_delay, max_delay):
        self.reconnect = (min_delay, max_delay)

    def connect(self, host, port, keepalive):
        self.connected_args = (host, port, keepalive)

    def loop_start(self):
        self.loop_started = True

    def loop_stop(self):
        self.loop_stopped = True

    def disconnect(self):
        pass

    def subscribe(self, topic, qos=0):
        self.subscribed.append((topic, qos))
        return (0, 1)

    def publish(self, topic, payload=None, qos=0, retain=False):
        self.published.append((topic, payload, qos, retain))
        return FakeInfo()


def test_paho_client_connects_configures_and_subscribes():
    fake = FakePaho()
    client = MqttClient(MqttConfig(username="user", password="secret", tls_enabled=True, tls_insecure=True), client_factory=lambda cfg: fake)
    client.connect()
    assert client.connected is False
    assert fake.auth == ("user", "secret")
    assert fake.tls is not None
    assert fake.insecure is True
    assert fake.reconnect is not None
    assert fake.loop_started is True

    fake.on_connect(fake, None, {}, 0, None)
    assert client.connected is True
    assert {item[0] for item in fake.subscribed} == set(MqttTopics.from_config(MqttConfig()).subscribed_topics)

    fake.on_disconnect(fake, None, {}, 1, None)
    assert client.connected is False
    assert client.stats["disconnects"] == 1

    fake.on_connect(fake, None, {}, 0, None)
    assert client.connected is True
    assert client.stats["reconnects"] == 1


def test_paho_client_connect_failure_raises():
    class BrokenPaho(FakePaho):
        def connect(self, host, port, keepalive):
            raise OSError("network down")

    fake = BrokenPaho()
    client = MqttClient(MqttConfig(), client_factory=lambda cfg: fake)
    with pytest.raises(MqttConnectionError):
        client.connect()
    assert client.connected is False
    assert "network down" in (client.connect_error or "")


def test_paho_client_publish_bytes_and_subscribe():
    fake = FakePaho()
    client = MqttClient(MqttConfig(), client_factory=lambda cfg: fake)
    client.connect()
    fake.on_connect(fake, None, {}, 0, None)
    client.publish("edgeveil/events", build_pir_message(True))
    assert fake.published
    topic, payload, qos, retain = fake.published[0]
    assert topic == "edgeveil/events"
    assert json.loads(payload.decode("utf-8"))["sensor"] == "pir"
    client.subscribe("edgeveil/custom", qos=2)
    assert ("edgeveil/custom", 2) in fake.subscribed


def test_paho_client_handler_exception_is_safe():
    received = []

    def handler(topic, payload):
        received.append(topic)
        raise RuntimeError("boom")

    fake = FakePaho()
    client = MqttClient(MqttConfig(), on_message=handler, client_factory=lambda cfg: fake)
    client.connect()
    fake.on_connect(fake, None, {}, 0, None)
    fake.on_message(fake, None, type("Msg", (), {"topic": "t", "payload": b'{"type":"event"}'})())
    assert received == ["t"]
    assert client.stats["message_errors"] == 1


def test_reason_failed_helper():
    assert _reason_failed(0) is False
    assert _reason_failed(1) is True
    assert _reason_failed(None) is False


# --------------------------------------------------------------------------- #
# Sensor fusion bridge
# --------------------------------------------------------------------------- #
def test_bridge_accepts_pir_and_mmwave_combined():
    bridge = SensorFusionBridge(sensor_config=SensorFusionConfig(fusion_mode="sensitive"))
    now = utc_now()
    payload = {"pir": True, "mmwave": True, "timestamp": now.isoformat()}
    decision = bridge.handle_payload(payload, now=now)
    assert decision is not None
    assert decision.wake_camera is True
    assert bridge.stats["accepted"] == 2
    assert bridge.stats["decisions"] == 1


def test_bridge_rejects_sensor_topic_mismatch():
    bridge = SensorFusionBridge(
        sensor_config=SensorFusionConfig(fusion_mode="sensitive"),
        topics=MqttTopics.from_config(MqttConfig()),
    )
    now = utc_now()
    payload = {"sensor": "mmwave", "active": True, "timestamp": now.isoformat()}
    decision = bridge.handle_payload(payload, topic="edgeveil/sensors/pir", now=now)
    assert decision is None
    assert bridge.stats["errors"] == 1


def test_bridge_rejects_malformed_payload():
    bridge = SensorFusionBridge(sensor_config=SensorFusionConfig(fusion_mode="sensitive"))
    now = utc_now()
    decision = bridge.handle_payload({"foo": "bar"}, now=now)
    assert decision is None
    assert bridge.stats["errors"] == 1


def test_bridge_handles_duplicate_reading():
    bridge = SensorFusionBridge(sensor_config=SensorFusionConfig(fusion_mode="sensitive"))
    now = utc_now()
    payload = {"sensor": "pir", "active": True, "timestamp": now.isoformat()}
    assert bridge.handle_payload(payload, now=now) is not None
    duplicate = bridge.handle_payload(payload, now=now)
    assert duplicate is None
    assert bridge.stats["duplicates"] == 1


def test_bridge_accepts_approved_masked_reference_in_sensor_metadata():
    bridge = SensorFusionBridge(sensor_config=SensorFusionConfig(fusion_mode="sensitive"))
    now = utc_now()
    payload = {
        "sensor": "pir",
        "active": True,
        "timestamp": now.isoformat(),
        "masked_preview_path": "output/privacy/images/frame_masked.jpg",
    }
    decision = bridge.handle_payload(payload, now=now)
    assert decision is not None


# --------------------------------------------------------------------------- #
# Service
# --------------------------------------------------------------------------- #
def test_service_connects_and_subscribes():
    service = MqttService(MqttConfig(), client=MockMqttClient(MqttConfig()))
    service.connect()
    assert service.connected is True
    client = service.client
    assert set(client.subscriptions) == set(MqttTopics.from_config(MqttConfig()).subscribed_topics)


def test_service_publishes_event_and_high_risk_alert():
    config = MqttConfig()
    client = MockMqttClient(config)
    service = MqttService(config, client=client)
    service.connect()
    event = make_event()
    assessment = {
        "assessment_id": "risk_0001",
        "event_id": "evt_mqtt_0001",
        "event_type": "DOORSTEP_LOITERING",
        "risk_score": 75.0,
        "risk_category": "HIGH",
        "base_score": 40.0,
        "adjustments": [],
        "evidence_summary": ["loitering"],
        "explanation": "high risk",
        "assessment_timestamp": "2026-01-01T23:02:00+00:00",
        "confidence": 0.8,
        "insufficient_evidence": False,
        "policy_version": "1.0",
        "missing_evidence": [],
    }
    service.publish_event(event, assessment)
    topics = [msg.topic for msg in client.published]
    assert "edgeveil/events" in topics
    assert "edgeveil/risks/alerts" in topics


def test_service_does_not_publish_alert_for_low_risk():
    config = MqttConfig()
    client = MockMqttClient(config)
    service = MqttService(config, client=client)
    service.connect()
    event = make_event()
    assessment = {
        "assessment_id": "risk_0002",
        "event_id": "evt_mqtt_0001",
        "event_type": "DOORSTEP_LOITERING",
        "risk_score": 20.0,
        "risk_category": "LOW",
        "base_score": 40.0,
        "adjustments": [],
        "evidence_summary": ["low risk"],
        "explanation": "low risk",
        "assessment_timestamp": "2026-01-01T23:02:00+00:00",
        "confidence": 0.8,
        "insufficient_evidence": False,
        "policy_version": "1.0",
        "missing_evidence": [],
    }
    service.publish_event(event, assessment)
    topics = [msg.topic for msg in client.published]
    assert "edgeveil/events" in topics
    assert "edgeveil/risks/alerts" not in topics


def test_service_publish_event_rejects_raw_frame():
    config = MqttConfig()
    client = MockMqttClient(config)
    service = MqttService(config, client=client)
    service.connect()
    with pytest.raises(MqttMessageError):
        service.publish_event(make_event(metadata={"raw_frame": "x"}))


def test_service_publish_device_health():
    config = MqttConfig()
    client = MockMqttClient(config)
    service = MqttService(config, client=client)
    service.connect()
    service.publish_device_health(device_id="esp32-01", status="online", details={"battery": 90})
    assert client.published
    assert client.published[-1].topic == "edgeveil/device/health"
    assert client.published[-1].decode()["device_id"] == "esp32-01"


def test_service_receives_combined_sensor_message():
    config = MqttConfig()
    client = MockMqttClient(config)
    service = MqttService(
        config,
        client=client,
        sensor_config=SensorFusionConfig(fusion_mode="sensitive"),
    )
    service.connect()
    now = utc_now()
    payload = build_pir_message(True, timestamp=now, device_id="esp32-01")
    client.inject_message("edgeveil/sensors/pir", json.dumps(
        {"pir": True, "mmwave": True, "timestamp": now.isoformat()}
    ).encode("utf-8"))
    assert service.stats["sensors"] == 1
    assert service.bridge.last_decision is not None
    assert service.bridge.last_decision.wake_camera is True


def test_service_receives_separate_pir_message():
    config = MqttConfig()
    client = MockMqttClient(config)
    service = MqttService(
        config,
        client=client,
        sensor_config=SensorFusionConfig(fusion_mode="sensitive"),
    )
    service.connect()
    now = utc_now()
    message = build_pir_message(True, timestamp=now)
    client.inject_message("edgeveil/sensors/pir", encode_message(message))
    assert service.stats["sensors"] == 1
    assert service.bridge.stats["accepted"] == 1


def test_service_deduplicates_retransmitted_message():
    config = MqttConfig()
    client = MockMqttClient(config)
    service = MqttService(
        config,
        client=client,
        sensor_config=SensorFusionConfig(fusion_mode="sensitive"),
    )
    service.connect()
    now = utc_now()
    message = {"pir": True, "mmwave": True, "timestamp": now.isoformat()}
    raw = json.dumps(message).encode("utf-8")
    client.inject_message("edgeveil/sensors/pir", raw)
    client.inject_message("edgeveil/sensors/pir", raw)
    assert service.stats["duplicates"] == 1
    assert service.stats["sensors"] == 1


def test_service_handles_malformed_json():
    config = MqttConfig()
    client = MockMqttClient(config)
    service = MqttService(config, client=client)
    service.connect()
    client.inject_message("edgeveil/sensors/pir", b"{bad")
    assert service.stats["malformed"] == 1
    assert service.connected is True


def test_service_handles_raw_frame_message():
    config = MqttConfig()
    client = MockMqttClient(config)
    service = MqttService(config, client=client)
    service.connect()
    client.inject_message("edgeveil/sensors/pir", json.dumps({"pir": True, "raw_frame": "x"}).encode())
    assert service.stats["malformed"] == 1


def test_service_receives_command_and_system_status():
    config = MqttConfig()
    client = MockMqttClient(config)
    commands = []
    service = MqttService(config, client=client, command_handler=commands.append)
    service.connect()
    command_payload = {"type": "command", "command": "set_mode", "parameters": {"mode": "away"}}
    client.inject_message("edgeveil/commands", json.dumps(command_payload).encode())
    assert service.stats["commands"] == 1
    assert commands and commands[0].command == "set_mode"

    status_payload = {"type": "system_status", "status": "ok", "details": {"uptime": 5}}
    client.inject_message("edgeveil/system/status", json.dumps(status_payload).encode())
    assert service.stats["system_status"] == 1
    assert service.last_system_status is not None
    assert service.last_system_status.status == "ok"


def test_service_command_handler_error_is_safe():
    config = MqttConfig()
    client = MockMqttClient(config)
    service = MqttService(config, client=client, command_handler=lambda cmd: (_ for _ in ()).throw(RuntimeError("boom")))
    service.connect()
    client.inject_message("edgeveil/commands", json.dumps({"type": "command", "command": "x"}).encode())
    assert service.stats["commands"] == 1
    assert service.stats["handler_errors"] == 1
    assert service.connected is True


def test_service_ignores_unknown_topic():
    config = MqttConfig()
    client = MockMqttClient(config)
    service = MqttService(config, client=client)
    service.connect()
    client.inject_message("edgeveil/other", json.dumps({"type": "event"}).encode())
    assert service.stats["unknown"] == 1


def test_service_handles_invalid_command_and_status():
    config = MqttConfig()
    client = MockMqttClient(config)
    service = MqttService(config, client=client)
    service.connect()
    client.inject_message("edgeveil/commands", json.dumps({"type": "command", "command": ""}).encode())
    client.inject_message("edgeveil/system/status", json.dumps({"type": "system_status", "status": ""}).encode())
    assert service.stats["malformed"] == 2


def test_service_receives_device_health():
    config = MqttConfig()
    client = MockMqttClient(config)
    service = MqttService(config, client=client)
    service.connect()
    client.inject_message(
        "edgeveil/device/health",
        json.dumps({"type": "device_health", "device_id": "esp32-01", "status": "online"}).encode(),
    )
    assert service.stats["device_health"] == 1
    assert service.last_device_health is not None
    assert service.last_device_health.device_id == "esp32-01"


# --------------------------------------------------------------------------- #
# API integration
# --------------------------------------------------------------------------- #
def make_client(db_path, publisher=None):
    store = DatabaseEventStore(db_path=db_path)
    application = create_app(ApiConfig(host="127.0.0.1", port=5000), store=store, publisher=publisher)
    application.config.update(TESTING=True)
    return application.test_client(), store


def post_event(client, payload):
    return client.post("/api/events", data=json.dumps(payload), content_type="application/json")


def test_api_publishes_event_and_risk_with_mqtt(tmp_path):
    config = MqttConfig()
    client = MockMqttClient(config)
    service = MqttService(config, client=client)
    service.connect()
    api_client, store = make_client(tmp_path / "api_mqtt.db", publisher=service)
    response = post_event(api_client, make_event())
    assert response.status_code == 201
    data = response.get_json()
    assert data["event"]["event_id"] == "evt_mqtt_0001"
    topics = [msg.topic for msg in client.published]
    assert "edgeveil/events" in topics
    event_msg = next(msg for msg in client.published if msg.topic == "edgeveil/events")
    assert event_msg.decode()["event"]["event_id"] == "evt_mqtt_0001"
    category = data["risk_assessment"]["risk_category"]
    if category in {"HIGH", "CRITICAL"}:
        assert "edgeveil/risks/alerts" in topics
    else:
        assert "edgeveil/risks/alerts" not in topics
    assert store.event_count == 1


def test_api_still_returns_201_when_publisher_raises(tmp_path):
    class BrokenPublisher:
        def publish_event_and_risk(self, event, assessment):
            raise RuntimeError("mqtt down")

    api_client, store = make_client(tmp_path / "api_mqtt2.db", publisher=BrokenPublisher())
    response = post_event(api_client, make_event())
    assert response.status_code == 201
    assert store.event_count == 1


def test_api_mqtt_endpoints_unchanged(tmp_path):
    api_client, _ = make_client(tmp_path / "api_mqtt3.db")
    assert api_client.get("/health").status_code == 200
    assert api_client.get("/api/events").status_code == 200
    assert api_client.get("/api/risks").status_code == 200


# --------------------------------------------------------------------------- #
# SQL / metadata safety
# --------------------------------------------------------------------------- #
def test_mqtt_message_rejects_unmasked_reference_in_metadata():
    with pytest.raises(MqttMessageError):
        encode_message(
            {
                "type": "event",
                "masked_preview_path": "input/raw.jpg",
            }
        )


def test_mqtt_service_survives_malformed_then_valid(tmp_path):
    config = MqttConfig()
    client = MockMqttClient(config)
    service = MqttService(config, client=client, sensor_config=SensorFusionConfig(fusion_mode="sensitive"))
    service.connect()
    client.inject_message("edgeveil/sensors/pir", b"{bad")
    now = utc_now()
    client.inject_message(
        "edgeveil/sensors/pir",
        json.dumps({"pir": True, "timestamp": now.isoformat()}).encode(),
    )
    assert service.stats["malformed"] == 1
    assert service.stats["sensors"] == 1


def test_event_record_from_mqtt_message_round_trips():
    record = EventRecord.from_dict(make_event())
    payload = build_detection_event_message(record)
    decoded = decode_message(encode_message(payload))
    parsed = parse_detection_event(decoded)
    assert parsed.to_dict() == record.to_dict()


def test_risk_assessment_from_mqtt_message_round_trips():
    assessment = RiskAssessment.from_dict(
        {
            "assessment_id": "risk_round",
            "event_id": "evt_mqtt_0001",
            "event_type": "DOORSTEP_LOITERING",
            "risk_score": 60.0,
            "risk_category": "HIGH",
            "base_score": 40.0,
            "adjustments": [],
            "evidence_summary": ["x"],
            "explanation": "x",
            "assessment_timestamp": "2026-01-01T23:02:00+00:00",
            "confidence": 0.8,
            "insufficient_evidence": False,
            "policy_version": "1.0",
            "missing_evidence": [],
        }
    )
    payload = build_risk_alert_message(assessment)
    decoded = decode_message(encode_message(payload))
    parsed = parse_risk_alert(decoded)
    assert parsed.to_dict() == assessment.to_dict()


def test_mqtt_config_env_flag_false_by_default(monkeypatch):
    monkeypatch.delenv("EDGEVEIL_MQTT_TLS", raising=False)
    assert MqttConfig.from_env().tls_enabled is False


def test_mqtt_dedup_clear():
    from mqtt import MessageDeduplicator

    dedup = MessageDeduplicator(window_seconds=10, max_entries=2)
    assert dedup.seen("a") is False
    assert dedup.seen("a") is True
    dedup.clear()
    assert dedup.seen("a") is False
    assert len(dedup) == 1


def test_mqtt_config_tls_cert_paths_optional(monkeypatch):
    monkeypatch.delenv("EDGEVEIL_MQTT_TLS_CA_CERTS", raising=False)
    monkeypatch.delenv("EDGEVEIL_MQTT_TLS_CERTFILE", raising=False)
    monkeypatch.delenv("EDGEVEIL_MQTT_TLS_KEYFILE", raising=False)
    config = MqttConfig.from_env()
    assert config.tls_ca_certs is None
    assert config.tls_certfile is None
    assert config.tls_keyfile is None


def test_mqtt_reason_failed_string():
    assert _reason_failed("Success") is False
    assert _reason_failed("failure") is True
