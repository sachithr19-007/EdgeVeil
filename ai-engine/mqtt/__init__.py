"""EdgeVeil Module 9: MQTT communication with Eclipse Paho.

The module publishes event metadata and risk alerts, receives PIR and mmWave
updates for Module 4 sensor fusion, receives commands and system status
updates, and handles reconnects and malformed or duplicate messages safely.

Only metadata and approved masked-image references are sent. Raw camera frames
and unmasked images are rejected.

Public interface::

    from config import MqttConfig
    from mqtt import MqttService

    service = MqttService(MqttConfig.from_env())
    service.connect()
    service.publish_event(event_record, risk_assessment)
    service.disconnect()

For tests and local simulation without a broker, use ``MockMqttClient``.
"""

from mqtt.bridge import SensorFusionBridge
from mqtt.client import (
    MqttClient,
    MqttConnectionError,
    MqttError,
    MqttPublishError,
)
from mqtt.dedup import MessageDeduplicator
from mqtt.messages import (
    Command,
    DeviceHealth,
    MqttMessageError,
    SCHEMA_COMMAND,
    SCHEMA_DEVICE_HEALTH,
    SCHEMA_EVENT,
    SCHEMA_RISK_ALERT,
    SCHEMA_SENSOR,
    SCHEMA_SYSTEM_STATUS,
    SystemStatus,
    build_command_message,
    build_detection_event_message,
    build_device_health_message,
    build_mmwave_message,
    build_pir_message,
    build_risk_alert_message,
    build_sensor_reading_message,
    build_system_status_message,
    decode_message,
    encode_message,
    parse_command,
    parse_detection_event,
    parse_device_health,
    parse_risk_alert,
    parse_system_status,
)
from mqtt.mock_client import MockMqttClient, PublishedMessage
from mqtt.publisher import ALERT_CATEGORIES, EventRiskPublisher
from mqtt.service import MqttService
from mqtt.topics import MqttTopics

__all__ = [
    "ALERT_CATEGORIES",
    "Command",
    "DeviceHealth",
    "EventRiskPublisher",
    "MessageDeduplicator",
    "MockMqttClient",
    "MqttClient",
    "MqttConnectionError",
    "MqttError",
    "MqttMessageError",
    "MqttPublishError",
    "MqttService",
    "MqttTopics",
    "PublishedMessage",
    "SCHEMA_COMMAND",
    "SCHEMA_DEVICE_HEALTH",
    "SCHEMA_EVENT",
    "SCHEMA_RISK_ALERT",
    "SCHEMA_SENSOR",
    "SCHEMA_SYSTEM_STATUS",
    "SensorFusionBridge",
    "SystemStatus",
    "build_command_message",
    "build_detection_event_message",
    "build_device_health_message",
    "build_mmwave_message",
    "build_pir_message",
    "build_risk_alert_message",
    "build_sensor_reading_message",
    "build_system_status_message",
    "decode_message",
    "encode_message",
    "parse_command",
    "parse_detection_event",
    "parse_device_health",
    "parse_risk_alert",
    "parse_system_status",
]
