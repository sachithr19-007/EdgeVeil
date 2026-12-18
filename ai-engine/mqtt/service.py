"""High-level MQTT service for EdgeVeil Module 9.

The service connects a client, handles incoming messages, deduplicates
retransmitted messages, routes sensor updates to Module 4 sensor fusion, stores
received commands and system status updates, and publishes Module 5 events and
Module 6 risk alerts.

Malformed messages and handler errors are counted and logged. They never stop
the service.
"""

from __future__ import annotations

import hashlib
import logging
from collections import deque
from typing import Any, Callable, Mapping, Optional

from config import MqttConfig, SensorFusionConfig
from mqtt.bridge import SensorFusionBridge
from mqtt.client import MqttClient
from mqtt.dedup import MessageDeduplicator
from mqtt.messages import (
    MqttMessageError,
    build_device_health_message,
    decode_message,
    parse_command,
    parse_device_health,
    parse_system_status,
)
from mqtt.publisher import EventRiskPublisher
from mqtt.topics import MqttTopics

LOGGER = logging.getLogger(__name__)


class MqttService:
    """Connect, receive and publish EdgeVeil metadata over MQTT."""

    def __init__(
        self,
        config: Optional[MqttConfig] = None,
        client: Optional[Any] = None,
        topics: Optional[MqttTopics] = None,
        bridge: Optional[SensorFusionBridge] = None,
        sensor_config: Optional[SensorFusionConfig] = None,
        dedup: Optional[MessageDeduplicator] = None,
        command_handler: Optional[Callable[[Any], Any]] = None,
        audit_logger: Optional[Any] = None,
    ) -> None:
        self.config = config or MqttConfig.from_env()
        self.topics = topics or MqttTopics.from_config(self.config)
        self.bridge = bridge or SensorFusionBridge(
            sensor_config=sensor_config, topics=self.topics
        )
        self.dedup = dedup or MessageDeduplicator()
        self.command_handler = command_handler
        self.audit_logger = audit_logger
        self.commands: deque[Any] = deque(maxlen=100)
        self.system_statuses: deque[Any] = deque(maxlen=100)
        self.last_system_status = None
        self.last_device_health = None
        self.errors: deque[str] = deque(maxlen=100)
        self.stats = {
            "messages": 0,
            "duplicates": 0,
            "malformed": 0,
            "sensors": 0,
            "commands": 0,
            "system_status": 0,
            "device_health": 0,
            "unknown": 0,
            "handler_errors": 0,
        }
        if client is None:
            self.client = MqttClient(
                self.config, self.topics, on_message=self.handle_message
            )
        else:
            self.client = client
            self.client.set_on_message(self.handle_message)
        self.publisher = EventRiskPublisher(self.client, self.topics, self.config)

    # ------------------------------------------------------------------ #
    # Connection
    # ------------------------------------------------------------------ #
    @property
    def connected(self) -> bool:
        return bool(self.client.connected)

    def connect(self, timeout: float = 10.0) -> None:
        self.client.connect(timeout=timeout)

    def disconnect(self) -> None:
        self.client.disconnect()

    # ------------------------------------------------------------------ #
    # Publishing
    # ------------------------------------------------------------------ #
    def publish_event(
        self,
        event: Any,
        assessment: Optional[Any] = None,
    ) -> list[str]:
        result = self.publisher.publish_event(event, assessment)
        if self.audit_logger is not None:
            try:
                self.audit_logger.log_mqtt_publish(
                    self.topics.events,
                    "event",
                    "success",
                    {"topics": result},
                )
            except Exception:
                LOGGER.debug("Audit logging failed", exc_info=True)
        return result

    publish_event_and_risk = publish_event

    def publish_risk_alert(self, assessment: Any) -> list[str]:
        result = self.publisher.publish_risk_alert(assessment)
        if self.audit_logger is not None and result:
            try:
                self.audit_logger.log_mqtt_publish(
                    self.topics.risk_alerts,
                    "risk_alert",
                    "success",
                    {},
                )
            except Exception:
                LOGGER.debug("Audit logging failed", exc_info=True)
        return result

    def publish_device_health(
        self,
        device_id: str = "ai-engine",
        status: str = "online",
        details: Optional[Mapping[str, Any]] = None,
        timestamp: Optional[Any] = None,
    ) -> str:
        payload = build_device_health_message(
            device_id, status, timestamp=timestamp, details=details
        )
        self.client.publish(
            self.topics.device_health, payload, qos=self.config.qos
        )
        if self.audit_logger is not None:
            try:
                self.audit_logger.log_mqtt_publish(
                    self.topics.device_health,
                    "device_health",
                    "success",
                    {},
                )
            except Exception:
                LOGGER.debug("Audit logging failed", exc_info=True)
        return self.topics.device_health

    # ------------------------------------------------------------------ #
    # Incoming messages
    # ------------------------------------------------------------------ #
    def _record_error(self, message: str) -> None:
        self.errors.append(message[:200])

    def handle_message(self, topic: str, payload: bytes | str) -> Any:
        """Decode, deduplicate and route one incoming message safely."""
        try:
            data = decode_message(payload, max_bytes=self.config.max_message_bytes)
        except MqttMessageError as exc:
            self.stats["malformed"] += 1
            self._record_error(str(exc))
            LOGGER.warning("Ignored malformed MQTT message on %s: %s", topic, exc)
            if self.audit_logger is not None:
                try:
                    self.audit_logger.log_mqtt_receive(
                        topic, "unknown", "error", {"error": str(exc)}
                    )
                except Exception:
                    LOGGER.debug("Audit logging failed", exc_info=True)
            return None

        raw_bytes = payload if isinstance(payload, (bytes, bytearray)) else str(payload).encode("utf-8")
        digest = hashlib.sha1(bytes(raw_bytes)).hexdigest()
        if self.dedup.seen(f"{topic}:{digest}"):
            self.stats["duplicates"] += 1
            return None
        self.stats["messages"] += 1
        message_type = "unknown"
        if isinstance(data, Mapping):
            message_type = str(
                data.get("type", data.get("message_type", "unknown"))
            )

        if topic in self.topics.sensor_topics:
            decision = self.bridge.handle_payload(data, topic=topic)
            if decision is not None:
                self.stats["sensors"] += 1
            if self.audit_logger is not None:
                try:
                    self.audit_logger.log_mqtt_receive(topic, message_type, "success")
                except Exception:
                    LOGGER.debug("Audit logging failed", exc_info=True)
            return decision

        if topic == self.topics.commands:
            result = self._handle_command(data)
            if self.audit_logger is not None:
                try:
                    self.audit_logger.log_mqtt_receive(topic, message_type, "success")
                except Exception:
                    LOGGER.debug("Audit logging failed", exc_info=True)
            return result

        if topic == self.topics.system_status:
            result = self._handle_system_status(data)
            if self.audit_logger is not None:
                try:
                    self.audit_logger.log_mqtt_receive(topic, message_type, "success")
                except Exception:
                    LOGGER.debug("Audit logging failed", exc_info=True)
            return result

        if topic == self.topics.device_health:
            result = self._handle_device_health(data)
            if self.audit_logger is not None:
                try:
                    self.audit_logger.log_mqtt_receive(topic, message_type, "success")
                except Exception:
                    LOGGER.debug("Audit logging failed", exc_info=True)
            return result

        self.stats["unknown"] += 1
        if self.audit_logger is not None:
            try:
                self.audit_logger.log_mqtt_receive(topic, message_type, "success")
            except Exception:
                LOGGER.debug("Audit logging failed", exc_info=True)
        return None

    def _handle_command(self, data: Mapping[str, Any]) -> Any:
        try:
            command = parse_command(data)
        except MqttMessageError as exc:
            self.stats["malformed"] += 1
            self._record_error(str(exc))
            return None
        self.commands.append(command)
        self.stats["commands"] += 1
        if self.command_handler is not None:
            try:
                self.command_handler(command)
            except Exception as exc:
                self.stats["handler_errors"] += 1
                self._record_error(f"command handler error: {exc}")
                LOGGER.warning("MQTT command handler error: %s", exc)
        return command

    def _handle_system_status(self, data: Mapping[str, Any]) -> Any:
        try:
            status = parse_system_status(data)
        except MqttMessageError as exc:
            self.stats["malformed"] += 1
            self._record_error(str(exc))
            return None
        self.system_statuses.append(status)
        self.last_system_status = status
        self.stats["system_status"] += 1
        return status

    def _handle_device_health(self, data: Mapping[str, Any]) -> Any:
        try:
            health = parse_device_health(data)
        except MqttMessageError as exc:
            self.stats["malformed"] += 1
            self._record_error(str(exc))
            return None
        self.last_device_health = health
        self.stats["device_health"] += 1
        return health
