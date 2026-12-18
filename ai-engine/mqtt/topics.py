"""MQTT topic layout for EdgeVeil Module 9.

All topics share a configurable prefix. Every topic can also be overridden in
``MqttConfig``. Topic names come from configuration and never from message
content.
"""

from __future__ import annotations

from dataclasses import dataclass

from config import MqttConfig


@dataclass(frozen=True)
class MqttTopics:
    """Resolved publish and subscribe topics for one MQTT config."""

    events: str
    risk_alerts: str
    sensor_pir: str
    sensor_mmwave: str
    commands: str
    system_status: str
    device_health: str

    @property
    def subscribed_topics(self) -> tuple[str, ...]:
        return (
            self.sensor_pir,
            self.sensor_mmwave,
            self.commands,
            self.system_status,
        )

    @property
    def sensor_topics(self) -> tuple[str, ...]:
        return (self.sensor_pir, self.sensor_mmwave)

    @classmethod
    def from_config(cls, config: MqttConfig) -> "MqttTopics":
        prefix = config.topic_prefix

        def choose(override: str, suffix: str) -> str:
            return override if override else f"{prefix}/{suffix}"

        return cls(
            events=choose(config.topic_events, "events"),
            risk_alerts=choose(config.topic_risk_alerts, "risks/alerts"),
            sensor_pir=choose(config.topic_sensor_pir, "sensors/pir"),
            sensor_mmwave=choose(config.topic_sensor_mmwave, "sensors/mmwave"),
            commands=choose(config.topic_commands, "commands"),
            system_status=choose(config.topic_system_status, "system/status"),
            device_health=choose(config.topic_device_health, "device/health"),
        )
