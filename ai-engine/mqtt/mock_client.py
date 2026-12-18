"""Mock MQTT client for EdgeVeil Module 9 tests and local simulation.

It implements the same public methods as ``mqtt.client.MqttClient`` without a
network connection or a physical broker. Tests can inject incoming messages,
simulate a lost connection and inspect every published message.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

from config import MqttConfig
from mqtt.messages import MqttMessageError, encode_message
from mqtt.topics import MqttTopics


@dataclass(frozen=True)
class PublishedMessage:
    topic: str
    payload: bytes
    qos: int
    retain: bool

    def decode(self) -> Any:
        import json

        return json.loads(self.payload.decode("utf-8"))


class MockMqttClient:
    """In-memory stand-in for ``MqttClient``."""

    def __init__(
        self,
        config: Optional[MqttConfig] = None,
        topics: Optional[MqttTopics] = None,
        on_message: Optional[Callable[[str, bytes], Any]] = None,
        fail_connects: int = 0,
    ) -> None:
        self.config = config or MqttConfig()
        self.topics = topics or MqttTopics.from_config(self.config)
        self._on_message = on_message
        self._connected = False
        self.fail_connects = int(fail_connects)
        self.connect_attempts = 0
        self.reconnect_attempts = 0
        self.published: list[PublishedMessage] = []
        self.subscriptions: dict[str, int] = {}
        self.connect_error: Optional[str] = None
        self.stats = {
            "publishes": 0,
            "publish_errors": 0,
            "messages_received": 0,
            "message_errors": 0,
            "reconnects": 0,
            "disconnects": 0,
        }

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def outbox(self) -> list[PublishedMessage]:
        return list(self.published)

    @property
    def client(self) -> Any:
        return self

    def set_on_message(self, handler: Optional[Callable[[str, bytes], Any]]) -> None:
        self._on_message = handler

    def connect(self, timeout: float = 10.0) -> None:
        if self._connected:
            return
        self.connect_attempts += 1
        if self.fail_connects > 0:
            self.fail_connects -= 1
            self.connect_error = "mock_connect_failure"
            from mqtt.client import MqttConnectionError

            raise MqttConnectionError("Mock MQTT connect failure.")
        self._connected = True
        self.connect_error = None
        for topic in self.topics.subscribed_topics:
            self.subscriptions[topic] = self.config.qos

    def disconnect(self) -> None:
        if self._connected:
            self.stats["disconnects"] += 1
        self._connected = False

    def simulate_disconnect(self, auto_reconnect: bool = True) -> None:
        """Simulate a dropped connection and optional automatic reconnect."""
        self._connected = False
        self.stats["disconnects"] += 1
        if auto_reconnect:
            self.reconnect_attempts += 1
            try:
                self.connect()
            except Exception:
                return
            self.stats["reconnects"] += 1
            self.subscriptions.clear()
            for topic in self.topics.subscribed_topics:
                self.subscriptions[topic] = self.config.qos

    def subscribe(self, topic: str, qos: Optional[int] = None) -> None:
        if not isinstance(topic, str) or not topic.strip():
            from mqtt.client import MqttPublishError

            raise MqttPublishError("Topic must be a non-empty string.")
        if not self._connected:
            from mqtt.client import MqttConnectionError

            raise MqttConnectionError("MQTT client is not connected.")
        wanted = self.config.qos if qos is None else int(qos)
        if wanted not in (0, 1, 2):
            from mqtt.client import MqttPublishError

            raise MqttPublishError(f"QoS must be 0, 1 or 2, got {qos!r}.")
        self.subscriptions[topic.strip()] = wanted

    def publish(
        self,
        topic: str,
        payload: Any,
        qos: Optional[int] = None,
        retain: bool = False,
    ) -> None:
        if not isinstance(topic, str) or not topic.strip():
            from mqtt.client import MqttPublishError

            raise MqttPublishError("Topic must be a non-empty string.")
        if not self._connected:
            from mqtt.client import MqttConnectionError

            raise MqttConnectionError("MQTT client is not connected.")
        wanted = self.config.qos if qos is None else int(qos)
        if wanted not in (0, 1, 2):
            from mqtt.client import MqttPublishError

            raise MqttPublishError(f"QoS must be 0, 1 or 2, got {qos!r}.")
        try:
            data = encode_message(payload, max_bytes=self.config.max_message_bytes)
        except MqttMessageError as exc:
            from mqtt.client import MqttPublishError

            self.stats["publish_errors"] += 1
            raise MqttPublishError(str(exc)) from exc
        self.published.append(
            PublishedMessage(
                topic=topic.strip(),
                payload=data,
                qos=wanted,
                retain=bool(retain),
            )
        )
        self.stats["publishes"] += 1

    def inject_message(self, topic: str, payload: bytes | str) -> bool:
        """Simulate an incoming broker message. Returns True when accepted."""
        if not self._connected:
            return False
        if isinstance(payload, str):
            data = payload.encode("utf-8")
        elif isinstance(payload, (bytes, bytearray)):
            data = bytes(payload)
        else:
            try:
                from mqtt.messages import encode_message

                data = encode_message(payload)
            except Exception:
                data = json.dumps(payload).encode("utf-8")
        self.stats["messages_received"] += 1
        if self._on_message is None:
            return True
        try:
            self._on_message(topic, data)
            return True
        except Exception:
            self.stats["message_errors"] += 1
            return False
