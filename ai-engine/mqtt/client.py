"""Eclipse Paho MQTT client wrapper for EdgeVeil Module 9.

The wrapper adds configuration, JSON metadata publishing, metadata-only
subscriptions, TLS setup and safe error handling around Paho MQTT. Automatic
reconnection uses Paho's loop with ``reconnect_delay_set`` and the on-connect
callback re-subscribes to every topic.

For tests without a broker, pass ``client_factory`` to inject a fake Paho
client, or use ``mqtt.mock_client.MockMqttClient``.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

from config import MqttConfig
from mqtt.messages import (
    MqttMessageError,
    encode_message,
)
from mqtt.topics import MqttTopics

LOGGER = logging.getLogger(__name__)


class MqttError(Exception):
    """Base error for MQTT operations."""


class MqttConnectionError(MqttError):
    """Raised when the broker connection fails or is not open."""


class MqttPublishError(MqttError):
    """Raised when publishing or subscribing fails."""


def _reason_failed(reason_code: Any) -> bool:
    if reason_code is None:
        return False
    if hasattr(reason_code, "is_failure"):
        return bool(reason_code.is_failure)
    try:
        return int(reason_code) != 0
    except (TypeError, ValueError):
        return str(reason_code).strip().lower() not in {"0", "success", "ok"}


def _default_factory(config: MqttConfig) -> Any:
    import paho.mqtt.client as mqtt

    return mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id=config.client_id,
        protocol=mqtt.MQTTv311,
    )


class MqttClient:
    """Light wrapper around an Eclipse Paho MQTT client."""

    def __init__(
        self,
        config: Optional[MqttConfig] = None,
        topics: Optional[MqttTopics] = None,
        on_message: Optional[Callable[[str, bytes], Any]] = None,
        client_factory: Optional[Callable[[MqttConfig], Any]] = None,
    ) -> None:
        self.config = config or MqttConfig.from_env()
        self.topics = topics or MqttTopics.from_config(self.config)
        self._on_message = on_message
        self._factory = client_factory or _default_factory
        self._client: Any = self._factory(self.config)
        self._connected = False
        self._paho_failed = False
        self.connect_error: Optional[str] = None
        self.stats = {
            "publishes": 0,
            "publish_errors": 0,
            "messages_received": 0,
            "message_errors": 0,
            "reconnects": 0,
            "disconnects": 0,
        }
        self._attach_callbacks()

    # ------------------------------------------------------------------ #
    # Setup
    # ------------------------------------------------------------------ #
    def _attach_callbacks(self) -> None:
        self._client.on_connect = self._handle_connect
        self._client.on_disconnect = self._handle_disconnect
        self._client.on_message = self._handle_message

    def set_on_message(self, handler: Optional[Callable[[str, bytes], Any]]) -> None:
        self._on_message = handler

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def client(self) -> Any:
        return self._client

    def _configure_security(self) -> None:
        if self.config.username:
            self._client.username_pw_set(self.config.username, self.config.password or None)
        if self.config.tls_enabled:
            tls_kwargs: dict[str, Any] = {}
            if self.config.tls_ca_certs is not None:
                tls_kwargs["ca_certs"] = str(self.config.tls_ca_certs)
            if self.config.tls_certfile is not None:
                tls_kwargs["certfile"] = str(self.config.tls_certfile)
            if self.config.tls_keyfile is not None:
                tls_kwargs["keyfile"] = str(self.config.tls_keyfile)
            self._client.tls_set(**tls_kwargs)
            self._client.tls_insecure_set(bool(self.config.tls_insecure))

    # ------------------------------------------------------------------ #
    # Connection
    # ------------------------------------------------------------------ #
    def connect(self, timeout: float = 10.0) -> None:
        """Open the broker connection and start the background network loop."""
        if self._connected:
            return
        try:
            self._configure_security()
            self._client.reconnect_delay_set(
                min_delay=self.config.reconnect_min_delay,
                max_delay=self.config.reconnect_max_delay,
            )
            self._client.connect(
                self.config.broker_host,
                self.config.broker_port,
                self.config.keepalive_seconds,
            )
            self._client.loop_start()
        except MqttError:
            raise
        except Exception as exc:
            self.connect_error = str(exc)
            raise MqttConnectionError(
                f"Could not connect to MQTT broker "
                f"{self.config.broker_host}:{self.config.broker_port}: {exc}"
            ) from exc

    def disconnect(self) -> None:
        """Stop the network loop and close the connection safely."""
        try:
            self._client.disconnect()
        except Exception as exc:  # pragma: no cover - defensive
            LOGGER.debug("MQTT disconnect error: %s", exc)
        try:
            self._client.loop_stop()
        except Exception as exc:  # pragma: no cover - defensive
            LOGGER.debug("MQTT loop stop error: %s", exc)
        self._connected = False

    def _handle_connect(self, client: Any, userdata: Any, flags: Any, reason_code: Any, properties: Any = None) -> None:
        if _reason_failed(reason_code):
            self._connected = False
            self.connect_error = f"connect_failed: {reason_code}"
            LOGGER.warning("MQTT connect refused: %s", reason_code)
            return
        if self._paho_failed:
            self.stats["reconnects"] += 1
        self._connected = True
        self._paho_failed = False
        self.connect_error = None
        for topic in self.topics.subscribed_topics:
            try:
                self._client.subscribe(topic, qos=self.config.qos)
            except Exception as exc:  # pragma: no cover - defensive
                LOGGER.warning("MQTT subscribe failed for %s: %s", topic, exc)

    def _handle_disconnect(self, client: Any, userdata: Any, flags: Any, reason_code: Any, properties: Any = None) -> None:
        self._connected = False
        self._paho_failed = True
        self.stats["disconnects"] += 1
        LOGGER.warning("MQTT disconnected: %s", reason_code)

    def _handle_message(self, client: Any, userdata: Any, message: Any) -> None:
        try:
            topic = str(getattr(message, "topic", ""))
            payload = getattr(message, "payload", b"")
            self.stats["messages_received"] += 1
            if self._on_message is not None:
                self._on_message(topic, payload)
        except Exception as exc:
            self.stats["message_errors"] += 1
            LOGGER.warning("MQTT message handler error: %s", exc)

    # ------------------------------------------------------------------ #
    # Subscribe and publish
    # ------------------------------------------------------------------ #
    def subscribe(self, topic: str, qos: Optional[int] = None) -> None:
        if not isinstance(topic, str) or not topic.strip():
            raise MqttPublishError("Topic must be a non-empty string.")
        if not self._connected:
            raise MqttConnectionError("MQTT client is not connected.")
        wanted_qos = self.config.qos if qos is None else int(qos)
        if wanted_qos not in (0, 1, 2):
            raise MqttPublishError(f"QoS must be 0, 1 or 2, got {qos!r}.")
        try:
            result = self._client.subscribe(topic.strip(), qos=wanted_qos)
        except Exception as exc:
            raise MqttPublishError(f"Could not subscribe to {topic!r}: {exc}") from exc
        if isinstance(result, tuple) and result:
            rc = result[0]
            if rc != 0:
                raise MqttPublishError(f"Could not subscribe to {topic!r}: {rc}")

    def publish(
        self,
        topic: str,
        payload: Any,
        qos: Optional[int] = None,
        retain: bool = False,
    ) -> None:
        """Publish one metadata JSON object to a topic."""
        if not isinstance(topic, str) or not topic.strip():
            raise MqttPublishError("Topic must be a non-empty string.")
        if not self._connected:
            raise MqttConnectionError("MQTT client is not connected.")
        wanted_qos = self.config.qos if qos is None else int(qos)
        if wanted_qos not in (0, 1, 2):
            raise MqttPublishError(f"QoS must be 0, 1 or 2, got {qos!r}.")
        try:
            data = encode_message(payload, max_bytes=self.config.max_message_bytes)
        except MqttMessageError as exc:
            self.stats["publish_errors"] += 1
            raise MqttPublishError(str(exc)) from exc
        try:
            info = self._client.publish(
                topic.strip(),
                payload=data,
                qos=wanted_qos,
                retain=bool(retain),
            )
        except Exception as exc:
            self.stats["publish_errors"] += 1
            raise MqttPublishError(f"Could not publish to {topic!r}: {exc}") from exc
        rc = getattr(info, "rc", 0)
        if rc not in (0, None):
            self.stats["publish_errors"] += 1
            raise MqttPublishError(f"Broker rejected publish to {topic!r}: {rc}")
        self.stats["publishes"] += 1
