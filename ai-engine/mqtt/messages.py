"""Structured JSON message formats for EdgeVeil MQTT (Module 9).

Every message is a JSON object with a ``schema`` and ``type`` field. The
payloads carry metadata only. Raw frames, pixel data, binary data, data URIs
and non-masked image paths are rejected on encode and on decode.

Message types:
    sensor_reading   One PIR or mmWave reading.
    event            One Module 5 ``EventRecord``.
    risk_alert       One Module 6 ``RiskAssessment``.
    device_health    Health of one device.
    command          A command for the system.
    system_status    A system status update.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Optional

from config import MQTT_DEFAULT_QOS  # noqa: F401  (re-exported context)
from database.validation import (
    MetadataValidationError,
    validate_event_payload,
)
from event_classification.event_models import EventRecord
from event_classification.event_utils import EventValidationError
from risk_scoring.risk_models import RiskAssessment

DEFAULT_MAX_MESSAGE_BYTES = 65536

SCHEMA_SENSOR = "edgeveil.sensor.v1"
SCHEMA_EVENT = "edgeveil.event.v1"
SCHEMA_RISK_ALERT = "edgeveil.risk_alert.v1"
SCHEMA_DEVICE_HEALTH = "edgeveil.device_health.v1"
SCHEMA_COMMAND = "edgeveil.command.v1"
SCHEMA_SYSTEM_STATUS = "edgeveil.system_status.v1"

TYPE_SENSOR_READING = "sensor_reading"
TYPE_EVENT = "event"
TYPE_RISK_ALERT = "risk_alert"
TYPE_DEVICE_HEALTH = "device_health"
TYPE_COMMAND = "command"
TYPE_SYSTEM_STATUS = "system_status"


class MqttMessageError(ValueError):
    """Raised when an MQTT message cannot be encoded, decoded or parsed safely."""


@dataclass(frozen=True)
class Command:
    """Validated command received from MQTT."""

    command: str
    command_id: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)
    timestamp: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "command": self.command,
            "command_id": self.command_id,
            "parameters": dict(self.parameters),
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True)
class SystemStatus:
    """Validated system status received from MQTT."""

    status: str
    timestamp: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "timestamp": self.timestamp,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class DeviceHealth:
    """Validated device health message."""

    device_id: str
    status: str
    timestamp: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_id": self.device_id,
            "status": self.status,
            "timestamp": self.timestamp,
            "details": dict(self.details),
        }


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def utc_timestamp(moment: Optional[Any] = None) -> str:
    if moment is None:
        current = datetime.now(timezone.utc)
    elif isinstance(moment, datetime):
        current = moment if moment.tzinfo is not None else moment.replace(tzinfo=timezone.utc)
    else:
        text = str(moment).strip()
        if not text:
            raise MqttMessageError("timestamp must not be empty.")
        return text
    return current.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _check_metadata_payload(payload: Any, label: str) -> None:
    try:
        validate_event_payload(payload)
    except MetadataValidationError as exc:
        raise MqttMessageError(str(exc)) from exc


def encode_message(payload: Mapping[str, Any], max_bytes: int = DEFAULT_MAX_MESSAGE_BYTES) -> bytes:
    """Validate metadata rules, then encode one JSON message as UTF-8 bytes."""
    if not isinstance(payload, Mapping):
        raise MqttMessageError("MQTT payload must be a JSON object.")
    _check_metadata_payload(payload, "payload")
    try:
        text = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise MqttMessageError(f"Could not encode MQTT payload: {exc}") from exc
    data = text.encode("utf-8")
    if len(data) > max_bytes:
        raise MqttMessageError(
            f"MQTT message is {len(data)} bytes; limit is {max_bytes} bytes."
        )
    return data


def decode_message(
    payload: bytes | bytearray | str,
    max_bytes: int = DEFAULT_MAX_MESSAGE_BYTES,
) -> dict[str, Any]:
    """Decode one UTF-8 JSON object. Raises MqttMessageError on any bad input."""
    if isinstance(payload, (bytes, bytearray)):
        if len(payload) > max_bytes:
            raise MqttMessageError(
                f"MQTT message is {len(payload)} bytes; limit is {max_bytes} bytes."
            )
        try:
            text = bytes(payload).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise MqttMessageError("MQTT message is not valid UTF-8.") from exc
    elif isinstance(payload, str):
        text = payload
        if len(text.encode("utf-8")) > max_bytes:
            raise MqttMessageError(f"MQTT message is larger than {max_bytes} bytes.")
    else:
        raise MqttMessageError(
            f"MQTT payload must be bytes or text, got {type(payload).__name__}."
        )
    text = text.strip()
    if not text:
        raise MqttMessageError("MQTT message is empty.")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise MqttMessageError(f"Invalid JSON in MQTT message: {exc.msg}.") from exc
    if not isinstance(data, dict):
        raise MqttMessageError("MQTT message must be a JSON object.")
    for key, value in data.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise MqttMessageError(f"MQTT field {key!r} must be a finite number.")
    _check_metadata_payload(data, "payload")
    return data


def _message_type(payload: Mapping[str, Any]) -> str:
    value = payload.get("type", payload.get("message_type", ""))
    return str(value).strip().lower() if value is not None else ""


# --------------------------------------------------------------------------- #
# Builders
# --------------------------------------------------------------------------- #
def build_sensor_reading_message(
    sensor: str,
    active: Any,
    timestamp: Optional[Any] = None,
    confidence: Optional[float] = None,
    device_id: Optional[str] = None,
) -> dict[str, Any]:
    name = str(sensor).strip().lower()
    if name not in {"pir", "mmwave"}:
        raise MqttMessageError(f"sensor must be 'pir' or 'mmwave', got {sensor!r}.")
    if not isinstance(active, bool):
        raise MqttMessageError(f"active must be true or false, got {active!r}.")
    payload: dict[str, Any] = {
        "schema": SCHEMA_SENSOR,
        "type": TYPE_SENSOR_READING,
        "sensor": name,
        "active": active,
        "timestamp": utc_timestamp(timestamp),
    }
    if confidence is not None:
        value = float(confidence)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise MqttMessageError(f"confidence must be in [0, 1], got {confidence!r}.")
        payload["confidence"] = value
    if device_id is not None:
        text = str(device_id).strip()
        if not text:
            raise MqttMessageError("device_id must not be empty.")
        payload["device_id"] = text
    return payload


def build_pir_message(
    active: bool,
    timestamp: Optional[Any] = None,
    confidence: Optional[float] = None,
    device_id: Optional[str] = None,
) -> dict[str, Any]:
    return build_sensor_reading_message("pir", active, timestamp, confidence, device_id)


def build_mmwave_message(
    active: bool,
    timestamp: Optional[Any] = None,
    confidence: Optional[float] = None,
    device_id: Optional[str] = None,
) -> dict[str, Any]:
    return build_sensor_reading_message("mmwave", active, timestamp, confidence, device_id)


def build_detection_event_message(
    event: EventRecord | Mapping[str, Any],
) -> dict[str, Any]:
    if isinstance(event, EventRecord):
        record = event
    elif isinstance(event, Mapping):
        try:
            record = EventRecord.from_dict(event)
        except EventValidationError as exc:
            raise MqttMessageError(str(exc)) from exc
    else:
        raise MqttMessageError(
            f"event must be an EventRecord or mapping, got {type(event).__name__}."
        )
    data = record.to_dict()
    _check_metadata_payload(data, "event")
    return {"schema": SCHEMA_EVENT, "type": TYPE_EVENT, "event": data}


def build_risk_alert_message(
    assessment: RiskAssessment | Mapping[str, Any],
    event_id: Optional[str] = None,
) -> dict[str, Any]:
    if isinstance(assessment, RiskAssessment):
        record = assessment
    elif isinstance(assessment, Mapping):
        try:
            record = RiskAssessment.from_dict(assessment)
        except Exception as exc:
            raise MqttMessageError(str(exc)) from exc
    else:
        raise MqttMessageError(
            "assessment must be a RiskAssessment or mapping, "
            f"got {type(assessment).__name__}."
        )
    if event_id is not None and record.event_id != event_id:
        raise MqttMessageError(
            f"Risk assessment event_id {record.event_id!r} does not match event {event_id!r}."
        )
    return {
        "schema": SCHEMA_RISK_ALERT,
        "type": TYPE_RISK_ALERT,
        "risk_assessment": record.to_dict(),
    }


def build_device_health_message(
    device_id: str,
    status: str = "online",
    timestamp: Optional[Any] = None,
    details: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    device = str(device_id).strip()
    if not device:
        raise MqttMessageError("device_id must not be empty.")
    state = str(status).strip().lower()
    if not state:
        raise MqttMessageError("status must not be empty.")
    extra = dict(details or {})
    _check_metadata_payload(extra, "details")
    return {
        "schema": SCHEMA_DEVICE_HEALTH,
        "type": TYPE_DEVICE_HEALTH,
        "device_id": device,
        "status": state,
        "timestamp": utc_timestamp(timestamp),
        "details": extra,
    }


def build_command_message(
    command: str,
    parameters: Optional[Mapping[str, Any]] = None,
    command_id: str = "",
    timestamp: Optional[Any] = None,
) -> dict[str, Any]:
    name = str(command).strip()
    if not name:
        raise MqttMessageError("command must not be empty.")
    extra = dict(parameters or {})
    _check_metadata_payload(extra, "parameters")
    return {
        "schema": SCHEMA_COMMAND,
        "type": TYPE_COMMAND,
        "command": name,
        "command_id": str(command_id),
        "parameters": extra,
        "timestamp": utc_timestamp(timestamp),
    }


def build_system_status_message(
    status: str,
    timestamp: Optional[Any] = None,
    details: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    state = str(status).strip()
    if not state:
        raise MqttMessageError("status must not be empty.")
    extra = dict(details or {})
    _check_metadata_payload(extra, "details")
    return {
        "schema": SCHEMA_SYSTEM_STATUS,
        "type": TYPE_SYSTEM_STATUS,
        "status": state,
        "timestamp": utc_timestamp(timestamp),
        "details": extra,
    }


# --------------------------------------------------------------------------- #
# Parsers
# --------------------------------------------------------------------------- #
def parse_command(payload: Mapping[str, Any]) -> Command:
    if not isinstance(payload, Mapping):
        raise MqttMessageError("Command payload must be a JSON object.")
    _check_metadata_payload(payload, "command")
    kind = _message_type(payload)
    if kind and kind != TYPE_COMMAND:
        raise MqttMessageError(f"Expected message type 'command', got {kind!r}.")
    name = payload.get("command", payload.get("name"))
    if not isinstance(name, str) or not name.strip():
        raise MqttMessageError("Command message needs a non-empty 'command' field.")
    command_id = payload.get("command_id", "")
    if command_id is None:
        command_id = ""
    if not isinstance(command_id, str):
        raise MqttMessageError("'command_id' must be a string.")
    parameters = payload.get("parameters", {})
    if not isinstance(parameters, Mapping):
        raise MqttMessageError("'parameters' must be a JSON object.")
    timestamp = payload.get("timestamp", "")
    if timestamp is not None and not isinstance(timestamp, str):
        raise MqttMessageError("'timestamp' must be a string.")
    return Command(
        command=name.strip(),
        command_id=command_id.strip(),
        parameters=dict(parameters),
        timestamp=(timestamp or "").strip(),
    )


def parse_system_status(payload: Mapping[str, Any]) -> SystemStatus:
    if not isinstance(payload, Mapping):
        raise MqttMessageError("System status payload must be a JSON object.")
    _check_metadata_payload(payload, "system_status")
    kind = _message_type(payload)
    if kind and kind != TYPE_SYSTEM_STATUS:
        raise MqttMessageError(f"Expected message type 'system_status', got {kind!r}.")
    status = payload.get("status")
    if not isinstance(status, str) or not status.strip():
        raise MqttMessageError("System status message needs a non-empty 'status' field.")
    timestamp = payload.get("timestamp")
    if timestamp is not None and not isinstance(timestamp, str):
        raise MqttMessageError("'timestamp' must be a string.")
    details = payload.get("details", {})
    if not isinstance(details, Mapping):
        raise MqttMessageError("'details' must be a JSON object.")
    return SystemStatus(
        status=status.strip(),
        timestamp=(timestamp or "").strip(),
        details=dict(details),
    )


def parse_device_health(payload: Mapping[str, Any]) -> DeviceHealth:
    if not isinstance(payload, Mapping):
        raise MqttMessageError("Device health payload must be a JSON object.")
    _check_metadata_payload(payload, "device_health")
    kind = _message_type(payload)
    if kind and kind != TYPE_DEVICE_HEALTH:
        raise MqttMessageError(f"Expected message type 'device_health', got {kind!r}.")
    device_id = payload.get("device_id")
    if not isinstance(device_id, str) or not device_id.strip():
        raise MqttMessageError("Device health message needs a non-empty 'device_id' field.")
    status = payload.get("status")
    if not isinstance(status, str) or not status.strip():
        raise MqttMessageError("Device health message needs a non-empty 'status' field.")
    timestamp = payload.get("timestamp")
    if timestamp is not None and not isinstance(timestamp, str):
        raise MqttMessageError("'timestamp' must be a string.")
    details = payload.get("details", {})
    if not isinstance(details, Mapping):
        raise MqttMessageError("'details' must be a JSON object.")
    return DeviceHealth(
        device_id=device_id.strip(),
        status=status.strip().lower(),
        timestamp=(timestamp or "").strip(),
        details=dict(details),
    )


def parse_detection_event(payload: Mapping[str, Any]) -> EventRecord:
    if not isinstance(payload, Mapping):
        raise MqttMessageError("Event message must be a JSON object.")
    _check_metadata_payload(payload, "event_message")
    kind = _message_type(payload)
    if kind and kind != TYPE_EVENT:
        raise MqttMessageError(f"Expected message type 'event', got {kind!r}.")
    body = payload.get("event", payload)
    if not isinstance(body, Mapping):
        raise MqttMessageError("'event' must be a JSON object.")
    try:
        record = EventRecord.from_dict(body)
    except EventValidationError as exc:
        raise MqttMessageError(str(exc)) from exc
    _check_metadata_payload(record.to_dict(), "event")
    return record


def parse_risk_alert(payload: Mapping[str, Any]) -> RiskAssessment:
    if not isinstance(payload, Mapping):
        raise MqttMessageError("Risk alert message must be a JSON object.")
    _check_metadata_payload(payload, "risk_alert_message")
    kind = _message_type(payload)
    if kind and kind != TYPE_RISK_ALERT:
        raise MqttMessageError(f"Expected message type 'risk_alert', got {kind!r}.")
    body = payload.get("risk_assessment", payload)
    if not isinstance(body, Mapping):
        raise MqttMessageError("'risk_assessment' must be a JSON object.")
    try:
        return RiskAssessment.from_dict(body)
    except Exception as exc:
        raise MqttMessageError(str(exc)) from exc
