"""JSON bridge between the Node.js backend and the Python AI/risk engine.

The process is long-lived. It reads one JSON object per line from stdin and
writes one JSON object per line to stdout. A single RiskEngine instance is
kept in memory so repeated-activity history is preserved across requests.

Actions:
  score_event  Validate a Module 5 event payload and score it with Module 6.
  record_audit Record an audit row through Module 8.
  health       Return a simple readiness response.
"""
import json
import sys
from pathlib import Path

AI_ENGINE_DIR = Path(__file__).resolve().parents[2]
if str(AI_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_ENGINE_DIR))

from api.api_validation import ApiValidationError, validate_event_payload
from config import MqttConfig, RiskScoringConfig, SensorFusionConfig
from mqtt.messages import (
    MqttMessageError,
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
    parse_device_health,
    parse_system_status,
)
from mqtt.bridge import SensorFusionBridge
from event_classification.event_models import EventRecord
from event_classification.event_utils import EventClassificationError, EventValidationError
from risk_scoring.risk_engine import RiskEngine
from risk_scoring.risk_utils import RiskScoringError


def utc_now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def handle_request(request: dict) -> dict:
    action = request.get("action")
    if action == "health":
        return {"ok": True, "status": "ok"}

    if action == "validate_event":
        try:
            payload = validate_event_payload(request.get("payload"))
            event = EventRecord.from_dict(payload)
            return {"ok": True, "event": event.to_dict()}
        except ApiValidationError as exc:
            return {"ok": False, "status": 400, "code": "invalid_metadata", "message": str(exc)}
        except EventValidationError as exc:
            return {"ok": False, "status": 400, "code": "invalid_event", "message": str(exc)}
        except EventClassificationError as exc:
            return {"ok": False, "status": 400, "code": "invalid_event", "message": str(exc)}
        except Exception as exc:  # pragma: no cover - defensive
            return {"ok": False, "status": 500, "code": "internal_error", "message": str(exc)}

    if action == "score_event":
        try:
            payload = validate_event_payload(request.get("payload"))
            event = EventRecord.from_dict(payload)
            assessment = ENGINE.assess(event)
            return {
                "ok": True,
                "event": event.to_dict(),
                "risk_assessment": assessment.to_dict(),
            }
        except ApiValidationError as exc:
            return {"ok": False, "status": 400, "code": "invalid_metadata", "message": str(exc)}
        except EventValidationError as exc:
            return {"ok": False, "status": 400, "code": "invalid_event", "message": str(exc)}
        except EventClassificationError as exc:
            return {"ok": False, "status": 400, "code": "invalid_event", "message": str(exc)}
        except RiskScoringError as exc:
            return {"ok": False, "status": 400, "code": "risk_scoring_error", "message": str(exc)}
        except Exception as exc:  # pragma: no cover - defensive
            return {"ok": False, "status": 500, "code": "internal_error", "message": str(exc)}

    if action == "record_audit":
        try:
            from database.event_store import DatabaseEventStore

            store = DatabaseEventStore(db_path=Path(request["db_path"]))
            store.record_audit(
                request["audit_action"],
                request["entity_type"],
                request["entity_id"],
                request.get("details", {}),
            )
            return {"ok": True}
        except Exception as exc:
            return {"ok": False, "status": 500, "code": "audit_error", "message": str(exc)}

    if action == "sensor_handle_payload":
        try:
            decision = SENSOR_BRIDGE.handle_payload(
                request.get("payload"), topic=request.get("topic")
            )
            return {
                "ok": True,
                "decision": None if decision is None else decision.to_dict(),
            }
        except Exception as exc:
            return {"ok": False, "status": 400, "code": "sensor_error", "message": str(exc)}

    if action == "mqtt_decode_message":
        try:
            data = decode_message(request.get("payload"), max_bytes=request.get("max_bytes", 65536))
            return {"ok": True, "message": data}
        except MqttMessageError as exc:
            return {"ok": False, "status": 400, "code": "invalid_message", "message": str(exc)}

    if action == "mqtt_encode_message":
        try:
            data = encode_message(request.get("payload"), max_bytes=request.get("max_bytes", 65536))
            return {"ok": True, "text": data.decode("utf-8")}
        except MqttMessageError as exc:
            return {"ok": False, "status": 400, "code": "invalid_message", "message": str(exc)}

    builders = {
        "mqtt_build_sensor_reading_message": lambda r: build_sensor_reading_message(
            r["sensor"], r["active"], timestamp=r.get("timestamp"),
            confidence=r.get("confidence"), device_id=r.get("device_id")
        ),
        "mqtt_build_pir_message": lambda r: build_pir_message(
            r["active"], timestamp=r.get("timestamp"),
            confidence=r.get("confidence"), device_id=r.get("device_id")
        ),
        "mqtt_build_mmwave_message": lambda r: build_mmwave_message(
            r["active"], timestamp=r.get("timestamp"),
            confidence=r.get("confidence"), device_id=r.get("device_id")
        ),
        "mqtt_build_device_health_message": lambda r: build_device_health_message(
            r["device_id"], status=r.get("status", "online"),
            timestamp=r.get("timestamp"), details=r.get("details")
        ),
        "mqtt_build_command_message": lambda r: build_command_message(
            r["command"], parameters=r.get("parameters"),
            command_id=r.get("command_id", ""), timestamp=r.get("timestamp")
        ),
        "mqtt_build_system_status_message": lambda r: build_system_status_message(
            r["status"], timestamp=r.get("timestamp"), details=r.get("details")
        ),
    }
    if action in builders:
        try:
            return {"ok": True, "message": builders[action](request)}
        except MqttMessageError as exc:
            return {"ok": False, "status": 400, "code": "invalid_message", "message": str(exc)}

    if action == "mqtt_build_event_message":
        try:
            return {"ok": True, "message": build_detection_event_message(request.get("event"))}
        except MqttMessageError as exc:
            return {"ok": False, "status": 400, "code": "invalid_message", "message": str(exc)}

    if action == "mqtt_build_risk_alert_message":
        try:
            return {"ok": True, "message": build_risk_alert_message(
                request.get("assessment"), event_id=request.get("event_id")
            )}
        except MqttMessageError as exc:
            return {"ok": False, "status": 400, "code": "invalid_message", "message": str(exc)}

    parsers = {
        "mqtt_parse_command": (parse_command, "command"),
        "mqtt_parse_system_status": (parse_system_status, "system_status"),
        "mqtt_parse_device_health": (parse_device_health, "device_health"),
    }
    if action in parsers:
        try:
            parsed = parsers[action][0](request.get("payload"))
            return {"ok": True, "parsed": parsed.to_dict()}
        except MqttMessageError as exc:
            return {"ok": False, "status": 400, "code": "invalid_message", "message": str(exc)}

    return {"ok": False, "status": 400, "code": "bad_request", "message": f"Unknown action {action!r}."}


ENGINE = RiskEngine(RiskScoringConfig.from_env())
SENSOR_BRIDGE = SensorFusionBridge(sensor_config=SensorFusionConfig.from_env())


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        request_id = None
        try:
            request = json.loads(line)
            request_id = request.get("id") if isinstance(request, dict) else None
            result = handle_request(request if isinstance(request, dict) else {})
        except json.JSONDecodeError as exc:
            result = {"ok": False, "status": 400, "code": "invalid_json", "message": str(exc)}
        except Exception as exc:  # pragma: no cover - defensive
            result = {"ok": False, "status": 500, "code": "internal_error", "message": str(exc)}
        response = {"id": request_id, **result}
        sys.stdout.write(json.dumps(response) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
