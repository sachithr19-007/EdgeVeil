"""Flask REST API for EdgeVeil (Module 7).

Routes:
    GET  /health                  API and service status.
    GET  /api/events              List stored event records.
    POST /api/events              Validate and store event metadata, then score risk.
    GET  /api/events/<event_id>   Get one event record.
    GET  /api/risks               List risk assessments.
    GET  /api/risks/<event_id>    Get the risk assessment for one event.

The API accepts metadata only. Raw camera frames are never accepted, stored or
sent. Event validation uses Module 5 and risk scoring uses Module 6.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from flask import Flask, jsonify, request
from werkzeug.exceptions import HTTPException

from api.api_store import DatabaseError, DuplicateEventError, EventStore
from api.api_validation import (
    ApiValidationError,
    validate_event_payload,
)
from config import ApiConfig
from event_classification.event_models import EventType
from event_classification.event_utils import (
    EventClassificationError,
    EventValidationError,
)
from risk_scoring.risk_models import RiskCategory
from risk_scoring.risk_utils import (
    RiskScoringError,
    format_risk_timestamp,
    utc_now,
)

LOGGER = logging.getLogger(__name__)

SERVICE_NAME = "edgeveil-api"
SERVICE_MODULES = ("event_classification", "risk_scoring")
JSON_MAX_BODY_DEFAULT = 65536


def _error(code: str, message: str, status: int):
    response = jsonify({"error": {"code": code, "message": message}})
    response.status_code = status
    return response


def _json_body() -> Any:
    if not request.is_json:
        raise _HttpError(
            415,
            "unsupported_media_type",
            "Content-Type must be application/json. Raw frames are not accepted.",
        )
    body = request.get_json(silent=True)
    if body is None:
        raise _HttpError(400, "invalid_json", "Request body is missing or not valid JSON.")
    return body


class _HttpError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def create_app(
    config: Optional[ApiConfig] = None,
    store: Optional[EventStore] = None,
    publisher: Optional[Any] = None,
    audit_logger: Optional[Any] = None,
) -> Flask:
    """Create the Flask application.

    ``publisher`` is an optional Module 9 MQTT publisher. When given, a new event
    and its risk assessment are published after they are stored. A publish
    failure is logged and never fails the HTTP request.
    """
    api_config = config or ApiConfig.from_env()
    event_store = store or EventStore()
    app = Flask(__name__)

    def _audit(action: str, path: str, status: str, metadata: dict[str, Any]) -> None:
        recorder = audit_logger
        if recorder is None and hasattr(event_store, "record_audit"):
            recorder = event_store
        if recorder is None:
            return
        try:
            if hasattr(recorder, "log_api_access") and action == "api_access":
                recorder.log_api_access(
                    metadata["method"], path, metadata["status_code"]
                )
            elif hasattr(recorder, "log_api_error") and action == "api_error":
                recorder.log_api_error(
                    metadata["method"], path, metadata["status_code"]
                )
            elif hasattr(recorder, "record"):
                recorder.record(action, "api", path, status=status, metadata=metadata)
            elif hasattr(recorder, "record_audit"):
                recorder.record_audit(action, "api", path, {"status": status, **metadata})
        except Exception:
            LOGGER.debug("Audit logging failed", exc_info=True)

    @app.after_request
    def _audit_request(response):
        try:
            status_code = int(response.status_code)
            metadata = {
                "method": request.method,
                "status_code": status_code,
            }
            if status_code < 400:
                _audit("api_access", request.path, "success", metadata)
            else:
                _audit("api_error", request.path, "error", metadata)
        except Exception:
            LOGGER.debug("Audit logging failed", exc_info=True)
        return response
    app.config["MAX_CONTENT_LENGTH"] = api_config.max_request_bytes
    app.config["EDGEVEIL_API_CONFIG"] = api_config
    app.config["EVENT_STORE"] = event_store
    app.json.sort_keys = False

    @app.errorhandler(_HttpError)
    def handle_http_error(error: _HttpError):
        return _error(error.code, error.message, error.status)

    @app.errorhandler(HTTPException)
    def handle_flask_http_error(error: HTTPException):
        status = int(error.code or 500)
        codes = {
            400: "bad_request",
            404: "not_found",
            405: "method_not_allowed",
            413: "payload_too_large",
            415: "unsupported_media_type",
        }
        if status == 413:
            message = (
                "Request body is too large. The API accepts small metadata-only "
                "JSON bodies, never frames."
            )
        else:
            message = error.description or "Request failed."
        return _error(codes.get(status, "http_error"), message, status)

    @app.errorhandler(DatabaseError)
    def handle_database_error(error: DatabaseError):
        LOGGER.error("Database error: %s", error)
        return _error(
            "database_error",
            "The database is unavailable or contains invalid data.",
            503,
        )

    @app.errorhandler(Exception)
    def handle_unexpected_error(error: Exception):
        LOGGER.exception("Unhandled API error: %s", error)
        return _error("internal_error", "Internal server error.", 500)

    @app.get("/health")
    def health():
        return (
            jsonify(
                {
                    "status": "ok",
                    "service": SERVICE_NAME,
                    "module": 7,
                    "modules": list(SERVICE_MODULES),
                    "event_count": event_store.event_count,
                    "risk_count": event_store.risk_count,
                    "metadata_only": True,
                    "storage": (
                        "sqlite" if hasattr(event_store, "database") else "memory"
                    ),
                    "timestamp": format_risk_timestamp(utc_now()),
                }
            ),
            200,
        )

    @app.get("/api/events")
    def list_events():
        events = event_store.list_events()
        raw_type = request.args.get("event_type")
        if raw_type is not None and raw_type.strip() != "":
            try:
                wanted = EventType.from_value(raw_type).value
            except EventValidationError as exc:
                return _error("invalid_query", str(exc), 400)
            events = [item for item in events if item.event_type.value == wanted]
        return (
            jsonify(
                {
                    "count": len(events),
                    "events": [item.to_dict() for item in events],
                }
            ),
            200,
        )

    @app.post("/api/events")
    def create_event():
        body = _json_body()
        try:
            payload = validate_event_payload(body)
        except ApiValidationError as exc:
            return _error("invalid_metadata", str(exc), 400)
        try:
            event, assessment = event_store.add_event(payload)
        except ApiValidationError as exc:
            return _error("invalid_metadata", str(exc), 400)
        except EventValidationError as exc:
            return _error("invalid_event", str(exc), 400)
        except DuplicateEventError as exc:
            return _error("duplicate_event", str(exc), 409)
        except EventClassificationError as exc:
            return _error("invalid_event", str(exc), 400)
        except RiskScoringError as exc:
            return _error("risk_scoring_error", str(exc), 400)
        except DatabaseError as exc:
            LOGGER.error("Database error: %s", exc)
            return _error(
                "database_error",
                "The database is unavailable or contains invalid data.",
                503,
            )
        if publisher is not None:
            try:
                publisher.publish_event_and_risk(event, assessment)
            except Exception as exc:
                LOGGER.warning("Could not publish event to MQTT: %s", exc)
        return (
            jsonify(
                {
                    "event": event.to_dict(),
                    "risk_assessment": assessment.to_dict(),
                }
            ),
            201,
        )

    @app.get("/api/events/<event_id>")
    def get_event(event_id: str):
        event = event_store.get_event(event_id)
        if event is None:
            return _error("event_not_found", f"Event {event_id!r} was not found.", 404)
        return jsonify(event.to_dict()), 200

    @app.get("/api/risks")
    def list_risks():
        event_type = request.args.get("event_type")
        if event_type is not None and event_type.strip() == "":
            event_type = None
        risk_category = request.args.get("risk_category")
        if risk_category is not None and risk_category.strip() == "":
            risk_category = None
        try:
            if event_type is not None:
                event_type = EventType.from_value(event_type).value
            if risk_category is not None:
                risk_category = RiskCategory.from_value(risk_category).value
        except (EventValidationError, RiskScoringError, ValueError) as exc:
            return _error("invalid_query", str(exc), 400)
        risks = event_store.list_risks(
            event_type=event_type, risk_category=risk_category
        )
        return (
            jsonify(
                {
                    "count": len(risks),
                    "risks": [item.to_dict() for item in risks],
                }
            ),
            200,
        )

    @app.get("/api/risks/<event_id>")
    def get_risk(event_id: str):
        assessment = event_store.get_risk(event_id)
        if assessment is None:
            return (
                _error(
                    "risk_not_found",
                    f"Risk assessment for event {event_id!r} was not found.",
                    404,
                )
            )
        return jsonify(assessment.to_dict()), 200

    return app
