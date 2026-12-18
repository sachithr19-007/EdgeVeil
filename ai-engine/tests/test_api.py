"""Tests for EdgeVeil Module 7: Flask backend REST API."""

from __future__ import annotations

import json

import pytest

from api import EventStore, create_app
from api.api_validation import ApiValidationError, validate_event_payload
from config import ApiConfig, RiskScoringConfig


def make_event(event_id: str = "evt_0001", **overrides):
    payload = {
        "event_id": event_id,
        "event_type": "NIGHT_TIME_PRESENCE",
        "start_timestamp": "2026-01-01T23:00:00+00:00",
        "end_timestamp": "2026-01-01T23:00:05+00:00",
        "track_ids": [1],
        "confidence": 0.7,
        "evidence": ["person observed at night"],
        "source_modules": ["detection"],
        "zone_id": "doorstep",
        "status": "confirmed",
        "metadata": {"face_count": 1},
    }
    payload.update(overrides)
    return payload


@pytest.fixture
def app(tmp_path):
    store = EventStore(RiskScoringConfig(), db_path=tmp_path / "api_test.db")
    application = create_app(ApiConfig(host="127.0.0.1", port=5000), store=store)
    application.config.update(TESTING=True)
    return application


@pytest.fixture
def client(app):
    return app.test_client()


def post_event(client, payload):
    return client.post("/api/events", data=json.dumps(payload), content_type="application/json")


# --------------------------------------------------------------------------- #
# GET /health
# --------------------------------------------------------------------------- #
def test_health_returns_api_status(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "ok"
    assert data["service"] == "edgeveil-api"
    assert data["module"] == 7
    assert "event_classification" in data["modules"]
    assert "risk_scoring" in data["modules"]
    assert data["event_count"] == 0
    assert data["risk_count"] == 0
    assert data["metadata_only"] is True
    assert "timestamp" in data


def test_health_counts_change_after_post(client):
    assert post_event(client, make_event()).status_code == 201
    data = client.get("/health").get_json()
    assert data["event_count"] == 1
    assert data["risk_count"] == 1


# --------------------------------------------------------------------------- #
# POST /api/events and GET /api/events
# --------------------------------------------------------------------------- #
def test_post_event_returns_event_and_risk_assessment(client):
    response = post_event(client, make_event())
    assert response.status_code == 201
    data = response.get_json()
    assert data["event"]["event_id"] == "evt_0001"
    assert data["event"]["event_type"] == "NIGHT_TIME_PRESENCE"
    assessment = data["risk_assessment"]
    assert assessment["event_id"] == "evt_0001"
    assert assessment["event_type"] == "NIGHT_TIME_PRESENCE"
    assert 0 <= assessment["risk_score"] <= 100
    assert assessment["risk_category"] in {"LOW", "MODERATE", "HIGH", "CRITICAL"}
    assert "explanation" in assessment
    assert "adjustments" in assessment


def test_post_event_scoring_uses_module_6_engine(app, client):
    from risk_scoring import RiskEngine

    payload = make_event()
    response = post_event(client, payload)
    expected = RiskEngine(RiskScoringConfig()).assess(payload)
    assert response.get_json()["risk_assessment"]["risk_score"] == expected.risk_score
    assert response.get_json()["risk_assessment"]["risk_category"] == expected.risk_category.value


def test_post_duplicate_event_returns_409(client):
    assert post_event(client, make_event()).status_code == 201
    response = post_event(client, make_event())
    assert response.status_code == 409
    assert response.get_json()["error"]["code"] == "duplicate_event"


def test_list_events_empty(client):
    response = client.get("/api/events")
    assert response.status_code == 200
    assert response.get_json() == {"count": 0, "events": []}


def test_list_events_returns_stored_events(client):
    post_event(client, make_event("evt_0001"))
    post_event(
        client,
        make_event(
            "evt_0002",
            event_type="PACKAGE_DELIVERED",
            start_timestamp="2026-01-01T12:00:00+00:00",
            end_timestamp="2026-01-01T12:00:05+00:00",
            evidence=["package confirmed at doorstep"],
        ),
    )
    data = client.get("/api/events").get_json()
    assert data["count"] == 2
    assert [item["event_id"] for item in data["events"]] == ["evt_0001", "evt_0002"]


def test_list_events_filter_by_event_type(client):
    post_event(client, make_event("evt_0001"))
    post_event(
        client,
        make_event(
            "evt_0002",
            event_type="NORMAL_VISITOR",
            start_timestamp="2026-01-01T12:00:00+00:00",
            end_timestamp="2026-01-01T12:00:05+00:00",
            evidence=["visitor arrived"],
        ),
    )
    data = client.get("/api/events?event_type=NORMAL_VISITOR").get_json()
    assert data["count"] == 1
    assert data["events"][0]["event_id"] == "evt_0002"


def test_list_events_invalid_event_type_filter_returns_400(client):
    response = client.get("/api/events?event_type=NOT_A_TYPE")
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_query"


def test_get_event_by_id(client):
    post_event(client, make_event())
    response = client.get("/api/events/evt_0001")
    assert response.status_code == 200
    assert response.get_json()["event_id"] == "evt_0001"
    assert response.get_json()["zone_id"] == "doorstep"


def test_get_missing_event_returns_404_json(client):
    response = client.get("/api/events/evt_missing")
    assert response.status_code == 404
    assert response.is_json
    assert response.get_json()["error"]["code"] == "event_not_found"


# --------------------------------------------------------------------------- #
# Risks endpoints
# --------------------------------------------------------------------------- #
def test_list_risks_empty(client):
    response = client.get("/api/risks")
    assert response.status_code == 200
    assert response.get_json() == {"count": 0, "risks": []}


def test_list_risks_returns_assessments(client):
    post_event(client, make_event("evt_0001"))
    post_event(
        client,
        make_event(
            "evt_0002",
            event_type="PACKAGE_REMOVED",
            start_timestamp="2026-01-01T12:00:00+00:00",
            end_timestamp="2026-01-01T12:00:05+00:00",
            evidence=["package removed"],
        ),
    )
    data = client.get("/api/risks").get_json()
    assert data["count"] == 2
    assert {item["event_id"] for item in data["risks"]} == {"evt_0001", "evt_0002"}


def test_get_risk_for_event(client):
    created = post_event(client, make_event()).get_json()
    response = client.get("/api/risks/evt_0001")
    assert response.status_code == 200
    assert response.get_json()["assessment_id"] == created["risk_assessment"]["assessment_id"]
    assert response.get_json()["event_id"] == "evt_0001"


def test_get_missing_risk_returns_404_json(client):
    response = client.get("/api/risks/evt_missing")
    assert response.status_code == 404
    assert response.is_json
    assert response.get_json()["error"]["code"] == "risk_not_found"


# --------------------------------------------------------------------------- #
# Validation and error handling
# --------------------------------------------------------------------------- #
def test_post_malformed_json_returns_400(client):
    response = client.post("/api/events", data="{bad json", content_type="application/json")
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_json"


def test_post_empty_body_returns_400(client):
    response = client.post("/api/events", data="", content_type="application/json")
    assert response.status_code == 400


def test_post_non_json_content_type_returns_415(client):
    response = client.post("/api/events", data="event_id=evt_1", content_type="text/plain")
    assert response.status_code == 415
    assert response.get_json()["error"]["code"] == "unsupported_media_type"


def test_post_non_object_json_returns_400(client):
    response = client.post("/api/events", data=json.dumps([1, 2, 3]), content_type="application/json")
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_metadata"


def test_post_missing_required_field_returns_400(client):
    payload = make_event()
    del payload["event_type"]
    response = post_event(client, payload)
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_event"


def test_post_invalid_event_type_returns_400(client):
    response = post_event(client, make_event(event_type="ALIEN_ATTACK"))
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_event"


def test_post_invalid_confidence_returns_400(client):
    response = post_event(client, make_event(confidence=1.5))
    assert response.status_code == 400


def test_post_invalid_timestamp_returns_400(client):
    response = post_event(client, make_event(start_timestamp="not-a-time"))
    assert response.status_code == 400


def test_post_without_evidence_returns_400(client):
    response = post_event(client, make_event(evidence=[]))
    assert response.status_code == 400


def test_post_rejects_raw_frame_top_level_key(client):
    response = post_event(client, make_event(image_path="input/frame.jpg"))
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_metadata"


def test_post_rejects_raw_frame_in_metadata(client):
    response = post_event(client, make_event(metadata={"raw_frame": "abc"}))
    assert response.status_code == 400


def test_post_rejects_frame_pixels_in_metadata(client):
    response = post_event(client, make_event(metadata={"pixels": [[0, 1], [2, 3]]}))
    assert response.status_code == 400


def test_post_rejects_data_uri_even_in_metadata(client):
    response = post_event(
        client,
        make_event(metadata={"note": "data:image/jpeg;base64,AAAA"}),
    )
    assert response.status_code == 400


def test_post_accepts_approved_masked_image_reference(client):
    path = "output/privacy/images/frame_0001_masked.jpg"
    response = post_event(client, make_event(metadata={"masked_preview_path": path}))
    assert response.status_code == 201
    stored = client.get("/api/events/evt_0001").get_json()
    assert stored["metadata"]["masked_preview_path"] == path


def test_post_rejects_non_masked_image_reference(client):
    response = post_event(
        client,
        make_event(metadata={"masked_preview_path": "input/frame_0001.jpg"}),
    )
    assert response.status_code == 400


def test_post_rejects_raw_preview_key_in_metadata(client):
    response = post_event(
        client,
        make_event(metadata={"masked_preview_path": "output/privacy/masked.jpg", "image": "x"}),
    )
    assert response.status_code == 400


def test_post_rejects_http_masked_reference(client):
    response = post_event(
        client,
        make_event(metadata={"masked_preview_path": "https://example.com/masked.jpg"}),
    )
    assert response.status_code == 400


def test_request_too_large_returns_413_json():
    app = create_app(ApiConfig(host="127.0.0.1", port=5000, max_request_bytes=200))
    app.config.update(TESTING=True)
    client = app.test_client()
    response = client.post(
        "/api/events",
        data=json.dumps(make_event(metadata={"note": "x" * 500})),
        content_type="application/json",
    )
    assert response.status_code == 413
    assert response.get_json()["error"]["code"] == "payload_too_large"


def test_unknown_route_returns_json_404(client):
    response = client.get("/api/unknown")
    assert response.status_code == 404
    assert response.is_json
    assert response.get_json()["error"]["code"] == "not_found"


def test_unsupported_method_returns_json_405(client):
    response = client.delete("/api/events")
    assert response.status_code == 405
    assert response.is_json
    assert response.get_json()["error"]["code"] == "method_not_allowed"


# --------------------------------------------------------------------------- #
# Validation helper and config
# --------------------------------------------------------------------------- #
def test_validate_event_payload_unit():
    validate_event_payload(make_event())
    with pytest.raises(ApiValidationError):
        validate_event_payload(make_event(frame="abc"))
    with pytest.raises(ApiValidationError):
        validate_event_payload(make_event(metadata={"masked_preview_path": "input/raw.jpg"}))


def test_api_config_defaults():
    config = ApiConfig()
    assert config.host == "127.0.0.1"
    assert config.port == 5000
    assert config.max_request_bytes == 65536


def test_api_config_from_env(monkeypatch):
    monkeypatch.setenv("EDGEVEIL_API_HOST", "0.0.0.0")
    monkeypatch.setenv("EDGEVEIL_API_PORT", "8080")
    monkeypatch.setenv("EDGEVEIL_API_MAX_BODY_BYTES", "1024")
    config = ApiConfig.from_env()
    assert config.host == "0.0.0.0"
    assert config.port == 8080
    assert config.max_request_bytes == 1024


def test_api_config_validation():
    with pytest.raises(ValueError):
        ApiConfig(host="")
    with pytest.raises(ValueError):
        ApiConfig(port=0)
    with pytest.raises(ValueError):
        ApiConfig(port=70000)
    with pytest.raises(ValueError):
        ApiConfig(port=True)
    with pytest.raises(ValueError):
        ApiConfig(max_request_bytes=0)
    with pytest.raises(ValueError):
        ApiConfig(port=-1)


def test_store_reset_clears_events_and_risks(tmp_path):
    store = EventStore(RiskScoringConfig(), db_path=tmp_path / "reset.db")
    app = create_app(ApiConfig(), store=store)
    client = app.test_client()
    assert post_event(client, make_event()).status_code == 201
    assert store.event_count == 1
    assert store.risk_count == 1
    store.reset()
    assert store.event_count == 0
    assert store.risk_count == 0
    assert client.get("/api/events").get_json()["count"] == 0
