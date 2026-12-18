"""Tests for EdgeVeil Module 8: SQLite database management."""

from __future__ import annotations

import json
import sqlite3

import pytest

from api import EventStore, create_app
from config import ApiConfig, DatabaseConfig, RiskScoringConfig
from database import (
    Database,
    DatabaseCorruptionError,
    DatabaseError,
    DatabaseEventStore,
    DuplicateEventError,
    EXPECTED_TABLES,
)
from database.validation import MetadataValidationError
from event_classification.event_utils import EventValidationError
from risk_scoring.risk_utils import RiskScoringError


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
def store(tmp_path):
    return DatabaseEventStore(db_path=tmp_path / "edgeveil_test.db")


# --------------------------------------------------------------------------- #
# Configuration and schema
# --------------------------------------------------------------------------- #
def test_database_config_defaults():
    config = DatabaseConfig()
    assert config.database_path.name == "edgeveil.db"
    assert config.busy_timeout_ms == 5000


def test_database_config_from_env(monkeypatch, tmp_path):
    target = tmp_path / "custom" / "edgeveil.db"
    monkeypatch.setenv("EDGEVEIL_DATABASE_PATH", str(target))
    monkeypatch.setenv("EDGEVEIL_DATABASE_TIMEOUT_MS", "1500")
    config = DatabaseConfig.from_env()
    assert config.database_path == target.resolve()
    assert config.busy_timeout_ms == 1500


def test_database_config_validation():
    with pytest.raises(ValueError):
        DatabaseConfig(busy_timeout_ms=-1)
    with pytest.raises(ValueError):
        DatabaseConfig(busy_timeout_ms=True)


def test_schema_creates_all_tables(tmp_path):
    db_path = tmp_path / "nested" / "schema.db"
    database = Database(DatabaseConfig(database_path=db_path))
    assert db_path.exists()
    names = set(database.table_names())
    for table in EXPECTED_TABLES:
        assert table in names
    assert database.has_expected_tables() is True


def test_schema_has_no_raw_frame_columns(tmp_path):
    db_path = tmp_path / "columns.db"
    Database(DatabaseConfig(database_path=db_path))
    connection = sqlite3.connect(db_path)
    try:
        for table in EXPECTED_TABLES:
            columns = [row[1].lower() for row in connection.execute(f"PRAGMA table_info({table})")]
            for name in columns:
                assert "frame" not in name
                assert "pixel" not in name
                assert "image_blob" not in name
    finally:
        connection.close()


# --------------------------------------------------------------------------- #
# Event CRUD
# --------------------------------------------------------------------------- #
def test_create_and_read_event_and_risk(store):
    event, assessment = store.add_event(make_event())
    assert event.event_id == "evt_0001"
    assert assessment.event_id == "evt_0001"
    assert 0 <= assessment.risk_score <= 100
    assert store.event_count == 1
    assert store.risk_count == 1

    loaded = store.get_event("evt_0001")
    assert loaded is not None
    assert loaded.to_dict() == event.to_dict()
    risk = store.get_risk("evt_0001")
    assert risk is not None
    assert risk.to_dict() == assessment.to_dict()


def test_metadata_round_trips_through_sqlite(store):
    metadata = {
        "note": "it's a test with 'quotes' and \"double\" quotes",
        "masked_preview_path": "output/privacy/images/frame_0001_masked.jpg",
        "nested": {"count": 2, "tags": ["a", "b"]},
    }
    store.add_event(make_event(metadata=metadata))
    loaded = store.get_event("evt_0001")
    assert loaded is not None
    assert loaded.metadata == metadata


def test_list_events_in_order_and_filter(store):
    store.add_event(make_event("evt_0001"))
    store.add_event(
        make_event(
            "evt_0002",
            event_type="NORMAL_VISITOR",
            start_timestamp="2026-01-01T12:00:00+00:00",
            end_timestamp="2026-01-01T12:00:05+00:00",
            evidence=["visitor arrived"],
        )
    )
    all_events = store.list_events()
    assert [item.event_id for item in all_events] == ["evt_0001", "evt_0002"]
    filtered = store.list_events(event_type="NORMAL_VISITOR")
    assert [item.event_id for item in filtered] == ["evt_0002"]


def test_list_events_invalid_filter_raises(store):
    with pytest.raises(EventValidationError):
        store.list_events(event_type="NOT_A_TYPE")


def test_get_missing_event_and_risk_returns_none(store):
    assert store.get_event("evt_missing") is None
    assert store.get_risk("evt_missing") is None
    assert store.event_exists("evt_missing") is False


def test_delete_event_removes_risk_and_records_audit(store):
    store.add_event(make_event())
    assert store.delete_event("evt_0001") is True
    assert store.event_count == 0
    assert store.risk_count == 0
    assert store.get_event("evt_0001") is None
    assert store.get_risk("evt_0001") is None
    assert store.delete_event("evt_0001") is False
    actions = [item["action"] for item in store.list_audit(entity_id="evt_0001")]
    assert actions == ["event_created", "event_deleted"]


def test_duplicate_event_is_rejected_and_not_scored_again(store):
    store.add_event(make_event())
    with pytest.raises(DuplicateEventError):
        store.add_event(make_event())
    assert store.event_count == 1
    assert store.risk_count == 1


def test_add_event_rejects_invalid_event_without_writing(store):
    payload = make_event()
    del payload["event_type"]
    with pytest.raises(EventValidationError):
        store.add_event(payload)
    assert store.event_count == 0
    assert store.risk_count == 0
    assert store.list_audit() == []


def test_add_event_rejects_raw_frame_metadata(store):
    with pytest.raises(MetadataValidationError):
        store.add_event(make_event(metadata={"raw_frame": "abc"}))
    with pytest.raises(MetadataValidationError):
        store.add_event(make_event(image_path="input/frame.jpg"))
    with pytest.raises(MetadataValidationError):
        store.add_event(make_event(metadata={"masked_preview_path": "input/raw.jpg"}))
    assert store.event_count == 0


def test_add_event_accepts_approved_masked_reference(store):
    path = "output/privacy/images/frame_0001_masked.jpg"
    store.add_event(make_event(metadata={"masked_preview_path": path}))
    loaded = store.get_event("evt_0001")
    assert loaded is not None
    assert loaded.metadata["masked_preview_path"] == path


# --------------------------------------------------------------------------- #
# Risk retrieval, filtering and audit
# --------------------------------------------------------------------------- #
def test_list_risks_filter_by_event_type_and_category(store):
    _, night_risk = store.add_event(make_event("evt_0001"))
    store.add_event(
        make_event(
            "evt_0002",
            event_type="PACKAGE_DELIVERED",
            start_timestamp="2026-01-01T12:00:00+00:00",
            end_timestamp="2026-01-01T12:00:05+00:00",
            evidence=["package confirmed at doorstep"],
        )
    )
    by_type = store.list_risks(event_type="NIGHT_TIME_PRESENCE")
    assert [item.event_id for item in by_type] == ["evt_0001"]
    by_category = store.list_risks(risk_category=night_risk.risk_category.value)
    assert any(item.event_id == "evt_0001" for item in by_category)
    assert all(
        item.risk_category.value == night_risk.risk_category.value
        for item in by_category
    )


def test_list_risks_invalid_filter_raises(store):
    with pytest.raises(EventValidationError):
        store.list_risks(event_type="NOT_A_TYPE")
    with pytest.raises(RiskScoringError):
        store.list_risks(risk_category="UNKNOWN")


def test_audit_metadata_crud(store):
    audit_id = store.record_audit(
        "test_action", "event", "evt_0001", {"note": "manual entry"}
    )
    assert audit_id >= 1
    rows = store.list_audit(entity_type="event", entity_id="evt_0001")
    assert len(rows) == 1
    assert rows[0]["action"] == "test_action"
    assert rows[0]["details"]["note"] == "manual entry"
    assert rows[0]["details"]["status"] == "success"
    assert rows[0]["details"]["_hash"]
    assert len(store.list_audit(limit=1)) >= 1
    with pytest.raises(MetadataValidationError):
        store.record_audit("", "event", "evt_0001")
    with pytest.raises(MetadataValidationError):
        store.record_audit("action", "event", "evt_0001", {"raw_image": "x"})
    with pytest.raises(MetadataValidationError):
        store.list_audit(limit=-1)


# --------------------------------------------------------------------------- #
# System settings CRUD
# --------------------------------------------------------------------------- #
def test_settings_create_read_update_delete(store):
    assert store.get_setting("away_mode") is None
    created = store.set_setting("away_mode", "home")
    assert created["value"] == "home"
    assert store.get_setting("away_mode") == "home"
    updated = store.set_setting("away_mode", "away")
    assert updated["value"] == "away"
    assert store.get_setting("away_mode") == "away"
    assert [item["key"] for item in store.list_settings()] == ["away_mode"]
    assert store.delete_setting("away_mode") is True
    assert store.delete_setting("away_mode") is False
    assert store.get_setting("away_mode") is None


def test_settings_validation_and_injection_strings(store):
    with pytest.raises(MetadataValidationError):
        store.set_setting("", "value")
    with pytest.raises(MetadataValidationError):
        store.set_setting("key", 123)
    key = "mode'; DROP TABLE events; --"
    value = "value with 'quotes' --"
    store.set_setting(key, value)
    assert store.get_setting(key) == value
    assert "events" in store.database.table_names()


def test_audit_trail_for_settings(store):
    store.set_setting("key", "v1")
    store.set_setting("key", "v2")
    store.delete_setting("key")
    actions = [item["action"] for item in store.list_audit(entity_id="key")]
    assert actions == ["setting_updated", "setting_updated", "setting_deleted"]


# --------------------------------------------------------------------------- #
# Persistence after restart
# --------------------------------------------------------------------------- #
def test_persistence_across_store_restart(tmp_path):
    db_path = tmp_path / "persistent.db"
    first = DatabaseEventStore(db_path=db_path)
    event, assessment = first.add_event(make_event())
    first.set_setting("away_mode", "away")

    second = DatabaseEventStore(db_path=db_path)
    loaded_event = second.get_event(event.event_id)
    loaded_risk = second.get_risk(event.event_id)
    assert loaded_event is not None
    assert loaded_event.to_dict() == event.to_dict()
    assert loaded_risk is not None
    assert loaded_risk.to_dict() == assessment.to_dict()
    assert second.event_count == 1
    assert second.risk_count == 1
    assert second.get_setting("away_mode") == "away"
    assert any(item["action"] == "event_created" for item in second.list_audit())


def test_duplicate_protection_survives_restart(tmp_path):
    db_path = tmp_path / "persistent.db"
    first = DatabaseEventStore(db_path=db_path)
    first.add_event(make_event())
    second = DatabaseEventStore(db_path=db_path)
    with pytest.raises(DuplicateEventError):
        second.add_event(make_event())
    assert second.event_count == 1


# --------------------------------------------------------------------------- #
# SQL injection safety
# --------------------------------------------------------------------------- #
def test_sql_injection_strings_are_data_not_sql(store):
    injection = "evt_1' OR '1'='1"
    assert store.get_event(injection) is None
    assert store.get_risk(injection) is None
    with pytest.raises(EventValidationError):
        store.list_events(event_type="NIGHT' OR 1=1 --")
    assert store.event_count == 0


def test_event_id_with_quotes_round_trips(store):
    event_id = "evt'; DROP TABLE events; --"
    store.add_event(make_event(event_id=event_id))
    loaded = store.get_event(event_id)
    assert loaded is not None
    assert loaded.event_id == event_id
    assert "events" in store.database.table_names()


# --------------------------------------------------------------------------- #
# Database error handling
# --------------------------------------------------------------------------- #
def test_unusable_database_path_raises_database_error(tmp_path):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("file", encoding="utf-8")
    with pytest.raises(DatabaseError):
        Database(DatabaseConfig(database_path=blocker / "db.sqlite"))


def test_corrupt_stored_json_raises_corruption_error(store):
    store.add_event(make_event())
    connection = sqlite3.connect(store.db_path)
    try:
        connection.execute("UPDATE events SET metadata_json = ? WHERE event_id = ?", ("{bad", "evt_0001"))
        connection.commit()
    finally:
        connection.close()
    with pytest.raises(DatabaseCorruptionError):
        store.get_event("evt_0001")


def test_reset_clears_events_risks_audit_and_keeps_settings(store):
    store.add_event(make_event())
    store.set_setting("away_mode", "away")
    store.reset()
    assert store.event_count == 0
    assert store.risk_count == 0
    assert store.list_audit() == []
    assert store.get_setting("away_mode") == "away"


# --------------------------------------------------------------------------- #
# API integration
# --------------------------------------------------------------------------- #
def make_client(db_path):
    store = DatabaseEventStore(db_path=db_path)
    application = create_app(
        ApiConfig(host="127.0.0.1", port=5000), store=store
    )
    application.config.update(TESTING=True)
    return application.test_client(), store


def post_event(client, payload):
    return client.post(
        "/api/events", data=json.dumps(payload), content_type="application/json"
    )


def test_api_persists_events_and_risks_across_restart(tmp_path):
    db_path = tmp_path / "api_persistent.db"
    client, _ = make_client(db_path)
    response = post_event(client, make_event())
    assert response.status_code == 201
    created = response.get_json()
    event_id = created["event"]["event_id"]
    assessment_id = created["risk_assessment"]["assessment_id"]

    restarted_client, _ = make_client(db_path)
    event_response = restarted_client.get(f"/api/events/{event_id}")
    assert event_response.status_code == 200
    assert event_response.get_json() == created["event"]
    risk_response = restarted_client.get(f"/api/risks/{event_id}")
    assert risk_response.status_code == 200
    assert risk_response.get_json() == created["risk_assessment"]
    assert risk_response.get_json()["assessment_id"] == assessment_id

    events = restarted_client.get("/api/events").get_json()
    assert events["count"] == 1
    risks = restarted_client.get("/api/risks").get_json()
    assert risks["count"] == 1


def test_api_health_reports_sqlite_storage(tmp_path):
    client, _ = make_client(tmp_path / "api.db")
    data = client.get("/health").get_json()
    assert data["status"] == "ok"
    assert data["storage"] == "sqlite"
    assert data["event_count"] == 0
    assert data["risk_count"] == 0


def test_api_duplicate_event_returns_409_with_database(tmp_path):
    client, store = make_client(tmp_path / "api.db")
    assert post_event(client, make_event()).status_code == 201
    response = post_event(client, make_event())
    assert response.status_code == 409
    assert response.get_json()["error"]["code"] == "duplicate_event"
    assert store.event_count == 1


def test_api_filters_events_and_risks(tmp_path):
    client, _ = make_client(tmp_path / "api.db")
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
    events = client.get("/api/events?event_type=PACKAGE_REMOVED").get_json()
    assert events["count"] == 1
    assert events["events"][0]["event_id"] == "evt_0002"

    risks = client.get("/api/risks?event_type=PACKAGE_REMOVED").get_json()
    assert risks["count"] == 1
    assert risks["risks"][0]["event_id"] == "evt_0002"

    category = risks["risks"][0]["risk_category"]
    risks_by_category = client.get(f"/api/risks?risk_category={category}").get_json()
    assert risks_by_category["count"] >= 1
    assert all(item["risk_category"] == category for item in risks_by_category["risks"])


def test_api_invalid_risk_filters_return_400(tmp_path):
    client, _ = make_client(tmp_path / "api.db")
    response = client.get("/api/risks?event_type=NOPE")
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_query"
    response = client.get("/api/risks?risk_category=NOPE")
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_query"


def test_api_missing_records_return_404_with_database(tmp_path):
    client, _ = make_client(tmp_path / "api.db")
    assert client.get("/api/events/evt_missing").status_code == 404
    assert client.get("/api/risks/evt_missing").status_code == 404


def test_api_rejects_raw_frame_and_unmasked_reference(tmp_path):
    client, store = make_client(tmp_path / "api.db")
    assert post_event(client, make_event(metadata={"raw_frame": "x"})).status_code == 400
    assert (
        post_event(
            client,
            make_event(metadata={"masked_preview_path": "input/frame.jpg"}),
        ).status_code
        == 400
    )
    assert store.event_count == 0


def test_api_returns_json_503_on_database_error(tmp_path):
    client, store = make_client(tmp_path / "api.db")
    connection = sqlite3.connect(store.db_path)
    try:
        connection.execute("DROP TABLE events")
        connection.commit()
    finally:
        connection.close()
    response = client.get("/api/events")
    assert response.status_code == 503
    assert response.is_json
    assert response.get_json()["error"]["code"] == "database_error"


def test_api_post_returns_json_503_on_database_error(tmp_path):
    client, store = make_client(tmp_path / "api.db")
    connection = sqlite3.connect(store.db_path)
    try:
        connection.execute("DROP TABLE events")
        connection.commit()
    finally:
        connection.close()
    response = post_event(client, make_event())
    assert response.status_code == 503
    assert response.get_json()["error"]["code"] == "database_error"


def test_api_store_alias_is_database_backed(tmp_path):
    store = EventStore(RiskScoringConfig(), db_path=tmp_path / "alias.db")
    assert isinstance(store, DatabaseEventStore)
    assert store.db_path == tmp_path / "alias.db"
