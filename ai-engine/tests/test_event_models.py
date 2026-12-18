"""Unit tests for Module 5 event models, metadata safety and time helpers."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

AI_ENGINE_DIR = Path(__file__).resolve().parents[1]
if str(AI_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_ENGINE_DIR))

from event_classification.event_models import (  # noqa: E402
    ClassificationResult,
    EventCandidate,
    EventRecord,
    EventStatus,
    EventType,
    ObjectObservation,
    PrivacyContext,
    SensorContext,
)
from event_classification.event_utils import (  # noqa: E402
    EventValidationError,
    box_center,
    box_iou,
    format_event_timestamp,
    make_event_id,
    night_window_contains,
    parse_event_timestamp,
    parse_hhmm,
    resolve_timezone,
    write_event_json,
)

T = datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)
NIGHT = datetime(2026, 12, 14, 23, 30, 0, tzinfo=timezone.utc)


def obs(
    object_class: str = "person",
    seconds: float = 0.0,
    box: tuple[float, float, float, float] = (280.0, 200.0, 360.0, 300.0),
    track_id: int | None = 1,
    confidence: float = 0.9,
    status: str = "observed",
) -> ObjectObservation:
    return ObjectObservation(
        object_class=object_class,
        timestamp=T + timedelta(seconds=seconds),
        bounding_box=box,
        confidence=confidence,
        track_id=track_id,
        frame_size=(640, 480),
        status=status,
    )


def candidate(
    event_type: EventType = EventType.NIGHT_TIME_PRESENCE,
    **overrides: object,
) -> EventCandidate:
    values: dict[str, object] = {
        "event_type": event_type,
        "start_timestamp": NIGHT,
        "end_timestamp": NIGHT + timedelta(seconds=1),
        "confidence": 0.7,
        "evidence": ("Person detected.",),
        "track_ids": (12,),
        "source_modules": ("detection", "tracking"),
        "zone_id": "doorstep",
        "identity": "night:12",
        "status": EventStatus.CONFIRMED,
        "metadata": {"event_rule": "night_time_presence"},
    }
    values.update(overrides)
    return EventCandidate(**values)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Enumerations
# --------------------------------------------------------------------------- #
def test_event_type_accepts_value_names_and_rejects_unknown() -> None:
    assert EventType.from_value("package_delivered") is EventType.PACKAGE_DELIVERED
    assert EventType.from_value(EventType.NORMAL_VISITOR) is EventType.NORMAL_VISITOR
    with pytest.raises(EventValidationError, match="Unknown event type"):
        EventType.from_value("LOITERING")


def test_event_status_accepts_values_and_rejects_unknown() -> None:
    assert EventStatus.from_value("Confirmed") is EventStatus.CONFIRMED
    assert EventStatus.from_value("insufficient_evidence") is EventStatus.INSUFFICIENT_EVIDENCE
    with pytest.raises(EventValidationError, match="Unknown event status"):
        EventStatus.from_value("done")


# --------------------------------------------------------------------------- #
# ObjectObservation
# --------------------------------------------------------------------------- #
def test_observation_normalizes_class_and_keeps_aware_timestamp() -> None:
    item = obs("Person")
    assert item.object_class == "person"
    assert item.timestamp.tzinfo is not None
    assert item.is_fresh is True
    assert item.to_dict()["bounding_box"]["x1"] == 280.0


def test_naive_observation_timestamp_is_taken_as_utc() -> None:
    item = ObjectObservation(
        object_class="person",
        timestamp=datetime(2026, 12, 14, 12, 0, 0),
        bounding_box=(1, 1, 10, 10),
    )
    assert item.timestamp.tzinfo is timezone.utc


@pytest.mark.parametrize("status", ["lost", "expired"])
def test_lost_and_expired_observations_are_not_fresh(status: str) -> None:
    item = obs(status=status)
    assert item.is_fresh is False


def test_expired_status_flag() -> None:
    assert obs(status="expired").is_expired is True
    assert obs(status="lost").is_expired is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"object_class": ""},
        {"bounding_box": (10, 10, 10, 20)},
        {"bounding_box": (10, 10, 20, 5)},
        {"bounding_box": (1, 1, 2)},
        {"confidence": 1.2},
        {"confidence": -0.1},
        {"track_id": 0},
        {"track_id": -3},
        {"track_id": True},
        {"frame_number": -1},
        {"frame_size": (0, 480)},
        {"status": ""},
    ],
)
def test_observation_rejects_invalid_fields(kwargs: dict[str, object]) -> None:
    base: dict[str, object] = {
        "object_class": "person",
        "timestamp": T,
        "bounding_box": (1, 1, 10, 10),
    }
    base.update(kwargs)
    with pytest.raises(EventValidationError):
        ObjectObservation(**base)  # type: ignore[arg-type]


def test_observation_from_module1_detection_dict() -> None:
    item = ObjectObservation.from_dict(
        {
            "object_class": "person",
            "confidence": 0.87,
            "bounding_box": {"x1": 48, "y1": 396, "x2": 245, "y2": 905},
            "frame_number": 3,
            "timestamp": "2026-12-14T09:15:00.123+00:00",
        },
        frame_size=(810, 1080),
    )
    assert item.object_class == "person"
    assert item.track_id is None
    assert item.frame_size == (810, 1080)
    assert item.frame_number == 3


def test_observation_from_module3_row_keeps_track_id_and_status() -> None:
    item = ObjectObservation.from_dict(
        {
            "frame_number": 4,
            "timestamp": "2026-12-14T18:10:21.786+00:00",
            "track_id": 8,
            "object_class": "person",
            "bounding_box": {"x1": 178, "y1": 179, "x2": 271, "y2": 382},
            "confidence": 0.9011,
            "track_status": "confirmed",
        },
        frame_size=(640, 480),
    )
    assert item.track_id == 8
    assert item.status == "confirmed"
    assert item.is_fresh is True


def test_observation_from_dict_rejects_missing_and_bad_values() -> None:
    with pytest.raises(EventValidationError, match="missing 'object_class'"):
        ObjectObservation.from_dict({"timestamp": T, "bounding_box": (1, 1, 2, 2)})
    with pytest.raises(EventValidationError, match="missing 'timestamp'"):
        ObjectObservation.from_dict({"object_class": "person", "bounding_box": (1, 1, 2, 2)})
    with pytest.raises(EventValidationError, match="bounding_box"):
        ObjectObservation.from_dict(
            {"object_class": "person", "timestamp": T, "bounding_box": {"x1": 1}}
        )
    with pytest.raises(EventValidationError, match="Invalid ISO 8601"):
        ObjectObservation.from_dict(
            {
                "object_class": "person",
                "timestamp": "not-a-time",
                "bounding_box": (1, 1, 2, 2),
            }
        )


# --------------------------------------------------------------------------- #
# Sensor and privacy context
# --------------------------------------------------------------------------- #
def test_sensor_context_supporting_requires_fresh_active_state() -> None:
    active = SensorContext(
        timestamp=T,
        pir_state="active",
        mmwave_state="inactive",
        mode="standard",
        reason="standard_single_sensor_fallback",
    )
    assert active.supporting is True
    assert active.usable is True
    assert active.any_active is True

    stale = SensorContext(timestamp=T, pir_state="active", fresh=False, stale_reason="old")
    assert stale.supporting is False
    assert stale.usable is False

    unknown = SensorContext(timestamp=T)
    assert unknown.usable is False
    assert unknown.supporting is False

    inactive = SensorContext(timestamp=T, pir_state="inactive", mmwave_state="inactive")
    assert inactive.usable is True
    assert inactive.supporting is False


def test_sensor_context_rejects_bad_state_and_confidence() -> None:
    with pytest.raises(EventValidationError, match="pir_state"):
        SensorContext(timestamp=T, pir_state="maybe")
    with pytest.raises(EventValidationError, match="confidence"):
        SensorContext(timestamp=T, confidence=2.0)


def test_privacy_context_verified_and_validation() -> None:
    context = PrivacyContext(
        privacy_status="Verified",
        masked_preview_path="output/privacy/images/door_masked.jpg",
        faces_detected=1,
    )
    assert context.verified is True
    assert context.privacy_status == "verified"
    payload = context.to_dict()
    assert payload["masked_preview_path"].endswith("door_masked.jpg")
    with pytest.raises(EventValidationError, match="privacy_status"):
        PrivacyContext(privacy_status="")
    with pytest.raises(EventValidationError, match="faces_detected"):
        PrivacyContext(faces_detected=-1)
    with pytest.raises(EventValidationError, match="masked_preview_path"):
        PrivacyContext(masked_preview_path="  ")


# --------------------------------------------------------------------------- #
# EventCandidate and EventRecord
# --------------------------------------------------------------------------- #
def test_candidate_validates_time_order_confidence_and_evidence() -> None:
    with pytest.raises(EventValidationError, match="before"):
        candidate(start_timestamp=NIGHT + timedelta(seconds=5))
    with pytest.raises(EventValidationError, match="confidence"):
        candidate(confidence=1.5)
    with pytest.raises(EventValidationError, match="evidence"):
        candidate(evidence=())
    with pytest.raises(EventValidationError, match="track_ids"):
        candidate(track_ids=(0,))


def test_event_record_from_candidate_builds_fields_and_deterministic_id() -> None:
    first = EventRecord.from_candidate(
        candidate(), zone_id="doorstep", masked_preview_path="output/privacy/images/a_masked.jpg"
    )
    second = EventRecord.from_candidate(
        candidate(), zone_id="doorstep", masked_preview_path="output/privacy/images/a_masked.jpg"
    )
    assert first.event_id == second.event_id
    assert first.event_id.startswith("evt_")
    assert first.event_type is EventType.NIGHT_TIME_PRESENCE
    assert first.status is EventStatus.CONFIRMED
    assert first.track_ids == (12,)
    assert first.zone_id == "doorstep"
    assert first.evidence == ("Person detected.",)
    assert first.source_modules == ("detection", "tracking")
    assert first.metadata["masked_preview_path"].endswith("a_masked.jpg")
    payload = first.to_dict()
    assert payload["confidence_kind"] == "rule_based_score_not_calibrated_probability"
    assert payload["event_type"] == "NIGHT_TIME_PRESENCE"


def test_event_record_roundtrip_from_dict() -> None:
    record = EventRecord.from_candidate(candidate(), zone_id="doorstep")
    restored = EventRecord.from_dict(record.to_dict())
    assert restored == record


def test_event_record_rejects_bad_timestamps_and_order() -> None:
    record = EventRecord.from_candidate(candidate(), zone_id="doorstep")
    payload = record.to_dict()
    with pytest.raises(EventValidationError):
        EventRecord.from_dict({**payload, "start_timestamp": "yesterday"})
    with pytest.raises(EventValidationError, match="before"):
        EventRecord.from_dict(
            {
                **payload,
                "start_timestamp": "2026-12-15T00:00:00+00:00",
                "end_timestamp": "2026-12-14T00:00:00+00:00",
            }
        )
    with pytest.raises(EventValidationError, match="missing field"):
        EventRecord.from_dict({"event_id": "evt_1"})


def test_event_record_converts_naive_timestamps_to_utc() -> None:
    record = EventRecord(
        event_id="evt_1",
        event_type="NORMAL_VISITOR",
        start_timestamp="2026-12-14T12:00:00",
        end_timestamp="2026-12-14T12:00:05",
        track_ids=(1,),
        confidence=0.65,
        evidence=("Person entered and left.",),
        source_modules=("detection", "tracking"),
        zone_id="doorstep",
        status="confirmed",
    )
    assert record.start_timestamp.endswith("+00:00")


@pytest.mark.parametrize(
    "metadata",
    [
        {"raw_frame": object()},
        {"frame": [1, 2, 3]},
        {"pixels": b"\x00\x01"},
        {"image_path": "input/raw.jpg"},
        {"raw_image_path": "input/raw.jpg"},
        {"image_data": "abcdef"},
        {"nested": {"raw_video": "x"}},
        {"blob": b"bytes"},
        {"value": float("nan")},
        {"obj": object()},
    ],
)
def test_event_metadata_rejects_raw_frames_pixels_and_binary(
    metadata: dict[str, object],
) -> None:
    record = EventRecord.from_candidate(candidate(), zone_id="doorstep")
    payload = record.to_dict()
    with pytest.raises(EventValidationError):
        EventRecord.from_dict({**payload, "metadata": metadata})


def test_event_record_requires_non_empty_fields() -> None:
    record = EventRecord.from_candidate(candidate(), zone_id="doorstep")
    payload = record.to_dict()
    with pytest.raises(EventValidationError, match="event_id"):
        EventRecord.from_dict({**payload, "event_id": ""})
    with pytest.raises(EventValidationError, match="zone_id"):
        EventRecord.from_dict({**payload, "zone_id": " "})
    with pytest.raises(EventValidationError, match="evidence"):
        EventRecord.from_dict({**payload, "evidence": []})
    with pytest.raises(EventValidationError, match="source_modules"):
        EventRecord.from_dict({**payload, "source_modules": []})
    with pytest.raises(EventValidationError, match="track_ids"):
        EventRecord.from_dict({**payload, "track_ids": [-1]})


# --------------------------------------------------------------------------- #
# ClassificationResult
# --------------------------------------------------------------------------- #
def test_classification_result_to_dict_counts_events() -> None:
    record = EventRecord.from_candidate(candidate(), zone_id="doorstep")
    result = ClassificationResult(
        timestamp=format_event_timestamp(NIGHT),
        events=(record,),
        status="classified",
        reasons=("ok",),
        package_detection_status="insufficient_evidence",
        sensor_context="not_supplied",
    )
    assert result.has_events is True
    assert result.event_types() == ["NIGHT_TIME_PRESENCE"]
    payload = result.to_dict()
    assert payload["event_count"] == 1
    assert payload["event_counts"] == {"NIGHT_TIME_PRESENCE": 1}
    assert payload["status"] == "classified"


def test_classification_result_rejects_bad_status_and_timestamp() -> None:
    with pytest.raises(EventValidationError, match="package_detection_status"):
        ClassificationResult(
            timestamp=format_event_timestamp(T),
            events=(),
            status="no_events",
            package_detection_status="maybe",
        )
    with pytest.raises(EventValidationError):
        ClassificationResult(
            timestamp="bad-time",
            events=(),
            status="no_events",
            package_detection_status="insufficient_evidence",
        )


# --------------------------------------------------------------------------- #
# Time, geometry and output helpers
# --------------------------------------------------------------------------- #
def test_parse_event_timestamp_accepts_z_naive_and_datetime() -> None:
    assert parse_event_timestamp("2026-12-14T18:30:00Z") == datetime(
        2026, 12, 14, 18, 30, 0, tzinfo=timezone.utc
    )
    assert parse_event_timestamp("2026-12-14T18:30:00").tzinfo is timezone.utc
    assert parse_event_timestamp(T) == T
    with pytest.raises(EventValidationError):
        parse_event_timestamp("")
    with pytest.raises(EventValidationError):
        parse_event_timestamp(12345)
    with pytest.raises(EventValidationError):
        parse_event_timestamp("2026-13-40T99:00:00Z")


def test_parse_hhmm_accepts_valid_and_rejects_invalid() -> None:
    assert parse_hhmm("22:00").hour == 22
    assert parse_hhmm("06:30:15").second == 15
    for bad in ("25:00", "22", "ten", "", "22:70"):
        with pytest.raises(EventValidationError):
            parse_hhmm(bad)


def test_resolve_timezone_supports_utc_offsets_and_names() -> None:
    assert resolve_timezone("UTC").utcoffset(None) == timedelta(0)
    offset = resolve_timezone("+02:30").utcoffset(None)
    assert offset == timedelta(hours=2, minutes=30)
    assert resolve_timezone("Europe/London") is not None
    with pytest.raises(EventValidationError, match="Unknown timezone"):
        resolve_timezone("Mars/Olympus")
    with pytest.raises(EventValidationError):
        resolve_timezone("+25:00")


def test_night_window_handles_normal_and_crossing_midnight() -> None:
    assert night_window_contains(NIGHT, "22:00", "06:00", "UTC") is True
    assert night_window_contains(
        datetime(2026, 12, 15, 2, 0, tzinfo=timezone.utc), "22:00", "06:00", "UTC"
    ) is True
    assert night_window_contains(T, "22:00", "06:00", "UTC") is False
    # End is exclusive, start is inclusive.
    assert night_window_contains(
        datetime(2026, 12, 15, 6, 0, tzinfo=timezone.utc), "22:00", "06:00", "UTC"
    ) is False
    assert night_window_contains(
        datetime(2026, 12, 14, 22, 0, tzinfo=timezone.utc), "22:00", "06:00", "UTC"
    ) is True
    # Daytime window 09:00-17:00 does not cross midnight.
    assert night_window_contains(T, "09:00", "17:00", "UTC") is True
    # Fixed timezone offset: 04:00 UTC is 06:00 at +02:00, outside the window.
    assert night_window_contains(
        datetime(2026, 12, 15, 4, 0, tzinfo=timezone.utc), "22:00", "06:00", "+02:00"
    ) is False
    with pytest.raises(EventValidationError, match="must differ"):
        night_window_contains(T, "22:00", "22:00", "UTC")


def test_box_geometry_helpers() -> None:
    assert box_center((0, 0, 10, 20)) == (5.0, 10.0)
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert box_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_make_event_id_is_stable_and_sensitive_to_inputs() -> None:
    first = make_event_id("NORMAL_VISITOR", T, T + timedelta(seconds=5), "visitor:1", (1,))
    same = make_event_id("NORMAL_VISITOR", T, T + timedelta(seconds=5), "visitor:1", [1])
    other = make_event_id("NORMAL_VISITOR", T, T + timedelta(seconds=5), "visitor:2", (2,))
    assert first == same
    assert first != other
    assert first.startswith("evt_")


def test_write_event_json_creates_parent_folder(tmp_path: Path) -> None:
    target = tmp_path / "reports" / "events.json"
    written = write_event_json(target, {"events": ["a"]})
    assert written.exists()
    assert '"events"' in written.read_text(encoding="utf-8")


def test_sensor_context_to_dict_roundtrip_fields() -> None:
    context = SensorContext(
        timestamp=T,
        pir_state="active",
        mmwave_state="active",
        wake_camera=True,
        action="wake",
        mode="strict",
        reason="strict_agreement",
        agreement=True,
        confidence=1.0,
    )
    payload = context.to_dict()
    assert payload["pir_state"] == "active"
    assert payload["timestamp"].endswith("+00:00")
    assert payload["fresh"] is True
