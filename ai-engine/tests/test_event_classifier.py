"""Unit tests for Module 5 event classifier behaviour.

All inputs are synthetic metadata observations. Package tests use synthetic
package-class detections; the default COCO YOLO11n model has no package class.
Sensor tests use hand-built SensorContext records, never real sensors.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

AI_ENGINE_DIR = Path(__file__).resolve().parents[1]
if str(AI_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_ENGINE_DIR))

from config import EventClassificationConfig  # noqa: E402
from event_classification.event_classifier import EventClassifier  # noqa: E402
from event_classification.event_models import (  # noqa: E402
    EventStatus,
    EventType,
    ObjectObservation,
    PrivacyContext,
    SensorContext,
)
from event_classification.event_utils import EventValidationError  # noqa: E402

T = datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)
NIGHT = datetime(2026, 12, 14, 23, 30, 0, tzinfo=timezone.utc)
IN_ZONE = (280.0, 200.0, 360.0, 300.0)
IN_ZONE_2 = (300.0, 220.0, 380.0, 320.0)
OUTSIDE = (10.0, 10.0, 60.0, 60.0)
SUITCASE = (290.0, 230.0, 350.0, 300.0)


def obs(
    object_class: str = "person",
    seconds: float = 0.0,
    base: datetime = T,
    box: tuple[float, float, float, float] = IN_ZONE,
    track_id: int | None = 1,
    confidence: float = 0.9,
    status: str = "observed",
) -> ObjectObservation:
    return ObjectObservation(
        object_class=object_class,
        timestamp=base + timedelta(seconds=seconds),
        bounding_box=box,
        confidence=confidence,
        track_id=track_id,
        frame_size=(640, 480),
        status=status,
    )


def classifier(**overrides: object) -> EventClassifier:
    return EventClassifier(EventClassificationConfig(**overrides))  # type: ignore[arg-type]


def types(result) -> list[str]:
    return [event.event_type.value for event in result.events]


# --------------------------------------------------------------------------- #
# Package events
# --------------------------------------------------------------------------- #
def test_package_delivered_with_valid_package_evidence() -> None:
    engine = classifier()
    first = engine.classify_frame([obs("package", 0, track_id=7)], T)
    assert first.events == ()
    assert first.package_detection_status == "available"

    result = engine.classify_frame(
        [obs("package", 2, track_id=7)], T + timedelta(seconds=2)
    )
    assert result.status == "classified"
    assert types(result) == ["PACKAGE_DELIVERED"]
    event = result.events[0]
    assert event.track_ids == (7,)
    assert event.zone_id == "doorstep"
    assert event.confidence == pytest.approx(0.90)
    assert "detection" in event.source_modules
    assert "tracking" in event.source_modules
    assert any("Package-specific detection" in line for line in event.evidence)
    assert event.metadata["package_key"] == "track:7"
    assert event.metadata["package_class"] == "package"
    assert result.sensor_context == "not_supplied"


def test_package_delivery_without_package_evidence_creates_no_package_event() -> None:
    engine = classifier()
    result = engine.classify_frame(
        [
            obs("person", 0, track_id=1),
            obs("suitcase", 0, track_id=3, box=SUITCASE),
        ],
        T,
    )
    assert "PACKAGE_DELIVERED" not in types(result)
    assert result.package_detection_status == "insufficient_evidence"
    assert "no_package_specific_evidence" in result.reasons
    assert any("not treated as packages" in line for line in result.evidence)
    # The suitcase is a safe fallback, never a package.
    assert types(result) == ["UNKNOWN_ACTIVITY"]
    assert result.events[0].metadata["object_classes"] == ["suitcase"]
    assert result.events[0].status is EventStatus.UNKNOWN


def test_package_delivery_unsupported_when_no_package_classes_configured() -> None:
    engine = classifier(package_class_names=())
    first = engine.classify_frame([obs("package", 0, track_id=7)], T)
    assert "PACKAGE_DELIVERED" not in types(first)
    assert first.package_detection_status == "unsupported"
    assert "package_detection_unsupported" in first.reasons
    assert types(first) == ["UNKNOWN_ACTIVITY"]
    result = engine.classify_frame(
        [obs("package", 2, track_id=7)], T + timedelta(seconds=2)
    )
    assert "PACKAGE_DELIVERED" not in types(result)
    assert result.package_detection_status == "unsupported"


def test_package_removed_after_confirmed_disappearance() -> None:
    engine = classifier()
    engine.classify_frame([obs("package", 0, track_id=7)], T)
    delivered = engine.classify_frame(
        [obs("package", 2, track_id=7)], T + timedelta(seconds=2)
    )
    assert types(delivered) == ["PACKAGE_DELIVERED"]

    result = engine.classify_frame([], T + timedelta(seconds=7))
    assert types(result) == ["PACKAGE_REMOVED"]
    removal = result.events[0]
    assert removal.track_ids == (7,)
    assert removal.start_timestamp == "2026-12-14T12:00:02.000+00:00"
    assert removal.end_timestamp == "2026-12-14T12:00:07.000+00:00"
    assert any("Previously confirmed package" in line for line in removal.evidence)
    assert any("no longer present" in line for line in removal.evidence)
    assert any("Disappearance timeout exceeded" in line for line in removal.evidence)
    assert result.package_detection_status == "available"
    # Later empty frames do not repeat removal.
    assert engine.classify_frame([], T + timedelta(seconds=20)).events == ()


def test_package_temporary_detection_failure_is_not_removal() -> None:
    engine = classifier()
    engine.classify_frame([obs("package", 0, track_id=7)], T)
    engine.classify_frame([obs("package", 2, track_id=7)], T + timedelta(seconds=2))
    # Missing for 3 s, then visible again.
    assert engine.classify_frame([], T + timedelta(seconds=3)).events == ()
    assert engine.classify_frame([], T + timedelta(seconds=4)).events == ()
    recovered = engine.classify_frame(
        [obs("package", 5, track_id=7)], T + timedelta(seconds=5)
    )
    assert "PACKAGE_REMOVED" not in types(recovered)
    # The absence timeout is measured from the new last-seen time t=5.
    assert engine.classify_frame([], T + timedelta(seconds=8)).events == ()
    removal = engine.classify_frame([], T + timedelta(seconds=10))
    assert types(removal) == ["PACKAGE_REMOVED"]
    assert removal.events[0].start_timestamp == "2026-12-14T12:00:05.000+00:00"


def test_duplicate_package_events_are_not_generated() -> None:
    engine = classifier()
    delivered = []
    for second in range(0, 7):
        delivered.extend(
            engine.classify_frame(
                [obs("package", second, track_id=3)], T + timedelta(seconds=second)
            ).events
        )
    assert [event.event_type for event in delivered].count(EventType.PACKAGE_DELIVERED) == 1
    removed = []
    for second in range(8, 21):
        removed.extend(
            engine.classify_frame([], T + timedelta(seconds=second)).events
        )
    assert [event.event_type for event in removed].count(EventType.PACKAGE_REMOVED) == 1


def test_package_outside_zone_creates_no_delivery_and_available_status() -> None:
    engine = classifier()
    first = engine.classify_frame([obs("package", 0, track_id=7, box=OUTSIDE)], T)
    second = engine.classify_frame(
        [obs("package", 2, track_id=7, box=OUTSIDE)], T + timedelta(seconds=2)
    )
    assert first.events == ()
    assert second.events == ()
    assert second.package_detection_status == "available"
    assert second.status == "no_events"


# --------------------------------------------------------------------------- #
# Night presence and daytime presence
# --------------------------------------------------------------------------- #
def test_night_time_presence() -> None:
    engine = classifier()
    result = engine.classify_frame([obs("person", 0, base=NIGHT, track_id=12)], NIGHT)
    assert types(result) == ["NIGHT_TIME_PRESENCE"]
    event = result.events[0]
    assert event.track_ids == (12,)
    assert event.confidence == pytest.approx(0.70)
    assert "detection" in event.source_modules and "tracking" in event.source_modules
    assert "Track ID: 12." in event.evidence
    assert any("falls within configured night hours" in line for line in event.evidence)
    assert event.metadata["local_time"] == "23:30:00"
    assert event.metadata["night_start"] == "22:00"
    assert event.metadata["night_end"] == "06:00"
    # Repeated detections of the same continuous track do not repeat the event.
    again = engine.classify_frame(
        [obs("person", 1, base=NIGHT, track_id=12)], NIGHT + timedelta(seconds=1)
    )
    assert again.events == ()


def test_daytime_presence_is_visitor_and_not_night_event() -> None:
    engine = classifier()
    entry = engine.classify_frame([obs("person", 0, track_id=5)], T)
    assert entry.events == ()
    exit_result = engine.classify_frame(
        [obs("person", 5, track_id=5, box=OUTSIDE)], T + timedelta(seconds=5)
    )
    assert types(exit_result) == ["NORMAL_VISITOR"]
    event = exit_result.events[0]
    assert event.track_ids == (5,)
    assert event.confidence == pytest.approx(0.65)
    assert "falls within configured night hours" not in " ".join(event.evidence)
    assert event.metadata["dwell_seconds"] == 5.0


def test_daytime_person_outside_zone_creates_no_event() -> None:
    engine = classifier()
    result = engine.classify_frame([obs("person", 0, track_id=5, box=OUTSIDE)], T)
    assert result.events == ()
    assert result.status == "no_events"


def test_night_window_crossing_midnight() -> None:
    engine = classifier(night_start="22:00", night_end="06:00", timezone="UTC")
    after_midnight = datetime(2026, 12, 15, 2, 0, 0, tzinfo=timezone.utc)
    result = engine.classify_frame(
        [obs("person", 0, base=after_midnight, track_id=1)], after_midnight
    )
    assert types(result) == ["NIGHT_TIME_PRESENCE"]

    day = classifier(night_start="22:00", night_end="06:00", timezone="UTC")
    daytime = day.classify_frame([obs("person", 0, base=T, track_id=2)], T)
    assert "NIGHT_TIME_PRESENCE" not in types(daytime)


def test_configured_timezone_shifts_night_window() -> None:
    engine = classifier(night_start="22:00", night_end="06:00", timezone="+02:00")
    # 23:30 UTC is 01:30 next day at +02:00: inside the night window.
    result = engine.classify_frame([obs("person", 0, base=NIGHT, track_id=3)], NIGHT)
    assert types(result) == ["NIGHT_TIME_PRESENCE"]
    assert result.events[0].metadata["timezone"] == "+02:00"
    assert result.events[0].metadata["local_time"] == "01:30:00"

    # 04:00 UTC is 06:00 at +02:00: exclusive end of the night window.
    morning_utc = datetime(2026, 12, 15, 4, 0, 0, tzinfo=timezone.utc)
    other = classifier(night_start="22:00", night_end="06:00", timezone="+02:00")
    day = other.classify_frame(
        [obs("person", 0, base=morning_utc, track_id=4)], morning_utc
    )
    assert "NIGHT_TIME_PRESENCE" not in types(day)


# --------------------------------------------------------------------------- #
# Loitering and normal visitor
# --------------------------------------------------------------------------- #
def test_loitering_threshold_reached() -> None:
    engine = classifier(person_absence_timeout_seconds=60.0)
    assert engine.classify_frame([obs("person", 0, track_id=8)], T).events == ()
    assert (
        engine.classify_frame(
            [obs("person", 15, track_id=8)], T + timedelta(seconds=15)
        ).events
        == ()
    )
    result = engine.classify_frame(
        [obs("person", 30, track_id=8)], T + timedelta(seconds=30)
    )
    assert types(result) == ["DOORSTEP_LOITERING"]
    event = result.events[0]
    assert event.track_ids == (8,)
    assert event.start_timestamp == "2026-12-14T12:00:00.000+00:00"
    assert event.end_timestamp == "2026-12-14T12:00:30.000+00:00"
    assert event.confidence == pytest.approx(0.80)
    assert "Person entered configured doorstep zone." in event.evidence
    assert "Track ID: 8." in event.evidence
    assert any("Continuous observed dwell 30.0 s" in line for line in event.evidence)
    assert event.metadata["dwell_seconds"] == 30.0
    assert event.metadata["threshold_seconds"] == 30.0
    # No repeated alert for the same continuous presence.
    assert (
        engine.classify_frame(
            [obs("person", 31, track_id=8)], T + timedelta(seconds=31)
        ).events
        == ()
    )


def test_person_leaving_before_loitering_threshold_is_normal_visitor() -> None:
    engine = classifier()
    engine.classify_frame([obs("person", 0, track_id=2)], T)
    result = engine.classify_frame(
        [obs("person", 10, track_id=2, box=OUTSIDE)], T + timedelta(seconds=10)
    )
    assert types(result) == ["NORMAL_VISITOR"]
    assert "DOORSTEP_LOITERING" not in types(result)
    event = result.events[0]
    assert event.track_ids == (2,)
    assert event.start_timestamp == "2026-12-14T12:00:00.000+00:00"
    assert event.end_timestamp == "2026-12-14T12:00:10.000+00:00"


def test_repeated_detections_with_same_track_id_create_one_event() -> None:
    engine = classifier()
    events = []
    for second in range(0, 8):
        events.extend(
            engine.classify_frame(
                [obs("person", second, track_id=6)], T + timedelta(seconds=second)
            ).events
        )
    events.extend(
        engine.classify_frame(
            [obs("person", 8, track_id=6, box=OUTSIDE)], T + timedelta(seconds=8)
        ).events
    )
    assert len(events) == 1
    assert events[0].event_type is EventType.NORMAL_VISITOR
    assert events[0].metadata["observations_in_zone"] == 8
    assert events[0].metadata["dwell_seconds"] == 8.0


def test_track_expiration_closes_presence_and_emits_visitor() -> None:
    engine = classifier(person_absence_timeout_seconds=10.0)
    engine.classify_frame([obs("person", 0, track_id=9)], T)
    engine.classify_frame([obs("person", 5, track_id=9)], T + timedelta(seconds=5))
    result = engine.classify_frame(
        [obs("person", 20, track_id=9, status="expired")], T + timedelta(seconds=20)
    )
    assert types(result) == ["NORMAL_VISITOR"]
    event = result.events[0]
    assert event.track_ids == (9,)
    assert event.start_timestamp == "2026-12-14T12:00:00.000+00:00"
    assert event.end_timestamp == "2026-12-14T12:00:05.000+00:00"
    assert engine.people.active_presences == []


def test_lost_track_row_is_not_a_fresh_detection() -> None:
    engine = classifier()
    engine.classify_frame([obs("person", 0, track_id=9)], T)
    engine.classify_frame([obs("person", 1, track_id=9)], T + timedelta(seconds=1))
    result = engine.classify_frame(
        [obs("person", 5, track_id=9, status="lost")], T + timedelta(seconds=5)
    )
    assert types(result) == ["NORMAL_VISITOR"]
    assert result.events[0].end_timestamp == "2026-12-14T12:00:01.000+00:00"


def test_night_presence_and_loitering_coexist_and_block_visitor() -> None:
    engine = classifier(person_absence_timeout_seconds=60.0)
    night = engine.classify_frame([obs("person", 0, base=NIGHT, track_id=11)], NIGHT)
    assert types(night) == ["NIGHT_TIME_PRESENCE"]
    loiter = engine.classify_frame(
        [obs("person", 30, base=NIGHT, track_id=11)], NIGHT + timedelta(seconds=30)
    )
    assert types(loiter) == ["DOORSTEP_LOITERING"]
    exit_result = engine.classify_frame(
        [obs("person", 35, base=NIGHT, track_id=11, box=OUTSIDE)],
        NIGHT + timedelta(seconds=35),
    )
    assert exit_result.events == ()


# --------------------------------------------------------------------------- #
# Missing tracking information and unknown activity
# --------------------------------------------------------------------------- #
def test_missing_tracking_information_daytime_is_unknown_activity() -> None:
    engine = classifier()
    result = engine.classify_frame([obs("person", 0, track_id=None)], T)
    assert types(result) == ["UNKNOWN_ACTIVITY"]
    event = result.events[0]
    assert event.status is EventStatus.UNKNOWN
    assert event.track_ids == ()
    assert event.confidence == pytest.approx(0.20)
    assert event.metadata["reason"] == "person_without_tracking_id"
    assert event.source_modules == ("detection",)
    assert any("without a track ID" in line for line in event.evidence)
    # A repeated untracked detection inside the dedup window is suppressed.
    second = engine.classify_frame([obs("person", 1, track_id=None)], T + timedelta(seconds=1))
    assert second.events == ()
    assert "duplicate_suppressed:UNKNOWN_ACTIVITY" in second.reasons


def test_missing_tracking_information_at_night_is_night_presence() -> None:
    engine = classifier()
    result = engine.classify_frame([obs("person", 0, base=NIGHT, track_id=None)], NIGHT)
    assert types(result) == ["NIGHT_TIME_PRESENCE"]
    event = result.events[0]
    assert event.track_ids == ()
    assert event.source_modules == ("detection",)
    assert event.confidence == pytest.approx(0.60)
    assert any("Person detected" in line for line in event.evidence)


def test_unknown_activity_for_unclassified_object_in_zone() -> None:
    engine = classifier()
    result = engine.classify_frame(
        [obs("bus", 0, track_id=None, box=(300.0, 220.0, 380.0, 320.0))], T
    )
    assert types(result) == ["UNKNOWN_ACTIVITY"]
    event = result.events[0]
    assert event.status is EventStatus.UNKNOWN
    assert event.metadata["reason"] == "unclassified_object"
    assert event.metadata["object_classes"] == ["bus"]
    assert event.confidence == pytest.approx(0.20)
    assert any("could not be classified: bus" in line for line in event.evidence)


def test_object_outside_zone_is_not_unknown_event() -> None:
    engine = classifier()
    result = engine.classify_frame([obs("bus", 0, track_id=None, box=OUTSIDE)], T)
    assert result.events == ()
    assert result.status == "insufficient_evidence"
    assert "no_qualifying_object_evidence" in result.reasons


# --------------------------------------------------------------------------- #
# Sensor context rules
# --------------------------------------------------------------------------- #
def test_sensor_alone_never_creates_event() -> None:
    engine = classifier()
    sensor = SensorContext(
        timestamp=T,
        pir_state="active",
        mmwave_state="active",
        wake_camera=True,
        mode="strict",
        reason="strict_agreement",
        agreement=True,
        confidence=1.0,
    )
    result = engine.classify_frame([], T, sensor_context=sensor)
    assert result.events == ()
    assert result.status == "insufficient_evidence"
    assert result.sensor_context == "used"
    assert "sensor_data_alone_cannot_create_event" in result.reasons
    assert any("Sensor fusion alone cannot prove" in line for line in result.evidence)


def test_fresh_supporting_sensor_adds_bonus_and_evidence() -> None:
    engine = classifier()
    sensor = SensorContext(
        timestamp=NIGHT,
        pir_state="active",
        mmwave_state="active",
        wake_camera=True,
        mode="strict",
        reason="strict_agreement",
        agreement=True,
        confidence=1.0,
    )
    result = engine.classify_frame(
        [obs("person", 0, base=NIGHT, track_id=12)], NIGHT, sensor_context=sensor
    )
    assert types(result) == ["NIGHT_TIME_PRESENCE"]
    event = result.events[0]
    # 0.60 base + 0.10 track + 0.10 sensor
    assert event.confidence == pytest.approx(0.80)
    assert "sensor_fusion" in event.source_modules
    assert any("Supporting sensor context" in line for line in event.evidence)
    assert event.metadata["sensor_context_used"] is True
    assert result.sensor_context == "used"


def test_sensor_disconnection_is_ignored_and_never_creates_event() -> None:
    engine = classifier()
    disconnected = SensorContext(
        timestamp=NIGHT,
        pir_state="unknown",
        mmwave_state="unknown",
        wake_camera=False,
        fresh=False,
        stale_reason="sensor_pir_disconnected",
    )
    alone = engine.classify_frame([], NIGHT, sensor_context=disconnected)
    assert alone.events == ()
    assert alone.status == "insufficient_evidence"
    assert "sensor_context_ignored:sensor_pir_disconnected" in alone.reasons
    assert alone.sensor_context == "ignored_stale"

    with_person = engine.classify_frame(
        [obs("person", 0, base=NIGHT, track_id=5)], NIGHT, sensor_context=disconnected
    )
    assert types(with_person) == ["NIGHT_TIME_PRESENCE"]
    event = with_person.events[0]
    # 0.60 base + 0.10 track, no sensor bonus from a disconnected sensor.
    assert event.confidence == pytest.approx(0.70)
    assert "sensor_fusion" not in event.source_modules
    assert "sensor_context_used" not in event.metadata


def test_stale_sensor_reading_is_ignored_relative_to_frame_time() -> None:
    engine = classifier()
    stale = SensorContext(
        timestamp=NIGHT - timedelta(seconds=60),
        pir_state="active",
        mmwave_state="active",
        mode="standard",
        reason="both_sensors_agree",
        fresh=True,
    )
    alone = engine.classify_frame([], NIGHT, sensor_context=stale)
    assert alone.events == ()
    assert alone.status == "insufficient_evidence"
    assert any("sensor_decision_outside_max_age" in reason for reason in alone.reasons)
    assert alone.sensor_context == "ignored_stale"

    with_person = engine.classify_frame(
        [obs("person", 0, base=NIGHT, track_id=5)], NIGHT, sensor_context=stale
    )
    assert types(with_person) == ["NIGHT_TIME_PRESENCE"]
    event = with_person.events[0]
    assert event.confidence == pytest.approx(0.70)
    assert "sensor_fusion" not in event.source_modules
    assert "sensor_context_used" not in event.metadata


def test_stale_sensor_max_age_is_configurable() -> None:
    engine = classifier(sensor_max_age_seconds=30.0)
    sensor = SensorContext(
        timestamp=NIGHT - timedelta(seconds=20),
        pir_state="active",
        mmwave_state="inactive",
        fresh=True,
    )
    result = engine.classify_frame(
        [obs("person", 0, base=NIGHT, track_id=5)], NIGHT, sensor_context=sensor
    )
    assert result.events[0].confidence == pytest.approx(0.80)
    assert result.sensor_context == "used"


def test_inactive_sensor_does_not_add_bonus_but_person_event_still_forms() -> None:
    engine = classifier()
    sensor = SensorContext(timestamp=NIGHT, pir_state="inactive", mmwave_state="inactive")
    result = engine.classify_frame(
        [obs("person", 0, base=NIGHT, track_id=5)], NIGHT, sensor_context=sensor
    )
    assert types(result) == ["NIGHT_TIME_PRESENCE"]
    assert result.events[0].confidence == pytest.approx(0.70)
    assert result.sensor_context == "no_activity"
    assert "sensor_fusion" not in result.events[0].source_modules


def test_sensor_active_with_only_unclassified_object_does_not_create_person_event() -> None:
    engine = classifier()
    sensor = SensorContext(timestamp=T, pir_state="active", mmwave_state="active")
    result = engine.classify_frame(
        [obs("suitcase", 0, track_id=3, box=SUITCASE)], T, sensor_context=sensor
    )
    assert "PERSON" not in "_".join(types(result))
    assert "NIGHT_TIME_PRESENCE" not in types(result)
    assert types(result) == ["UNKNOWN_ACTIVITY"]
    assert "PACKAGE_DELIVERED" not in types(result)


def test_low_confidence_person_is_insufficient_evidence() -> None:
    engine = classifier(min_detection_confidence=0.35)
    result = engine.classify_frame(
        [obs("person", 0, track_id=1, confidence=0.1)], T
    )
    assert result.events == ()
    assert result.status == "insufficient_evidence"
    assert "below_min_detection_confidence" in result.reasons


# --------------------------------------------------------------------------- #
# Privacy context
# --------------------------------------------------------------------------- #
def test_verified_privacy_context_adds_masked_preview_and_bonus() -> None:
    engine = classifier()
    privacy = PrivacyContext(
        privacy_status="verified",
        masked_preview_path="output/privacy/images/door_masked.jpg",
        faces_detected=1,
    )
    result = engine.classify_frame(
        [obs("person", 0, base=NIGHT, track_id=12)], NIGHT, privacy_context=privacy
    )
    assert types(result) == ["NIGHT_TIME_PRESENCE"]
    event = result.events[0]
    # 0.60 base + 0.10 track + 0.05 privacy
    assert event.confidence == pytest.approx(0.75)
    assert "privacy" in event.source_modules
    assert event.metadata["masked_preview_path"].endswith("door_masked.jpg")
    assert event.metadata["privacy_status"] == "verified"
    assert result.privacy_status == "verified"
    assert any("Privacy status verified" in line for line in event.evidence)
    assert "image_path" not in event.metadata
    assert "video_path" not in event.metadata


def test_unverified_privacy_context_does_not_add_preview_or_bonus() -> None:
    engine = classifier()
    privacy = PrivacyContext(privacy_status="failed", masked_preview_path=None)
    result = engine.classify_frame(
        [obs("person", 0, base=NIGHT, track_id=12)], NIGHT, privacy_context=privacy
    )
    event = result.events[0]
    assert event.confidence == pytest.approx(0.70)
    assert "privacy" not in event.source_modules
    assert "masked_preview_path" not in event.metadata
    assert "privacy_not_verified:failed" in result.reasons


# --------------------------------------------------------------------------- #
# Deduplication
# --------------------------------------------------------------------------- #
def test_event_deduplication_window_suppresses_repeat_visitor() -> None:
    engine = classifier(event_dedup_window_seconds=60.0)

    def visit(start: float, end: float) -> list:
        engine.classify_frame([obs("person", start, track_id=5)], T + timedelta(seconds=start))
        return engine.classify_frame(
            [obs("person", end, track_id=5, box=OUTSIDE)], T + timedelta(seconds=end)
        ).events

    assert len(visit(0, 1)) == 1
    second = visit(5, 6)
    assert second == ()
    assert engine.duplicates_suppressed == 1

    no_window = classifier(event_dedup_window_seconds=0.0)
    no_window.classify_frame([obs("person", 0, track_id=5)], T)
    first = no_window.classify_frame(
        [obs("person", 1, track_id=5, box=OUTSIDE)], T + timedelta(seconds=1)
    )
    no_window.classify_frame([obs("person", 5, track_id=5)], T + timedelta(seconds=5))
    second = no_window.classify_frame(
        [obs("person", 6, track_id=5, box=OUTSIDE)], T + timedelta(seconds=6)
    )
    assert len(first.events) == 1
    assert len(second.events) == 1
    assert no_window.duplicates_suppressed == 0


def test_deduplication_does_not_suppress_different_event_types() -> None:
    engine = classifier(
        event_dedup_window_seconds=60.0, person_absence_timeout_seconds=60.0
    )
    night = engine.classify_frame([obs("person", 0, base=NIGHT, track_id=5)], NIGHT)
    assert types(night) == ["NIGHT_TIME_PRESENCE"]
    loiter = engine.classify_frame(
        [obs("person", 30, base=NIGHT, track_id=5)], NIGHT + timedelta(seconds=30)
    )
    assert types(loiter) == ["DOORSTEP_LOITERING"]
    assert engine.duplicates_suppressed == 0


def test_deduplication_reason_records_suppressed_type() -> None:
    engine = classifier(event_dedup_window_seconds=60.0)
    engine.classify_frame([obs("person", 0, track_id=5)], T)
    engine.classify_frame([obs("person", 1, track_id=5, box=OUTSIDE)], T + timedelta(seconds=1))
    engine.classify_frame([obs("person", 5, track_id=5)], T + timedelta(seconds=5))
    suppressed = engine.classify_frame(
        [obs("person", 6, track_id=5, box=OUTSIDE)], T + timedelta(seconds=6)
    )
    assert suppressed.events == ()
    assert "duplicate_suppressed:NORMAL_VISITOR" in suppressed.reasons


# --------------------------------------------------------------------------- #
# Invalid input handling
# --------------------------------------------------------------------------- #
def test_invalid_timestamp_is_rejected_without_event() -> None:
    engine = classifier()
    with pytest.raises(EventValidationError):
        ObjectObservation.from_dict(
            {
                "object_class": "person",
                "timestamp": "not-a-timestamp",
                "bounding_box": (1, 1, 5, 5),
            }
        )
    with pytest.raises(EventValidationError, match="Invalid ISO 8601"):
        engine.classify_frame([obs("person", 0, track_id=1)], timestamp="13-40-99")
    assert engine.events_emitted == 0
    assert engine.processed_frames == 0


def test_future_observation_timestamp_is_ignored() -> None:
    engine = classifier()
    future = obs("person", 10, track_id=1)
    result = engine.classify_frame([future], T)
    assert result.events == ()
    assert "future_observation_ignored" in result.reasons


def test_invalid_observation_types_are_rejected() -> None:
    engine = classifier()
    with pytest.raises(EventValidationError, match="sequence"):
        engine.classify_frame(None)  # type: ignore[arg-type]
    with pytest.raises(EventValidationError, match="ObjectObservation"):
        engine.classify_frame([{"object_class": "person"}])  # type: ignore[list-item]
    with pytest.raises(EventValidationError, match="sensor_context"):
        engine.classify_frame([], T, sensor_context={"pir_state": "active"})  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Multiple people and packages
# --------------------------------------------------------------------------- #
def test_multiple_people_and_packages() -> None:
    engine = classifier(person_absence_timeout_seconds=60.0)
    frame0 = engine.classify_frame(
        [
            obs("person", 0, track_id=1),
            obs("package", 0, track_id=7),
            obs("package", 0, track_id=9, box=IN_ZONE_2),
        ],
        T,
    )
    assert frame0.events == ()

    frame2 = engine.classify_frame(
        [
            obs("person", 2, track_id=1),
            obs("package", 2, track_id=7),
            obs("package", 2, track_id=9, box=IN_ZONE_2),
        ],
        T + timedelta(seconds=2),
    )
    assert types(frame2).count("PACKAGE_DELIVERED") == 2
    assert sorted(event.track_ids[0] for event in frame2.events) == [7, 9]

    frame5 = engine.classify_frame(
        [
            obs("person", 5, track_id=1),
            obs("person", 5, track_id=2),
            obs("package", 5, track_id=7),
        ],
        T + timedelta(seconds=5),
    )
    assert frame5.events == ()

    # Person 1 is observed outside the zone at t=10; package 9 was last seen
    # at t=2 and its 5 s timeout is reached at t=7.
    frame10 = engine.classify_frame(
        [
            obs("person", 10, track_id=1, box=OUTSIDE),
            obs("person", 10, track_id=2),
            obs("package", 10, track_id=7),
        ],
        T + timedelta(seconds=10),
    )
    event_list = list(frame10.events)
    assert sorted(event.event_type.value for event in event_list) == [
        "NORMAL_VISITOR",
        "PACKAGE_REMOVED",
    ]
    visitor = next(e for e in event_list if e.event_type is EventType.NORMAL_VISITOR)
    removal = next(e for e in event_list if e.event_type is EventType.PACKAGE_REMOVED)
    assert visitor.track_ids == (1,)
    assert visitor.end_timestamp == "2026-12-14T12:00:10.000+00:00"
    assert removal.track_ids == (9,)
    assert removal.end_timestamp == "2026-12-14T12:00:10.000+00:00"

    # Person 2 entered at t=5 and loiters at t=35.
    frame35 = engine.classify_frame(
        [
            obs("person", 35, track_id=2),
            obs("package", 35, track_id=7),
        ],
        T + timedelta(seconds=35),
    )
    assert types(frame35) == ["DOORSTEP_LOITERING"]
    assert frame35.events[0].track_ids == (2,)
    assert frame35.events[0].start_timestamp == "2026-12-14T12:00:05.000+00:00"

    # Package 7 is last seen in zone at t=35 and its timeout is reached at t=40.
    frame40 = engine.classify_frame(
        [obs("person", 40, track_id=2)], T + timedelta(seconds=40)
    )
    assert types(frame40) == ["PACKAGE_REMOVED"]
    assert frame40.events[0].track_ids == (7,)


# --------------------------------------------------------------------------- #
# Batch processing, reset and statistics
# --------------------------------------------------------------------------- #
def test_batch_classify_groups_by_timestamp_and_returns_events() -> None:
    engine = classifier()
    observations = [
        obs("person", 0, track_id=3),
        obs("person", 1, track_id=3),
        obs("person", 5, track_id=3, box=OUTSIDE),
    ]
    result = engine.classify(observations, now=T + timedelta(seconds=5))
    assert types(result) == ["NORMAL_VISITOR"]
    assert result.timestamp == "2026-12-14T12:00:05.000+00:00"
    assert engine.processed_frames == 3
    assert result.events[0].metadata["dwell_seconds"] == 5.0


def test_batch_flush_at_now_closes_presence_after_absence() -> None:
    engine = classifier()
    observations = [obs("person", 0, track_id=3), obs("person", 1, track_id=3)]
    result = engine.classify(observations, now=T + timedelta(seconds=10))
    assert types(result) == ["NORMAL_VISITOR"]
    # Closed at last seen time t=1 because the empty frame at t=10 is past the gap.
    assert result.events[0].end_timestamp == "2026-12-14T12:00:01.000+00:00"
    assert engine.processed_frames == 3


def test_reset_clears_state_dedup_and_counters() -> None:
    engine = classifier()
    engine.classify_frame([obs("person", 0, track_id=5)], T)
    engine.classify_frame([obs("person", 1, track_id=5, box=OUTSIDE)], T + timedelta(seconds=1))
    assert engine.events_emitted == 1
    engine.reset()
    assert engine.events_emitted == 0
    assert engine.processed_frames == 0
    assert engine.duplicates_suppressed == 0
    assert engine.people.active_presences == []
    assert engine.packages.states == []
    engine.classify_frame([obs("person", 0, track_id=5)], T)
    second = engine.classify_frame(
        [obs("person", 1, track_id=5, box=OUTSIDE)], T + timedelta(seconds=1)
    )
    assert types(second) == ["NORMAL_VISITOR"]


def test_custom_loitering_threshold_from_config() -> None:
    engine = classifier(
        loitering_threshold_seconds=5.0,
        visitor_dwell_threshold_seconds=0.5,
        person_absence_timeout_seconds=10.0,
    )
    engine.classify_frame([obs("person", 0, track_id=2)], T)
    result = engine.classify_frame([obs("person", 5, track_id=2)], T + timedelta(seconds=5))
    assert types(result) == ["DOORSTEP_LOITERING"]
    assert result.events[0].metadata["threshold_seconds"] == 5.0
