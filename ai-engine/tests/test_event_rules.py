"""Unit tests for Module 5 configuration, predicates, confidence and evidence."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

AI_ENGINE_DIR = Path(__file__).resolve().parents[1]
if str(AI_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_ENGINE_DIR))

from config import EventClassificationConfig  # noqa: E402
from event_classification.event_models import (  # noqa: E402
    EventStatus,
    EventType,
    ObjectObservation,
    PrivacyContext,
    SensorContext,
    SupportingContext,
)
from event_classification.event_rules import (  # noqa: E402
    CONF_LOITER_BASE,
    CONF_NIGHT_BASE,
    CONF_PACKAGE_DELIVERED_BASE,
    CONF_PACKAGE_REMOVED_BASE,
    CONF_PRIVACY_BONUS,
    CONF_SENSOR_BONUS,
    CONF_TRACK_BONUS,
    CONF_UNKNOWN_BASE,
    CONF_VISITOR_BASE,
    DoorstepZone,
    EventRuleEngine,
)

T = datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)
NIGHT = datetime(2026, 12, 14, 23, 30, 0, tzinfo=timezone.utc)
IN_ZONE = (280.0, 200.0, 360.0, 300.0)
OUTSIDE = (10.0, 10.0, 60.0, 60.0)


def obs(
    object_class: str = "person",
    moment: datetime = T,
    box: tuple[float, float, float, float] = IN_ZONE,
    track_id: int | None = 1,
    confidence: float = 0.9,
    frame_size: tuple[int, int] | None = (640, 480),
) -> ObjectObservation:
    return ObjectObservation(
        object_class=object_class,
        timestamp=moment,
        bounding_box=box,
        confidence=confidence,
        track_id=track_id,
        frame_size=frame_size,
    )


def engine(**overrides: object) -> EventRuleEngine:
    return EventRuleEngine(EventClassificationConfig(**overrides))  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def test_config_defaults() -> None:
    config = EventClassificationConfig()
    assert config.night_start == "22:00"
    assert config.night_end == "06:00"
    assert config.timezone == "UTC"
    assert config.loitering_threshold_seconds == 30.0
    assert config.package_confirmation_seconds == 2.0
    assert config.package_disappearance_timeout_seconds == 5.0
    assert config.doorstep_zone == (0.25, 0.20, 0.75, 0.95)
    assert config.doorstep_zone_normalized is True
    assert config.event_dedup_window_seconds == 60.0
    assert config.package_class_names == ("package",)
    assert config.package_detection_enabled is True
    assert config.report_output_dir.name == "reports"


def test_config_rejects_invalid_night_times_and_timezone() -> None:
    with pytest.raises(ValueError, match="night_start"):
        EventClassificationConfig(night_start="25:00")
    with pytest.raises(ValueError, match="night_end"):
        EventClassificationConfig(night_end="noon")
    with pytest.raises(ValueError, match="must differ"):
        EventClassificationConfig(night_start="22:00", night_end="22:00")
    with pytest.raises(ValueError, match="timezone"):
        EventClassificationConfig(timezone="Mars/Olympus")


def test_config_rejects_invalid_thresholds_and_zone() -> None:
    with pytest.raises(ValueError, match="visitor_dwell_threshold_seconds"):
        EventClassificationConfig(
            visitor_dwell_threshold_seconds=40.0, loitering_threshold_seconds=30.0
        )
    with pytest.raises(ValueError, match="loitering_threshold_seconds"):
        EventClassificationConfig(loitering_threshold_seconds=0.0)
    with pytest.raises(ValueError, match="package_disappearance_timeout_seconds"):
        EventClassificationConfig(package_disappearance_timeout_seconds=0.0)
    with pytest.raises(ValueError, match="person_absence_timeout_seconds"):
        EventClassificationConfig(person_absence_timeout_seconds=0.0)
    with pytest.raises(ValueError, match="min_detection_confidence"):
        EventClassificationConfig(min_detection_confidence=0.0)
    with pytest.raises(ValueError, match="min_package_observations"):
        EventClassificationConfig(min_package_observations=0)
    with pytest.raises(ValueError, match="doorstep_zone"):
        EventClassificationConfig(doorstep_zone=(0.8, 0.2, 0.4, 0.9))
    with pytest.raises(ValueError, match="doorstep_zone"):
        EventClassificationConfig(doorstep_zone=(0.1, 0.2, 1.4, 0.9))
    with pytest.raises(ValueError, match="doorstep_zone_id"):
        EventClassificationConfig(doorstep_zone_id="  ")
    with pytest.raises(ValueError, match="person_class_names"):
        EventClassificationConfig(person_class_names=())


def test_config_allows_pixel_zone_and_disabled_package_classes() -> None:
    config = EventClassificationConfig(
        doorstep_zone=(100.0, 50.0, 400.0, 400.0),
        doorstep_zone_normalized=False,
        package_class_names=(),
    )
    assert config.package_detection_enabled is False
    assert config.doorstep_zone_normalized is False


def test_config_reads_environment_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EDGEVEIL_EVENT_NIGHT_START", "21:00")
    monkeypatch.setenv("EDGEVEIL_EVENT_NIGHT_END", "05:30")
    monkeypatch.setenv("EDGEVEIL_EVENT_TIMEZONE", "+02:00")
    monkeypatch.setenv("EDGEVEIL_EVENT_LOITER_SECONDS", "12.5")
    monkeypatch.setenv("EDGEVEIL_EVENT_PACKAGE_TIMEOUT", "9")
    monkeypatch.setenv("EDGEVEIL_EVENT_DOORSTEP_ZONE", "0.1,0.2,0.6,0.8")
    monkeypatch.setenv("EDGEVEIL_EVENT_ZONE_NORMALIZED", "0")
    monkeypatch.setenv("EDGEVEIL_EVENT_DEDUP_WINDOW", "15")
    monkeypatch.setenv("EDGEVEIL_EVENT_PACKAGE_CLASSES", "none")

    config = EventClassificationConfig.from_env()

    assert config.night_start == "21:00"
    assert config.night_end == "05:30"
    assert config.timezone == "+02:00"
    assert config.loitering_threshold_seconds == pytest.approx(12.5)
    assert config.package_disappearance_timeout_seconds == pytest.approx(9.0)
    assert config.doorstep_zone == (0.1, 0.2, 0.6, 0.8)
    assert config.doorstep_zone_normalized is False
    assert config.event_dedup_window_seconds == pytest.approx(15.0)
    assert config.package_class_names == ()


def test_config_environment_rejects_bad_zone_and_numbers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EDGEVEIL_EVENT_DOORSTEP_ZONE", "0.1,0.2,0.6")
    with pytest.raises(ValueError, match="EDGEVEIL_EVENT_DOORSTEP_ZONE"):
        EventClassificationConfig.from_env()
    monkeypatch.delenv("EDGEVEIL_EVENT_DOORSTEP_ZONE")
    monkeypatch.setenv("EDGEVEIL_EVENT_LOITER_SECONDS", "abc")
    with pytest.raises(ValueError, match="EDGEVEIL_EVENT_LOITER_SECONDS"):
        EventClassificationConfig.from_env()


# --------------------------------------------------------------------------- #
# Predicates
# --------------------------------------------------------------------------- #
def test_zone_contains_center_for_normalized_and_pixel_zones() -> None:
    zone = DoorstepZone("doorstep", 0.25, 0.20, 0.75, 0.95, normalized=True)
    assert zone.contains_box(IN_ZONE, frame_size=(640, 480)) is True
    assert zone.contains_box(OUTSIDE, frame_size=(640, 480)) is False
    assert zone.contains_box(IN_ZONE, frame_size=None) is False
    pixel_zone = DoorstepZone("porch", 100, 100, 400, 400, normalized=False)
    assert pixel_zone.contains_box(IN_ZONE) is True
    assert pixel_zone.contains_box(OUTSIDE) is False
    assert pixel_zone.to_dict()["zone_id"] == "porch"


def test_is_night_day_and_crossing_midnight() -> None:
    rules = engine()
    assert rules.is_night(NIGHT) is True
    assert rules.is_night(datetime(2026, 12, 15, 2, 0, tzinfo=timezone.utc)) is True
    assert rules.is_night(T) is False
    early = engine(night_start="21:00", night_end="05:00", timezone="+02:00")
    # 03:00 UTC is 05:00 at +02:00, the exclusive end of the night window.
    assert early.is_night(datetime(2026, 12, 15, 3, 0, tzinfo=timezone.utc)) is False
    # 23:30 UTC is 01:30 next day at +02:00, inside the reversed window.
    assert early.is_night(NIGHT) is True


def test_person_and_package_predicates_do_not_rename_coco_classes() -> None:
    rules = engine()
    assert rules.is_person_observation(obs("person")) is True
    assert rules.is_person_observation(obs("Person")) is True
    assert rules.is_person_observation(obs("person", confidence=0.1)) is False
    assert rules.is_person_observation(obs("person", track_id=None)) is True
    assert rules.is_package_observation(obs("package")) is True
    assert rules.is_package_observation(obs("parcel")) is False
    for coco in ("suitcase", "backpack", "handbag", "bottle", "bus"):
        assert rules.is_package_observation(obs(coco)) is False


def test_package_detection_status_values() -> None:
    rules = engine()
    assert rules.package_detection_status([obs("person")]) == "insufficient_evidence"
    assert rules.package_detection_status([obs("package")]) == "available"
    assert rules.package_detection_status([], has_known_packages=True) == "available"
    disabled = engine(package_class_names=())
    assert disabled.package_detection_status([obs("package")]) == "unsupported"


# --------------------------------------------------------------------------- #
# Supporting context
# --------------------------------------------------------------------------- #
def test_build_support_fresh_active_sensor_and_verified_privacy() -> None:
    rules = engine()
    sensor = SensorContext(
        timestamp=T,
        pir_state="active",
        mmwave_state="active",
        mode="strict",
        reason="strict_agreement",
    )
    privacy = PrivacyContext(
        privacy_status="verified",
        masked_preview_path="output/privacy/images/door_masked.jpg",
    )
    support, reasons, status = rules.build_support(sensor, privacy)
    assert status == "used"
    assert support.sensor_supporting is True
    assert "PIR active" in support.sensor_evidence
    assert support.privacy_verified is True
    assert support.masked_preview_path.endswith("door_masked.jpg")
    assert reasons == []


def test_build_support_ignores_stale_and_inactive_sensor() -> None:
    rules = engine()
    stale = SensorContext(timestamp=T, pir_state="active", fresh=False, stale_reason="old")
    support, reasons, status = rules.build_support(stale, None)
    assert status == "ignored_stale"
    assert support.sensor_supporting is False
    assert any("sensor_context_ignored:old" in item for item in reasons)

    inactive = SensorContext(timestamp=T, pir_state="inactive", mmwave_state="inactive")
    support, reasons, status = rules.build_support(inactive, None)
    assert status == "no_activity"
    assert support.sensor_supporting is False

    unknown = SensorContext(timestamp=T)
    _, reasons, status = rules.build_support(unknown, None)
    assert status == "no_usable_state"
    assert "sensor_context_no_usable_state" in reasons


def test_build_support_unverified_privacy_adds_reason() -> None:
    rules = engine()
    support, reasons, status = rules.build_support(
        None, PrivacyContext(privacy_status="failed")
    )
    assert status == "not_supplied"
    assert support.privacy_verified is False
    assert "privacy_not_verified:failed" in reasons


def test_build_support_rejects_wrong_types() -> None:
    rules = engine()
    with pytest.raises(Exception, match="sensor_context"):
        rules.build_support({"pir": True}, None)  # type: ignore[arg-type]
    with pytest.raises(Exception, match="privacy_context"):
        rules.build_support(None, {"privacy_status": "verified"})  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Confidence scores and evidence
# --------------------------------------------------------------------------- #
def test_night_presence_confidence_bonuses() -> None:
    rules = engine()
    person = obs("person", NIGHT, track_id=None)
    plain = rules.night_presence_candidate(NIGHT, [person], SupportingContext())
    assert plain.confidence == pytest.approx(CONF_NIGHT_BASE)
    assert plain.zone_id == "doorstep"
    assert "Person detected" in plain.evidence[0]
    assert "night hours" in plain.evidence[1]
    assert plain.track_ids == ()
    assert plain.source_modules == ("detection",)

    tracked = rules.night_presence_candidate(
        NIGHT,
        [obs("person", NIGHT, track_id=12)],
        SupportingContext(),
        track_id=12,
    )
    assert tracked.confidence == pytest.approx(CONF_NIGHT_BASE + CONF_TRACK_BONUS)
    assert "Track ID: 12." in tracked.evidence
    assert tracked.source_modules == ("detection", "tracking")

    support = SupportingContext(
        sensor_supporting=True,
        sensor_evidence="Supporting sensor context: PIR active, mmWave active.",
        privacy_verified=True,
        masked_preview_path="output/privacy/images/a_masked.jpg",
    )
    full = rules.night_presence_candidate(
        NIGHT, [obs("person", NIGHT, track_id=12)], support, track_id=12
    )
    assert full.confidence == pytest.approx(
        CONF_NIGHT_BASE + CONF_TRACK_BONUS + CONF_SENSOR_BONUS + CONF_PRIVACY_BONUS
    )
    assert "sensor_fusion" in full.source_modules
    assert "privacy" in full.source_modules
    assert any("Supporting sensor context" in line for line in full.evidence)
    assert any("Privacy status verified" in line for line in full.evidence)


def test_night_presence_outside_zone_uses_scene_zone() -> None:
    rules = engine()
    candidate = rules.night_presence_candidate(
        NIGHT, [obs("person", NIGHT, box=OUTSIDE, track_id=None)], SupportingContext()
    )
    assert candidate.zone_id == "scene"
    assert candidate.metadata["in_doorstep_zone"] is False


def test_loitering_candidate_confidence_and_evidence() -> None:
    rules = engine()
    entry = T
    now = T + timedelta(seconds=30)
    candidate = rules.loitering_candidate(8, entry, now, 30.0, 5, SupportingContext())
    assert candidate.event_type is EventType.DOORSTEP_LOITERING
    assert candidate.confidence == pytest.approx(CONF_LOITER_BASE + CONF_TRACK_BONUS)
    assert "Person entered configured doorstep zone." in candidate.evidence
    assert "Track ID: 8." in candidate.evidence
    assert any("Continuous observed dwell 30.0 s" in line for line in candidate.evidence)
    assert any("threshold 30.0 s" in line for line in candidate.evidence)
    assert candidate.start_timestamp == entry
    assert candidate.end_timestamp == now
    assert candidate.track_ids == (8,)
    assert candidate.metadata["dwell_seconds"] == 30.0
    assert candidate.metadata["threshold_seconds"] == 30.0


def test_visitor_candidate_respects_threshold_and_confidence() -> None:
    rules = engine()
    visitor = rules.normal_visitor_candidate(
        3, T, T + timedelta(seconds=10), 10.0, 2, 0.9, SupportingContext()
    )
    assert visitor is not None
    assert visitor.event_type is EventType.NORMAL_VISITOR
    assert visitor.confidence == pytest.approx(CONF_VISITOR_BASE + CONF_TRACK_BONUS)
    assert "Person entered and left configured doorstep zone." in visitor.evidence
    assert "Track ID: 3." in visitor.evidence
    assert visitor.metadata["dwell_seconds"] == 10.0

    below = rules.normal_visitor_candidate(
        3, T, T + timedelta(seconds=0.5), 0.5, 1, 0.9, SupportingContext()
    )
    assert below is None


def test_package_delivered_candidate_confidence_and_evidence() -> None:
    rules = engine()
    now = T + timedelta(seconds=3)
    untracked = rules.package_delivered_candidate(
        "untracked:1", "package", None, T, now, 2, 0.8, SupportingContext()
    )
    assert untracked.event_type is EventType.PACKAGE_DELIVERED
    assert untracked.confidence == pytest.approx(
        CONF_PACKAGE_DELIVERED_BASE + 0.15
    )
    assert any("Package-specific detection" in line for line in untracked.evidence)
    assert any("stayed in the zone for 3.0 s" in line for line in untracked.evidence)
    assert untracked.track_ids == ()

    tracked = rules.package_delivered_candidate(
        "track:7", "package", 7, T, now, 3, 0.9, SupportingContext()
    )
    assert tracked.confidence == pytest.approx(
        CONF_PACKAGE_DELIVERED_BASE + 0.15 + CONF_TRACK_BONUS
    )
    assert "Track ID: 7." in tracked.evidence
    assert tracked.track_ids == (7,)
    assert tracked.metadata["package_key"] == "track:7"
    assert tracked.metadata["confirmation_threshold_seconds"] == 2.0


def test_package_removed_candidate_confidence_and_evidence() -> None:
    rules = engine()
    now = T + timedelta(seconds=12)
    candidate = rules.package_removed_candidate(
        "track:7",
        "package",
        7,
        T + timedelta(seconds=5),
        now,
        7.0,
        T + timedelta(seconds=2),
        SupportingContext(),
    )
    assert candidate.event_type is EventType.PACKAGE_REMOVED
    assert candidate.confidence == pytest.approx(
        CONF_PACKAGE_REMOVED_BASE + 0.15 + CONF_TRACK_BONUS
    )
    assert "Previously confirmed package was detected in the configured doorstep zone." in candidate.evidence
    assert any("no longer present" in line for line in candidate.evidence)
    assert any("Disappearance timeout exceeded: 7.0 s >= 5.0 s" in line for line in candidate.evidence)
    assert "Track ID: 7." in candidate.evidence
    assert candidate.start_timestamp == T + timedelta(seconds=5)
    assert candidate.end_timestamp == now
    assert candidate.metadata["disappearance_timeout_seconds"] == 5.0


def test_confidence_is_capped_at_maximum() -> None:
    rules = engine()
    support = SupportingContext(
        sensor_supporting=True,
        sensor_evidence="Supporting sensor context.",
        privacy_verified=True,
    )
    candidate = rules.package_delivered_candidate(
        "track:7", "package", 7, T, T + timedelta(seconds=3), 3, 0.9, support
    )
    assert candidate.confidence == pytest.approx(0.95)


def test_unknown_activity_candidate_is_low_confidence_safe_fallback() -> None:
    rules = engine()
    candidate = rules.unknown_activity_candidate(
        T,
        "unclassified_object",
        ["Object could not be classified."],
        SupportingContext(sensor_supporting=True, sensor_evidence="sensor"),
        track_ids=(4,),
        metadata={"object_classes": ["suitcase"]},
    )
    assert candidate.event_type is EventType.UNKNOWN_ACTIVITY
    assert candidate.status is EventStatus.UNKNOWN
    assert candidate.confidence == pytest.approx(CONF_UNKNOWN_BASE)
    assert candidate.evidence == ("Object could not be classified.",)
    assert candidate.metadata["reason"] == "unclassified_object"
    assert candidate.metadata["object_classes"] == ["suitcase"]
    assert candidate.track_ids == (4,)
    assert candidate.source_modules == ("detection", "tracking")

    fallback = rules.unknown_activity_candidate(T, "no_reason", (), SupportingContext())
    assert fallback.evidence
    assert "no_reason" in fallback.evidence[0]
