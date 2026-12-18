"""Unit tests for Module 5 person presence, loitering and visitor state."""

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
    EventType,
    ObjectObservation,
    SupportingContext,
)
from event_classification.event_rules import EventRuleEngine  # noqa: E402
from event_classification.person_activity_manager import (  # noqa: E402
    PersonActivityManager,
)

T = datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)
NIGHT = datetime(2026, 12, 14, 23, 30, 0, tzinfo=timezone.utc)
IN_ZONE = (280.0, 200.0, 360.0, 300.0)
OUTSIDE = (10.0, 10.0, 60.0, 60.0)
SUPPORT = SupportingContext()


def person_obs(
    seconds: float,
    base: datetime = T,
    track_id: int | None = 1,
    box: tuple[float, float, float, float] = IN_ZONE,
    confidence: float = 0.9,
    status: str = "observed",
    object_class: str = "person",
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


def make_manager(**overrides: object) -> PersonActivityManager:
    values: dict[str, object] = {
        "loitering_threshold_seconds": 30.0,
        "visitor_dwell_threshold_seconds": 1.0,
        "person_absence_timeout_seconds": 30.0,
    }
    values.update(overrides)
    config = EventClassificationConfig(**values)  # type: ignore[arg-type]
    return PersonActivityManager(config, EventRuleEngine(config))


# --------------------------------------------------------------------------- #
# Normal visitor
# --------------------------------------------------------------------------- #
def test_person_enters_and_leaves_before_threshold_is_normal_visitor() -> None:
    manager = make_manager()
    assert manager.update([person_obs(0)], T, SUPPORT) == []
    events = manager.update([person_obs(10, box=OUTSIDE)], T + timedelta(seconds=10), SUPPORT)
    assert len(events) == 1
    visitor = events[0]
    assert visitor.event_type is EventType.NORMAL_VISITOR
    assert visitor.track_ids == (1,)
    assert visitor.start_timestamp == T
    assert visitor.end_timestamp == T + timedelta(seconds=10)
    assert visitor.metadata["dwell_seconds"] == 10.0
    assert visitor.metadata["observations_in_zone"] == 1
    assert manager.active_presences == []


def test_repeated_detections_same_track_give_one_visitor_event() -> None:
    manager = make_manager()
    events = []
    for second in range(0, 6):
        events.extend(manager.update([person_obs(second)], T + timedelta(seconds=second), SUPPORT))
    events.extend(
        manager.update([person_obs(6, box=OUTSIDE)], T + timedelta(seconds=6), SUPPORT)
    )
    assert len(events) == 1
    assert events[0].event_type is EventType.NORMAL_VISITOR
    assert events[0].metadata["observations_in_zone"] == 6
    assert events[0].metadata["dwell_seconds"] == 6.0
    assert manager.active_presences == []


def test_presence_below_visitor_threshold_becomes_unknown_activity() -> None:
    manager = make_manager()
    manager.update([person_obs(0)], T, SUPPORT)
    events = manager.update([person_obs(0.5, box=OUTSIDE)], T + timedelta(seconds=0.5), SUPPORT)
    assert len(events) == 1
    assert events[0].event_type is EventType.UNKNOWN_ACTIVITY
    assert events[0].status.value == "unknown"
    assert events[0].metadata["reason"] == "dwell_below_visitor_threshold"
    assert events[0].metadata["dwell_seconds"] == 0.5
    assert any("below the visitor dwell threshold" in line for line in events[0].evidence)


# --------------------------------------------------------------------------- #
# Loitering
# --------------------------------------------------------------------------- #
def test_loitering_threshold_reached_emits_once_per_presence() -> None:
    manager = make_manager()
    assert manager.update([person_obs(0)], T, SUPPORT) == []
    assert manager.update([person_obs(15)], T + timedelta(seconds=15), SUPPORT) == []
    events = manager.update([person_obs(30)], T + timedelta(seconds=30), SUPPORT)
    assert len(events) == 1
    loiter = events[0]
    assert loiter.event_type is EventType.DOORSTEP_LOITERING
    assert loiter.track_ids == (1,)
    assert loiter.start_timestamp == T
    assert loiter.end_timestamp == T + timedelta(seconds=30)
    assert loiter.metadata["dwell_seconds"] == 30.0
    assert loiter.metadata["observations_in_zone"] == 3

    # Further detections of the same presence do not repeat the alert.
    assert manager.update([person_obs(31)], T + timedelta(seconds=31), SUPPORT) == []
    assert manager.update([person_obs(45)], T + timedelta(seconds=45), SUPPORT) == []


def test_loitering_suppresses_normal_visitor_for_same_presence() -> None:
    manager = make_manager()
    manager.update([person_obs(0)], T, SUPPORT)
    loiter = manager.update([person_obs(30)], T + timedelta(seconds=30), SUPPORT)
    assert len(loiter) == 1
    assert loiter[0].event_type is EventType.DOORSTEP_LOITERING
    # Leaving after loitering does not add a weaker NORMAL_VISITOR event.
    assert manager.update([person_obs(35, box=OUTSIDE)], T + timedelta(seconds=35), SUPPORT) == []
    assert manager.active_presences == []


def test_loitering_requires_minimum_person_observations() -> None:
    manager = make_manager(
        loitering_threshold_seconds=2.0, min_person_observations=3
    )
    assert manager.update([person_obs(0)], T, SUPPORT) == []
    events = manager.update([person_obs(2)], T + timedelta(seconds=2), SUPPORT)
    # Dwell is 2 s, but only two observations in the zone (minimum is 3).
    assert events == []
    events = manager.update([person_obs(3)], T + timedelta(seconds=3), SUPPORT)
    assert len(events) == 1
    assert events[0].event_type is EventType.DOORSTEP_LOITERING
    assert events[0].metadata["observations_in_zone"] == 3


# --------------------------------------------------------------------------- #
# Missing frames, gaps and expiration
# --------------------------------------------------------------------------- #
def test_missing_frame_inside_tolerance_keeps_presence() -> None:
    manager = make_manager(
        person_absence_timeout_seconds=3.0, loitering_threshold_seconds=4.0
    )
    manager.update([person_obs(0)], T, SUPPORT)
    # No observation at t=1 or t=3. Presence survives because each gap is below 3 s.
    assert manager.update([person_obs(2)], T + timedelta(seconds=2), SUPPORT) == []
    events = manager.update([person_obs(4)], T + timedelta(seconds=4), SUPPORT)
    assert len(events) == 1
    assert events[0].event_type is EventType.DOORSTEP_LOITERING
    # Dwell is measured from the original entry time t=0.
    assert events[0].metadata["dwell_seconds"] == 4.0
    assert events[0].start_timestamp == T


def test_gap_longer_than_absence_timeout_closes_and_new_presence_starts() -> None:
    manager = make_manager(
        person_absence_timeout_seconds=3.0, loitering_threshold_seconds=5.0
    )
    manager.update([person_obs(0)], T, SUPPORT)
    manager.update([person_obs(1)], T + timedelta(seconds=1), SUPPORT)
    # Track returns at t=5 after a 4 s gap: old presence closes at t=1 (1 s dwell).
    events = manager.update([person_obs(5)], T + timedelta(seconds=5), SUPPORT)
    assert len(events) == 1
    assert events[0].event_type is EventType.NORMAL_VISITOR
    assert events[0].start_timestamp == T
    assert events[0].end_timestamp == T + timedelta(seconds=1)
    assert events[0].metadata["dwell_seconds"] == 1.0
    # New presence started at t=5, so at t=7 the dwell is only 2 s.
    assert manager.update([person_obs(7)], T + timedelta(seconds=7), SUPPORT) == []
    # Dwell reaches 5 s at t=10, measured from the new entry time t=5.
    loiter = manager.update([person_obs(10)], T + timedelta(seconds=10), SUPPORT)
    assert len(loiter) == 1
    assert loiter[0].event_type is EventType.DOORSTEP_LOITERING
    assert loiter[0].start_timestamp == T + timedelta(seconds=5)
    assert loiter[0].metadata["dwell_seconds"] == 5.0


def test_absent_track_closes_presence_after_timeout_frame() -> None:
    manager = make_manager(person_absence_timeout_seconds=3.0)
    manager.update([person_obs(0)], T, SUPPORT)
    manager.update([person_obs(1)], T + timedelta(seconds=1), SUPPORT)
    # No person observations at t=5: gap from last seen (t=1) is 4 s > 3 s.
    events = manager.update([], T + timedelta(seconds=5), SUPPORT)
    assert len(events) == 1
    assert events[0].event_type is EventType.NORMAL_VISITOR
    assert events[0].end_timestamp == T + timedelta(seconds=1)
    assert manager.active_presences == []
    # Later empty frames do not repeat the event.
    assert manager.update([], T + timedelta(seconds=6), SUPPORT) == []


def test_lost_rows_are_not_fresh_and_do_not_refresh_last_seen() -> None:
    manager = make_manager(person_absence_timeout_seconds=3.0)
    manager.update([person_obs(0)], T, SUPPORT)
    manager.update([person_obs(1)], T + timedelta(seconds=1), SUPPORT)
    # A lost row at t=5 does not refresh the presence (last seen stays t=1).
    events = manager.update(
        [person_obs(5, status="lost")], T + timedelta(seconds=5), SUPPORT
    )
    assert len(events) == 1
    assert events[0].event_type is EventType.NORMAL_VISITOR
    assert events[0].end_timestamp == T + timedelta(seconds=1)
    assert manager.active_presences == []


def test_expired_track_closes_presence_at_last_seen_time() -> None:
    manager = make_manager()
    manager.update([person_obs(0)], T, SUPPORT)
    manager.update([person_obs(5)], T + timedelta(seconds=5), SUPPORT)
    events = manager.update(
        [person_obs(20, status="expired")], T + timedelta(seconds=20), SUPPORT
    )
    assert len(events) == 1
    assert events[0].event_type is EventType.NORMAL_VISITOR
    assert events[0].start_timestamp == T
    assert events[0].end_timestamp == T + timedelta(seconds=5)
    assert events[0].metadata["dwell_seconds"] == 5.0
    assert manager.active_presences == []


def test_expired_track_after_loitering_does_not_add_visitor_event() -> None:
    manager = make_manager()
    manager.update([person_obs(0)], T, SUPPORT)
    loiter = manager.update([person_obs(30)], T + timedelta(seconds=30), SUPPORT)
    assert len(loiter) == 1
    events = manager.update(
        [person_obs(40, status="expired")], T + timedelta(seconds=40), SUPPORT
    )
    assert events == []
    assert manager.active_presences == []


# --------------------------------------------------------------------------- #
# Night presence
# --------------------------------------------------------------------------- #
def test_night_presence_emits_once_per_continuous_track_streak() -> None:
    manager = make_manager()
    events = manager.update([person_obs(0, base=NIGHT, track_id=12)], NIGHT, SUPPORT)
    assert len(events) == 1
    event = events[0]
    assert event.event_type is EventType.NIGHT_TIME_PRESENCE
    assert event.track_ids == (12,)
    assert event.metadata["event_rule"] == "night_time_presence"
    assert event.metadata["timezone"] == "UTC"
    assert event.zone_id == "doorstep"
    assert "Track ID: 12." in event.evidence
    assert any("night hours" in line for line in event.evidence)

    assert manager.update(
        [person_obs(1, base=NIGHT, track_id=12)], NIGHT + timedelta(seconds=1), SUPPORT
    ) == []
    assert manager.update(
        [person_obs(2, base=NIGHT, track_id=12)], NIGHT + timedelta(seconds=2), SUPPORT
    ) == []


def test_night_presence_suppresses_normal_visitor_on_exit() -> None:
    manager = make_manager()
    night_event = manager.update([person_obs(0, base=NIGHT, track_id=4)], NIGHT, SUPPORT)
    assert len(night_event) == 1
    events = manager.update(
        [person_obs(5, base=NIGHT, track_id=4, box=OUTSIDE)],
        NIGHT + timedelta(seconds=5),
        SUPPORT,
    )
    assert events == []
    assert manager.active_presences == []


def test_night_presence_outside_zone_uses_scene_zone_and_no_visitor() -> None:
    manager = make_manager()
    events = manager.update(
        [person_obs(0, base=NIGHT, track_id=2, box=OUTSIDE)], NIGHT, SUPPORT
    )
    assert len(events) == 1
    assert events[0].event_type is EventType.NIGHT_TIME_PRESENCE
    assert events[0].zone_id == "scene"
    assert events[0].metadata["in_doorstep_zone"] is False
    assert manager.active_presences == []
    # Same track in the daytime outside the zone creates no event.
    assert manager.update(
        [person_obs(0, base=T, track_id=2, box=OUTSIDE)], T, SUPPORT
    ) == []


def test_daytime_after_night_starts_new_presence_and_allows_visitor() -> None:
    manager = make_manager()
    night_events = manager.update([person_obs(0, base=NIGHT, track_id=6)], NIGHT, SUPPORT)
    assert len(night_events) == 1
    # Next day at noon: first frame closes the stale night presence without a
    # visitor event, then starts a new daytime presence.
    day = T + timedelta(days=1)
    events = manager.update([person_obs(0, base=day, track_id=6)], day, SUPPORT)
    assert events == []
    events = manager.update(
        [person_obs(5, base=day, track_id=6, box=OUTSIDE)],
        day + timedelta(seconds=5),
        SUPPORT,
    )
    assert len(events) == 1
    assert events[0].event_type is EventType.NORMAL_VISITOR


# --------------------------------------------------------------------------- #
# Multiple people and input filtering
# --------------------------------------------------------------------------- #
def test_multiple_people_have_independent_presences() -> None:
    manager = make_manager()
    manager.update([person_obs(0, track_id=1)], T, SUPPORT)
    manager.update(
        [person_obs(5, track_id=1), person_obs(5, track_id=2)], T + timedelta(seconds=5), SUPPORT
    )
    visitor = manager.update(
        [person_obs(10, track_id=1, box=OUTSIDE), person_obs(10, track_id=2)],
        T + timedelta(seconds=10),
        SUPPORT,
    )
    assert len(visitor) == 1
    assert visitor[0].event_type is EventType.NORMAL_VISITOR
    assert visitor[0].track_ids == (1,)
    assert visitor[0].metadata["dwell_seconds"] == 10.0

    loiter = manager.update(
        [person_obs(35, track_id=2)], T + timedelta(seconds=35), SUPPORT
    )
    assert len(loiter) == 1
    assert loiter[0].event_type is EventType.DOORSTEP_LOITERING
    assert loiter[0].track_ids == (2,)
    assert loiter[0].start_timestamp == T + timedelta(seconds=5)
    assert loiter[0].metadata["dwell_seconds"] == 30.0


def test_untracked_and_non_person_observations_are_ignored_by_manager() -> None:
    manager = make_manager()
    events = manager.update([person_obs(0, track_id=None)], T, SUPPORT)
    assert events == []
    assert manager.active_presences == []
    events = manager.update(
        [person_obs(0, track_id=3, object_class="suitcase")], T, SUPPORT
    )
    assert events == []
    assert manager.active_presences == []
    events = manager.update(
        [person_obs(0, track_id=4, confidence=0.05)], T, SUPPORT
    )
    assert events == []
    assert manager.active_presences == []


def test_snapshot_and_reset() -> None:
    manager = make_manager()
    manager.update([person_obs(0, track_id=1)], T, SUPPORT)
    snapshot = manager.snapshot()
    assert len(snapshot) == 1
    assert snapshot[0]["track_id"] == 1
    assert snapshot[0]["entry_timestamp"].endswith("+00:00")
    manager.reset()
    assert manager.active_presences == []
    assert manager.snapshot() == []
    # After reset a night track emits again instead of continuing the old streak.
    events = manager.update([person_obs(0, base=NIGHT, track_id=1)], NIGHT, SUPPORT)
    assert len(events) == 1
    assert events[0].event_type is EventType.NIGHT_TIME_PRESENCE
