"""Unit tests for package arrival, confirmation and removal state (Module 5).

These are synthetic package-class observations. They test the state machine and
rule logic, not a real package detector. The COCO model has no package class.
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
from event_classification.event_models import (  # noqa: E402
    EventType,
    ObjectObservation,
    SupportingContext,
)
from event_classification.event_rules import EventRuleEngine  # noqa: E402
from event_classification.package_state_manager import (  # noqa: E402
    PACKAGE_CONFIRMED,
    PACKAGE_REMOVED,
    PACKAGE_TENTATIVE,
    PackageStateManager,
)

T = datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)
IN_ZONE = (280.0, 220.0, 360.0, 320.0)
OTHER_ZONE_BOX = (300.0, 240.0, 380.0, 340.0)
OUTSIDE = (10.0, 10.0, 60.0, 60.0)
SUPPORT = SupportingContext()


def package_obs(
    seconds: float,
    track_id: int | None = 7,
    box: tuple[float, float, float, float] = IN_ZONE,
    object_class: str = "package",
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


def make_manager(**overrides: object) -> tuple[PackageStateManager, EventRuleEngine]:
    values: dict[str, object] = {
        "package_confirmation_seconds": 2.0,
        "min_package_observations": 2,
        "package_disappearance_timeout_seconds": 5.0,
    }
    values.update(overrides)
    config = EventClassificationConfig(**values)  # type: ignore[arg-type]
    rules = EventRuleEngine(config)
    return PackageStateManager(config, rules), rules


# --------------------------------------------------------------------------- #
# Delivery confirmation
# --------------------------------------------------------------------------- #
def test_single_observation_is_tentative_with_no_event() -> None:
    manager, _ = make_manager()
    events = manager.update([package_obs(0)], T, SUPPORT)
    assert events == []
    states = manager.states
    assert len(states) == 1
    assert states[0].status == PACKAGE_TENTATIVE
    assert states[0].key == "track:7"
    assert states[0].track_id == 7
    assert states[0].observations == 1


def test_package_delivered_after_confirmation_threshold() -> None:
    manager, _ = make_manager()
    assert manager.update([package_obs(0)], T, SUPPORT) == []
    events = manager.update([package_obs(2)], T + timedelta(seconds=2), SUPPORT)
    assert len(events) == 1
    event = events[0]
    assert event.event_type is EventType.PACKAGE_DELIVERED
    assert event.track_ids == (7,)
    assert event.metadata["package_key"] == "track:7"
    assert event.metadata["package_class"] == "package"
    assert event.metadata["observations_in_zone"] == 2
    assert event.metadata["confirmation_threshold_seconds"] == 2.0
    assert event.start_timestamp == T
    assert event.end_timestamp == T + timedelta(seconds=2)
    state = manager.get("track:7")
    assert state is not None
    assert state.status == PACKAGE_CONFIRMED
    assert state.delivered_emitted is True


def test_confirmation_needs_both_time_and_minimum_observations() -> None:
    manager, _ = make_manager(min_package_observations=3)
    assert manager.update([package_obs(0)], T, SUPPORT) == []
    assert manager.update([package_obs(3)], T + timedelta(seconds=3), SUPPORT) == []
    events = manager.update([package_obs(4)], T + timedelta(seconds=4), SUPPORT)
    assert len(events) == 1
    assert events[0].event_type is EventType.PACKAGE_DELIVERED
    assert events[0].metadata["observations_in_zone"] == 3


def test_confirmation_waits_when_time_below_threshold() -> None:
    manager, _ = make_manager()
    manager.update([package_obs(0)], T, SUPPORT)
    events = manager.update([package_obs(1.5)], T + timedelta(seconds=1.5), SUPPORT)
    assert events == []
    assert manager.get("track:7").status == PACKAGE_TENTATIVE
    events = manager.update([package_obs(2.0)], T + timedelta(seconds=2.0), SUPPORT)
    assert len(events) == 1


def test_zero_confirmation_settings_confirm_at_once() -> None:
    manager, _ = make_manager(
        package_confirmation_seconds=0.0, min_package_observations=1
    )
    events = manager.update([package_obs(0)], T, SUPPORT)
    assert len(events) == 1
    assert events[0].event_type is EventType.PACKAGE_DELIVERED


def test_package_outside_zone_does_not_create_delivery() -> None:
    manager, _ = make_manager()
    assert manager.update([package_obs(0, box=OUTSIDE)], T, SUPPORT) == []
    assert manager.update([package_obs(2, box=OUTSIDE)], T + timedelta(seconds=2), SUPPORT) == []
    assert manager.states == []


def test_non_package_classes_never_enter_package_state() -> None:
    manager, _ = make_manager()
    for seconds in (0, 2, 4):
        events = manager.update(
            [package_obs(seconds, object_class="suitcase")],
            T + timedelta(seconds=seconds),
            SUPPORT,
        )
        assert events == []
    assert manager.states == []
    # A configured package class with low confidence is also ignored.
    events = manager.update([package_obs(5, confidence=0.1)], T + timedelta(seconds=5), SUPPORT)
    assert events == []
    assert manager.states == []


def test_disabled_package_classes_ignore_everything() -> None:
    manager, _ = make_manager(package_class_names=())
    assert manager.update([package_obs(0)], T, SUPPORT) == []
    assert manager.update([package_obs(2)], T + timedelta(seconds=2), SUPPORT) == []
    assert manager.states == []


# --------------------------------------------------------------------------- #
# Removal and temporary failures
# --------------------------------------------------------------------------- #
def _confirm_package(manager: PackageStateManager) -> list:
    manager.update([package_obs(0)], T, SUPPORT)
    return manager.update([package_obs(2)], T + timedelta(seconds=2), SUPPORT)


def test_removal_after_disappearance_timeout_only() -> None:
    manager, _ = make_manager()
    delivered = _confirm_package(manager)
    assert len(delivered) == 1

    # One missing frame is not a removal.
    assert manager.update([], T + timedelta(seconds=3), SUPPORT) == []
    assert manager.get("track:7").status == PACKAGE_CONFIRMED
    # Four seconds after last seen: below the 5 s timeout.
    assert manager.update([], T + timedelta(seconds=6), SUPPORT) == []
    # Five seconds after last seen: timeout reached, exactly one removal event.
    events = manager.update([], T + timedelta(seconds=7), SUPPORT)
    assert len(events) == 1
    removal = events[0]
    assert removal.event_type is EventType.PACKAGE_REMOVED
    assert removal.track_ids == (7,)
    assert removal.start_timestamp == T + timedelta(seconds=2)
    assert removal.end_timestamp == T + timedelta(seconds=7)
    assert "Previously confirmed package" in removal.evidence[0]
    assert any("no longer present" in line for line in removal.evidence)
    assert any("Disappearance timeout exceeded: 5.0 s >= 5.0 s" in line for line in removal.evidence)
    state = manager.get("track:7")
    assert state.status == PACKAGE_REMOVED
    assert state.removed_emitted is True
    # Later frames do not emit a second removal.
    assert manager.update([], T + timedelta(seconds=20), SUPPORT) == []
    assert manager.update([], T + timedelta(seconds=40), SUPPORT) == []


def test_temporary_detection_failure_does_not_remove_package() -> None:
    manager, _ = make_manager()
    _confirm_package(manager)

    assert manager.update([], T + timedelta(seconds=3), SUPPORT) == []
    assert manager.update([], T + timedelta(seconds=4), SUPPORT) == []
    # Package is detected again in the zone: the absence timer resets.
    events = manager.update([package_obs(5)], T + timedelta(seconds=5), SUPPORT)
    assert events == []
    assert manager.get("track:7").status == PACKAGE_CONFIRMED
    # New timeout is measured from the fresh observation at t=5.
    assert manager.update([], T + timedelta(seconds=8), SUPPORT) == []
    removal = manager.update([], T + timedelta(seconds=10), SUPPORT)
    assert len(removal) == 1
    assert removal[0].event_type is EventType.PACKAGE_REMOVED


def test_package_leaving_zone_counts_as_absence_and_removes_after_timeout() -> None:
    manager, _ = make_manager()
    _confirm_package(manager)
    # Observed outside the zone at t=4: last seen inside was t=2.
    assert manager.update([package_obs(4, box=OUTSIDE)], T + timedelta(seconds=4), SUPPORT) == []
    # At t=6 absence is 4 s, below timeout.
    assert manager.update([], T + timedelta(seconds=6), SUPPORT) == []
    # At t=7 absence is 5 s, removal is reported.
    events = manager.update([], T + timedelta(seconds=7), SUPPORT)
    assert len(events) == 1
    assert events[0].event_type is EventType.PACKAGE_REMOVED
    assert events[0].start_timestamp == T + timedelta(seconds=2)


def test_package_leaving_and_returning_before_timeout_is_not_removed() -> None:
    manager, _ = make_manager()
    _confirm_package(manager)
    manager.update([package_obs(4, box=OUTSIDE)], T + timedelta(seconds=4), SUPPORT)
    manager.update([], T + timedelta(seconds=6), SUPPORT)
    events = manager.update([package_obs(7)], T + timedelta(seconds=7), SUPPORT)
    assert events == []
    assert manager.get("track:7").status == PACKAGE_CONFIRMED
    assert manager.update([], T + timedelta(seconds=11), SUPPORT) == []
    assert manager.get("track:7").status == PACKAGE_CONFIRMED
    removed = manager.update([], T + timedelta(seconds=12), SUPPORT)
    assert len(removed) == 1


# --------------------------------------------------------------------------- #
# Duplicates and multiple packages
# --------------------------------------------------------------------------- #
def test_repeated_package_observations_do_not_duplicate_delivery() -> None:
    manager, _ = make_manager()
    events = []
    for seconds in range(0, 8):
        events.extend(
            manager.update([package_obs(seconds)], T + timedelta(seconds=seconds), SUPPORT)
        )
    delivered = [event for event in events if event.event_type is EventType.PACKAGE_DELIVERED]
    assert len(delivered) == 1
    assert manager.get("track:7").observations == 8
    assert manager.get("track:7").delivered_emitted is True


def test_untracked_package_uses_box_overlap_and_confirms_without_track_id() -> None:
    manager, _ = make_manager()
    assert manager.update([package_obs(0, track_id=None)], T, SUPPORT) == []
    # Overlapping box in the next frame reuses the same untracked package key.
    events = manager.update(
        [package_obs(2, track_id=None, box=OTHER_ZONE_BOX)],
        T + timedelta(seconds=2),
        SUPPORT,
    )
    assert len(events) == 1
    event = events[0]
    assert event.event_type is EventType.PACKAGE_DELIVERED
    assert event.track_ids == ()
    assert event.metadata["package_key"] == "untracked:1"
    assert len(manager.states) == 1


def test_two_untracked_packages_get_separate_states() -> None:
    manager, _ = make_manager()
    first = package_obs(0, track_id=None, box=(270.0, 220.0, 330.0, 300.0))
    second = package_obs(0, track_id=None, box=(400.0, 220.0, 460.0, 300.0))
    assert manager.update([first, second], T, SUPPORT) == []
    assert len(manager.states) == 2
    assert {state.key for state in manager.states} == {"untracked:1", "untracked:2"}


def test_multiple_tracked_packages_deliver_and_remove_independently() -> None:
    manager, _ = make_manager()
    p1 = package_obs(0, track_id=7)
    p2 = package_obs(0, track_id=9, box=(400.0, 220.0, 460.0, 300.0))
    assert manager.update([p1, p2], T, SUPPORT) == []
    events = manager.update(
        [
            package_obs(2, track_id=7),
            package_obs(2, track_id=9, box=(400.0, 220.0, 460.0, 300.0)),
        ],
        T + timedelta(seconds=2),
        SUPPORT,
    )
    delivered_ids = sorted(event.track_ids[0] for event in events)
    assert delivered_ids == [7, 9]
    assert all(event.event_type is EventType.PACKAGE_DELIVERED for event in events)

    # Package 7 is seen again; package 9 disappears.
    assert manager.update([package_obs(4, track_id=7)], T + timedelta(seconds=4), SUPPORT) == []
    removed = manager.update([], T + timedelta(seconds=7), SUPPORT)
    assert len(removed) == 1
    assert removed[0].event_type is EventType.PACKAGE_REMOVED
    assert removed[0].track_ids == (9,)
    assert manager.get("track:7").status == PACKAGE_CONFIRMED
    assert manager.get("track:9").status == PACKAGE_REMOVED


def test_package_reappearing_after_removal_starts_new_delivery() -> None:
    manager, _ = make_manager()
    _confirm_package(manager)
    manager.update([], T + timedelta(seconds=7), SUPPORT)
    assert manager.get("track:7").status == PACKAGE_REMOVED
    # Same track ID later appears again: a fresh state can confirm a new delivery.
    assert manager.update([package_obs(10)], T + timedelta(seconds=10), SUPPORT) == []
    events = manager.update([package_obs(12)], T + timedelta(seconds=12), SUPPORT)
    assert len(events) == 1
    assert events[0].event_type is EventType.PACKAGE_DELIVERED
    assert events[0].start_timestamp == T + timedelta(seconds=10)


def test_lost_and_expired_package_rows_are_not_fresh_observations() -> None:
    manager, _ = make_manager()
    _confirm_package(manager)
    # A lost row must not refresh last_seen_in_zone.
    assert manager.update(
        [package_obs(4, status="lost")], T + timedelta(seconds=4), SUPPORT
    ) == []
    assert manager.update(
        [package_obs(5, status="expired")], T + timedelta(seconds=5), SUPPORT
    ) == []
    # Last fresh in-zone observation was t=2, so removal happens at t=7.
    events = manager.update([], T + timedelta(seconds=7), SUPPORT)
    assert len(events) == 1
    assert events[0].event_type is EventType.PACKAGE_REMOVED


def test_snapshot_and_reset() -> None:
    manager, _ = make_manager()
    _confirm_package(manager)
    snapshot = manager.snapshot()
    assert len(snapshot) == 1
    assert snapshot[0]["package_key"] == "track:7"
    assert snapshot[0]["status"] == PACKAGE_CONFIRMED
    assert snapshot[0]["track_id"] == 7
    manager.reset()
    assert manager.states == []
    assert manager.snapshot() == []
    # Untracked counter starts again after reset.
    manager.update([package_obs(0, track_id=None)], T, SUPPORT)
    assert manager.states[0].key == "untracked:1"


def test_manager_ignores_future_observation() -> None:
    manager, _ = make_manager()
    # Observation timestamp after the frame time is ignored.
    future = ObjectObservation(
        object_class="package",
        timestamp=T + timedelta(seconds=10),
        bounding_box=IN_ZONE,
        confidence=0.9,
        track_id=7,
        frame_size=(640, 480),
    )
    assert manager.update([future], T, SUPPORT) == []
    assert manager.states == []
