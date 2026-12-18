"""Unit tests for the object tracker (EdgeVeil Module 3).

All detections are synthetic, so the results are deterministic. These tests do
not measure tracking accuracy; they check that IDs, matching and track state
behave as designed.

Run from ``ai-engine``::

    python -m pytest tests/test_object_tracker.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

AI_ENGINE_DIR = Path(__file__).resolve().parents[1]
if str(AI_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_ENGINE_DIR))

from config import TrackingConfig  # noqa: E402
from detection.detection_utils import Detection  # noqa: E402
from tracking.object_tracker import ObjectTracker  # noqa: E402
from tracking.tracking_utils import TrackStatus, centroid, centroid_distance, iou  # noqa: E402

FRAME = (640, 480)


def det(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    object_class: str = "person",
    confidence: float = 0.9,
) -> Detection:
    return Detection(object_class=object_class, confidence=confidence, x1=x1, y1=y1, x2=x2, y2=y2)


def config(**overrides) -> TrackingConfig:
    base = {
        "iou_threshold": 0.3,
        "centroid_distance_ratio": 0.1,
        "max_missed_frames": 5,
        "min_confirmation_frames": 3,
        "max_track_history": 50,
        "confidence_threshold": 0.35,
        "tracked_classes": ("person",),
    }
    base.update(overrides)
    return TrackingConfig(**base)


@pytest.fixture()
def tracker() -> ObjectTracker:
    return ObjectTracker(config())


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def test_iou_of_same_box_is_one() -> None:
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0


def test_iou_of_separate_boxes_is_zero() -> None:
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_iou_of_half_overlap() -> None:
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_centroid_helpers() -> None:
    assert centroid((10, 20, 30, 40)) == (20.0, 30.0)
    assert centroid_distance((0, 0), (3, 4)) == 5.0


# --------------------------------------------------------------------------- #
# Single object
# --------------------------------------------------------------------------- #
def test_single_object_keeps_one_id(tracker: ObjectTracker) -> None:
    ids = []
    for frame in range(5):
        tracks = tracker.update([det(100 + frame * 2, 100, 160 + frame * 2, 240)], frame)
        ids.append([track.track_id for track in tracks])

    assert ids == [[1], [1], [1], [1], [1]]
    assert tracker.stats().unique_tracks == 1


def test_boxes_and_trajectory_update(tracker: ObjectTracker) -> None:
    tracker.update([det(100, 100, 160, 240)], 0)
    tracker.update([det(110, 105, 170, 245)], 1)
    track = tracker.tracks()[0]

    assert track.bounding_box == (110, 105, 170, 245)
    assert track.previous_box == (100, 100, 160, 240)
    assert track.centroid == (140.0, 175.0)
    assert track.history == [(0, 130.0, 170.0), (1, 140.0, 175.0)]
    assert track.duration_frames == 2


def test_velocity_uses_last_two_points(tracker: ObjectTracker) -> None:
    tracker.update([det(100, 100, 160, 240)], 0)
    tracker.update([det(110, 104, 170, 244)], 1)
    velocity_x, velocity_y = tracker.tracks()[0].velocity
    assert velocity_x == pytest.approx(10.0)
    assert velocity_y == pytest.approx(4.0)


# --------------------------------------------------------------------------- #
# Multiple objects and new IDs
# --------------------------------------------------------------------------- #
def test_multiple_objects_get_distinct_ids(tracker: ObjectTracker) -> None:
    tracks = tracker.update(
        [det(0, 0, 50, 100), det(300, 0, 350, 100), det(500, 200, 550, 300)], 0
    )
    assert len(tracks) == 3
    assert len({track.track_id for track in tracks}) == 3

    tracks = tracker.update(
        [det(2, 0, 52, 100), det(302, 0, 352, 100), det(502, 200, 552, 300)], 1
    )
    assert {track.track_id for track in tracks} == {1, 2, 3}


def test_new_object_gets_new_id(tracker: ObjectTracker) -> None:
    tracker.update([det(0, 0, 50, 100)], 0)
    tracks = tracker.update([det(0, 0, 50, 100), det(400, 100, 450, 200)], 1)

    new_track = next(track for track in tracks if track.bounding_box[0] == 400)
    assert new_track.track_id == 2
    assert len(tracks) == 2


def test_ids_are_not_reused_after_expiry() -> None:
    tracker = ObjectTracker(config(max_missed_frames=1))
    tracker.update([det(0, 0, 50, 100)], 0)
    tracker.update([], 1)
    tracker.update([], 2)

    assert tracker.tracks()[0].status is TrackStatus.EXPIRED
    tracks = tracker.update([det(0, 0, 50, 100)], 3)
    assert tracks[0].track_id == 2


# --------------------------------------------------------------------------- #
# Missed detections and expiry
# --------------------------------------------------------------------------- #
def test_missed_frame_keeps_the_track_lost(tracker: ObjectTracker) -> None:
    tracker.update([det(100, 100, 160, 240)], 0)
    tracker.update([det(100, 100, 160, 240)], 1)
    tracker.update([det(100, 100, 160, 240)], 2)
    tracker.update([], 3)

    track = tracker.tracks()[0]
    assert track.status is TrackStatus.LOST
    assert track.missed == 1

    tracks = tracker.update([det(100, 100, 160, 240)], 4)
    assert tracks[0].track_id == 1
    assert track.status is TrackStatus.CONFIRMED
    assert track.missed == 0


def test_track_expires_after_max_missed_frames() -> None:
    tracker = ObjectTracker(config(max_missed_frames=3, min_confirmation_frames=1))
    tracker.update([det(0, 0, 50, 100)], 0)

    for frame in range(1, 4):
        tracker.update([], frame)
    assert tracker.tracks()[0].status is TrackStatus.LOST

    tracker.update([], 4)
    assert tracker.tracks()[0].status is TrackStatus.EXPIRED
    assert tracker.update([], 5) == []


def test_empty_detection_frames_create_no_tracks(tracker: ObjectTracker) -> None:
    assert tracker.update([], 0) == []
    assert tracker.stats().unique_tracks == 0


# --------------------------------------------------------------------------- #
# Matching signals
# --------------------------------------------------------------------------- #
def test_class_mismatch_creates_a_new_track() -> None:
    tracker = ObjectTracker(config(tracked_classes=("person", "bus")))
    tracker.update([det(100, 100, 160, 240, object_class="person")], 0)
    tracker.update([det(100, 100, 160, 240, object_class="person")], 1)

    tracks = tracker.update([det(100, 100, 160, 240, object_class="bus")], 2)
    bus_track = next(track for track in tracks if track.object_class == "bus")
    assert bus_track.track_id == 2


def test_centroid_gate_matches_without_overlap() -> None:
    """A fast small object can jump further than its own width."""
    tracker = ObjectTracker(config(iou_threshold=0.5))
    tracker.update([det(100, 100, 110, 120)], 0)
    tracker.update([det(100, 100, 110, 120)], 1)
    # Move 60 px right: no overlap, but inside 10 % of the 640x480 diagonal (80 px).
    tracks = tracker.update([det(160, 100, 170, 120)], 2)

    assert tracks[0].track_id == 1


def test_far_jump_creates_a_new_track() -> None:
    tracker = ObjectTracker(config(iou_threshold=0.5, centroid_distance_ratio=0.05))
    tracker.update([det(0, 0, 20, 20)], 0)
    tracks = tracker.update([det(400, 300, 420, 320)], 1)

    assert tracks[-1].track_id == 2


def test_low_confidence_detection_is_ignored() -> None:
    tracker = ObjectTracker(config(confidence_threshold=0.6))
    assert tracker.update([det(0, 0, 50, 100, confidence=0.4)], 0) == []


def test_untracked_class_is_ignored() -> None:
    tracker = ObjectTracker(config(tracked_classes=("person",)))
    assert tracker.update([det(0, 0, 50, 100, object_class="bus")], 0) == []


def test_all_classes_can_be_tracked() -> None:
    tracker = ObjectTracker(config(tracked_classes=()))
    tracks = tracker.update([det(0, 0, 50, 100, object_class="bus")], 0)
    assert len(tracks) == 1


def test_one_detection_cannot_join_two_tracks(tracker: ObjectTracker) -> None:
    tracker.update([det(0, 0, 50, 100)], 0)
    tracker.update([det(2, 0, 52, 100)], 1)
    # Two tracks exist now. One detection at the same place must match one.
    tracker.update([det(4, 0, 54, 100)], 2)
    stats = tracker.stats()
    assert stats.unique_tracks == 1


# --------------------------------------------------------------------------- #
# Lifecycle and config
# --------------------------------------------------------------------------- #
def test_confirmation_after_min_frames(tracker: ObjectTracker) -> None:
    statuses = []
    for frame in range(3):
        track = tracker.update([det(0, 0, 50, 100)], frame)[0]
        statuses.append(track.status)

    assert statuses == [TrackStatus.TENTATIVE, TrackStatus.TENTATIVE, TrackStatus.CONFIRMED]
    assert track.ever_confirmed is True


def test_single_hit_confirmation_config() -> None:
    tracker = ObjectTracker(config(min_confirmation_frames=1))
    track = tracker.update([det(0, 0, 50, 100)], 0)[0]
    assert track.status is TrackStatus.CONFIRMED


def test_stats_report(tmp_path: Path) -> None:
    tracker = ObjectTracker(config(min_confirmation_frames=2))
    tracker.update([det(0, 0, 50, 100)], 0)
    tracker.update([det(0, 0, 50, 100), det(300, 100, 350, 200)], 1)
    tracker.update([det(0, 0, 50, 100)], 2)
    tracker.manager.finalize()

    stats = tracker.stats()
    assert stats.unique_tracks == 2
    assert stats.confirmed_tracks == 1
    assert stats.expired_tracks == 2
    assert stats.active_tracks == 0
    assert stats.total_observations > 0
    assert tmp_path.exists()


def test_reset_clears_tracks(tracker: ObjectTracker) -> None:
    tracker.update([det(0, 0, 50, 100)], 0)
    tracker.reset()
    assert tracker.tracks() == []
    assert tracker.update([det(0, 0, 50, 100)], 0)[0].track_id == 1


def test_negative_frame_number_is_rejected(tracker: ObjectTracker) -> None:
    with pytest.raises(ValueError):
        tracker.update([det(0, 0, 50, 100)], -1)


def test_tracking_config_validation() -> None:
    with pytest.raises(ValueError):
        TrackingConfig(iou_threshold=1.5)
    with pytest.raises(ValueError):
        TrackingConfig(max_missed_frames=-1)
    with pytest.raises(ValueError):
        TrackingConfig(min_confirmation_frames=0)
    with pytest.raises(ValueError):
        TrackingConfig(max_track_history=1)
    with pytest.raises(ValueError):
        TrackingConfig(frame_stride=0)


def test_tracking_config_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EDGEVEIL_TRACK_IOU", "0.45")
    monkeypatch.setenv("EDGEVEIL_TRACK_MAX_MISSED", "9")
    monkeypatch.setenv("EDGEVEIL_TRACK_CLASSES", "person, car")
    config = TrackingConfig.from_env()

    assert config.iou_threshold == 0.45
    assert config.max_missed_frames == 9
    assert config.tracked_classes == ("person", "car")


def test_tracking_config_classes_all(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EDGEVEIL_TRACK_CLASSES", "all")
    assert TrackingConfig.from_env().tracks_all_classes is True


def test_track_to_dict_has_required_fields(tracker: ObjectTracker) -> None:
    tracker.update([det(0, 0, 50, 100)], 0)
    payload = tracker.tracks()[0].to_dict()

    for key in (
        "track_id",
        "object_class",
        "bounding_box",
        "centroid",
        "confidence",
        "status",
        "trajectory",
        "hits",
        "missed",
    ):
        assert key in payload
