"""Unit tests for the track manager (EdgeVeil Module 3)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

AI_ENGINE_DIR = Path(__file__).resolve().parents[1]
if str(AI_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_ENGINE_DIR))

from config import TrackingConfig  # noqa: E402
from detection.detection_utils import Detection  # noqa: E402
from tracking.track_manager import TrackManager  # noqa: E402
from tracking.tracking_utils import TrackStatus  # noqa: E402

TIME = "2026-12-14T12:00:00.000+00:00"


def det(x1: int = 0, y1: int = 0, x2: int = 50, y2: int = 100, cls: str = "person") -> Detection:
    return Detection(object_class=cls, confidence=0.85, x1=x1, y1=y1, x2=x2, y2=y2)


@pytest.fixture()
def manager() -> TrackManager:
    return TrackManager(TrackingConfig(max_missed_frames=2, min_confirmation_frames=2))


def test_create_track_fields(manager: TrackManager) -> None:
    track = manager.create_track(det(10, 20, 60, 120), 5, TIME)

    assert track.track_id == 1
    assert track.object_class == "person"
    assert track.bounding_box == (10, 20, 60, 120)
    assert track.centroid == (35.0, 70.0)
    assert track.first_frame == 5
    assert track.last_frame == 5
    assert track.hits == 1
    assert track.missed == 0
    assert track.status is TrackStatus.TENTATIVE
    assert track.history == [(5, 35.0, 70.0)]
    assert track.timestamp == TIME


def test_ids_increment_and_are_unique(manager: TrackManager) -> None:
    for index in range(50):
        manager.create_track(det(index * 10, 0, index * 10 + 50, 100), 0, TIME)

    ids = [track.track_id for track in manager.tracks]
    assert ids == list(range(1, 51))
    assert len(set(ids)) == 50
    assert manager.next_track_id == 51


def test_update_confirms_track(manager: TrackManager) -> None:
    track = manager.create_track(det(), 0, TIME)
    manager.update_track(track, det(2, 0, 52, 100), 1, TIME)

    assert track.status is TrackStatus.CONFIRMED
    assert track.ever_confirmed is True
    assert track.hits == 2
    assert track.previous_box == (0, 0, 50, 100)


def test_lost_then_expired(manager: TrackManager) -> None:
    track = manager.create_track(det(), 0, TIME)
    manager.update_track(track, det(), 1, TIME)

    manager.mark_missed(track, 2)
    assert track.status is TrackStatus.LOST
    assert track.missed == 1
    assert track.is_active is True

    manager.mark_missed(track, 3)
    assert track.status is TrackStatus.LOST
    assert track.missed == 2

    manager.mark_missed(track, 4)
    assert track.status is TrackStatus.EXPIRED
    assert track.is_active is False
    assert manager.active_tracks() == []


def test_cannot_update_expired_track(manager: TrackManager) -> None:
    track = manager.create_track(det(), 0, TIME)
    track.status = TrackStatus.EXPIRED
    with pytest.raises(ValueError, match="expired"):
        manager.update_track(track, det(), 1, TIME)


def test_reappearing_track_keeps_id(manager: TrackManager) -> None:
    track = manager.create_track(det(), 0, TIME)
    manager.update_track(track, det(), 1, TIME)
    manager.mark_missed(track, 2)
    manager.update_track(track, det(4, 2, 54, 102), 3, TIME)

    assert track.status is TrackStatus.CONFIRMED
    assert track.missed == 0
    assert track.track_id == 1
    assert track.last_frame == 3


def test_history_is_capped() -> None:
    manager = TrackManager(TrackingConfig(max_track_history=4, min_confirmation_frames=1))
    track = manager.create_track(det(), 0, TIME)
    for frame in range(1, 10):
        manager.update_track(track, det(0, 0, 50, 100), frame, TIME)

    assert len(track.history) == 4
    assert track.history[-1][0] == 9


def test_observations_are_recorded_per_frame(manager: TrackManager) -> None:
    track = manager.create_track(det(), 0, TIME)
    manager.update_track(track, det(), 1, TIME)
    manager.record_observations(1, TIME)
    manager.mark_missed(track, 2)
    manager.record_observations(2, TIME)

    rows = manager.observations
    assert len(rows) == 2
    assert rows[0].track_status == "confirmed"
    assert rows[1].track_status == "lost"
    assert rows[1].frame_number == 2
    assert rows[1].to_dict()["bounding_box"] == {"x1": 0, "y1": 0, "x2": 50, "y2": 100}


def test_finalize_expires_active_tracks(manager: TrackManager) -> None:
    track = manager.create_track(det(), 0, TIME)
    manager.finalize()

    assert track.status is TrackStatus.EXPIRED
    stats = manager.stats()
    assert stats.expired_tracks == 1
    assert stats.active_tracks == 0


def test_stats_counts_and_average_duration(manager: TrackManager) -> None:
    first = manager.create_track(det(), 0, TIME)
    manager.update_track(first, det(), 2, TIME)
    second = manager.create_track(det(200, 0, 250, 100), 0, TIME)
    manager.finalize()

    stats = manager.stats()
    assert stats.unique_tracks == 2
    assert stats.confirmed_tracks == 1
    assert stats.expired_tracks == 2
    assert stats.average_track_duration_frames == pytest.approx((3 + 1) / 2)
    assert stats.to_dict()["unique_tracks"] == 2
    assert second.track_id == 2


def test_reset_clears_state_and_ids(manager: TrackManager) -> None:
    manager.create_track(det(), 0, TIME)
    manager.record_observations(0, TIME)
    manager.reset()

    assert manager.tracks == []
    assert manager.observations == []
    assert manager.next_track_id == 1


def test_get_track(manager: TrackManager) -> None:
    track = manager.create_track(det(), 0, TIME)
    assert manager.get(track.track_id) is track
    assert manager.get(999) is None
