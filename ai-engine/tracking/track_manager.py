"""Track lifecycle for EdgeVeil Module 3.

``TrackManager`` owns every track. It assigns IDs, applies detections, counts
missed frames, expires old tracks, keeps the metadata rows and reports summary
numbers.

A new track starts as ``tentative``. After ``min_confirmation_frames`` matching
detections it becomes ``confirmed``. A confirmed track that misses a frame becomes
``lost``. A track of any state that misses more than ``max_missed_frames`` frames
becomes ``expired`` and is removed from the active set.

IDs are never reused, so a later object can never take an older object's ID.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Sequence

from config import TrackingConfig
from detection.detection_utils import Detection
from tracking.tracking_utils import Track, TrackObservation, TrackStatus, detection_to_box

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrackingStats:
    """Summary numbers of a tracking run."""

    unique_tracks: int
    confirmed_tracks: int
    expired_tracks: int
    active_tracks: int
    total_observations: int
    average_track_duration_frames: float

    def to_dict(self) -> dict[str, object]:
        return {
            "unique_tracks": int(self.unique_tracks),
            "confirmed_tracks": int(self.confirmed_tracks),
            "expired_tracks": int(self.expired_tracks),
            "active_tracks": int(self.active_tracks),
            "total_observations": int(self.total_observations),
            "average_track_duration_frames": round(self.average_track_duration_frames, 2),
        }


class TrackManager:
    """Store and update tracks for one video or image run."""

    def __init__(self, config: Optional[TrackingConfig] = None) -> None:
        self.config = config or TrackingConfig()
        self._tracks: dict[int, Track] = {}
        self._observations: list[TrackObservation] = []
        self._next_id = 1

    # ------------------------------------------------------------------ #
    # Access
    # ------------------------------------------------------------------ #
    @property
    def next_track_id(self) -> int:
        return self._next_id

    @property
    def tracks(self) -> list[Track]:
        """Every track, including expired ones, sorted by ID."""
        return [self._tracks[key] for key in sorted(self._tracks)]

    def get(self, track_id: int) -> Optional[Track]:
        return self._tracks.get(int(track_id))

    def active_tracks(self) -> list[Track]:
        """Tracks that are tentative, confirmed or lost."""
        return [track for track in self.tracks if track.is_active]

    def confirmed_tracks(self) -> list[Track]:
        return [track for track in self.tracks if track.status is TrackStatus.CONFIRMED]

    def expired_tracks(self) -> list[Track]:
        return [track for track in self.tracks if track.status is TrackStatus.EXPIRED]

    @property
    def observations(self) -> list[TrackObservation]:
        return list(self._observations)

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def create_track(
        self,
        detection: Detection,
        frame_number: int,
        timestamp: str,
    ) -> Track:
        """Start a new tentative track for a detection that matched nothing."""
        box = detection_to_box(detection)
        track = Track(
            track_id=self._next_id,
            object_class=detection.object_class,
            confidence=float(detection.confidence),
            x1=box[0],
            y1=box[1],
            x2=box[2],
            y2=box[3],
            first_frame=frame_number,
            last_frame=frame_number,
            frame_number=frame_number,
            max_history=self.config.max_track_history,
            timestamp=timestamp,
        )
        track.history.append((frame_number, *track.centroid))
        if self.config.min_confirmation_frames <= 1:
            track.status = TrackStatus.CONFIRMED
            track.ever_confirmed = True

        self._tracks[track.track_id] = track
        self._next_id += 1
        LOGGER.debug(
            "New track %d (%s) at frame %d.", track.track_id, track.object_class, frame_number
        )
        return track

    def update_track(
        self,
        track: Track,
        detection: Detection,
        frame_number: int,
        timestamp: str,
    ) -> Track:
        """Apply a matching detection and refresh the track state."""
        if track.status is TrackStatus.EXPIRED:
            raise ValueError(f"Track {track.track_id} is expired and cannot be updated.")

        track.observe(detection, frame_number, timestamp)
        if track.hits >= self.config.min_confirmation_frames:
            if track.status is not TrackStatus.CONFIRMED:
                LOGGER.debug("Track %d confirmed at frame %d.", track.track_id, frame_number)
            track.status = TrackStatus.CONFIRMED
            track.ever_confirmed = True
        return track

    def mark_missed(self, track: Track, frame_number: int) -> Track:
        """Count one missed frame and expire the track when it misses too often."""
        if track.status is TrackStatus.EXPIRED:
            return track

        track.missed += 1
        track.mark_updated(frame_number)
        if track.missed > self.config.max_missed_frames:
            track.status = TrackStatus.EXPIRED
            LOGGER.debug(
                "Track %d expired after %d missed frame(s).",
                track.track_id,
                track.missed,
            )
        elif track.status is TrackStatus.CONFIRMED:
            track.status = TrackStatus.LOST
        return track

    def record_observations(
        self,
        frame_number: int,
        timestamp: str,
        tracks: Optional[Sequence[Track]] = None,
    ) -> None:
        """Add one metadata row per active track for this frame."""
        for track in tracks if tracks is not None else self.active_tracks():
            if track.status is TrackStatus.EXPIRED:
                continue
            cx, cy = track.centroid
            self._observations.append(
                TrackObservation(
                    frame_number=frame_number,
                    timestamp=timestamp,
                    track_id=track.track_id,
                    object_class=track.object_class,
                    x1=track.x1,
                    y1=track.y1,
                    x2=track.x2,
                    y2=track.y2,
                    centroid=(cx, cy),
                    confidence=track.confidence,
                    track_status=track.status.value,
                )
            )

    def finalize(self) -> None:
        """Expire the tracks that are still active at the end of the run."""
        for track in self.active_tracks():
            track.status = TrackStatus.EXPIRED

    def reset(self) -> None:
        """Drop every track and observation. IDs start again at 1."""
        self._tracks.clear()
        self._observations.clear()
        self._next_id = 1

    # ------------------------------------------------------------------ #
    # Reports
    # ------------------------------------------------------------------ #
    def stats(self) -> TrackingStats:
        """Summary numbers for the report."""
        all_tracks = self.tracks
        durations = [track.duration_frames for track in all_tracks]
        return TrackingStats(
            unique_tracks=len(all_tracks),
            confirmed_tracks=sum(1 for track in all_tracks if track.ever_confirmed),
            expired_tracks=sum(
                1 for track in all_tracks if track.status is TrackStatus.EXPIRED
            ),
            active_tracks=sum(1 for track in all_tracks if track.is_active),
            total_observations=len(self._observations),
            average_track_duration_frames=(
                sum(durations) / len(durations) if durations else 0.0
            ),
        )

    def tracks_summary(self) -> list[dict[str, object]]:
        """Compact per-track rows for the metadata file."""
        return [track.to_dict() for track in self.tracks]
