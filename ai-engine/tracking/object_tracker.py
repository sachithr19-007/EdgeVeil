"""Lightweight multi-object tracker for EdgeVeil Module 3.

The tracker matches Module 1 detections to existing tracks with two simple
signals, in this order:

1. IoU. Two boxes that overlap by more than ``iou_threshold`` are likely the same
   object in the next frame.
2. Centroid distance. A small, fast object can move so far that the boxes no
   longer overlap. When the centres are closer than
   ``centroid_distance_ratio`` × the frame diagonal, the match is still allowed.

Matching is class aware: ``person`` never matches ``bus``. Confirmed tracks get
first pick of a detection, so an ID stays on the object it started on and a
tentative track does not steal it. The assignment is greedy over pair scores,
which is cheap and good enough for an entryway camera.

No deep-learning re-identification model is used. The tracker does not recognise
people and does not keep appearance data.

Usage::

    from config import TrackingConfig
    from tracking import ObjectTracker

    tracker = ObjectTracker(TrackingConfig())
    for frame_number, detections in enumerate(frames):
        tracks = tracker.update(detections, frame_number)
"""

from __future__ import annotations

import logging
from typing import Optional, Sequence

from config import TrackingConfig
from detection.detection_utils import Detection, iso_timestamp
from tracking.track_manager import TrackManager, TrackingStats
from tracking.tracking_utils import (
    Track,
    TrackStatus,
    centroid,
    centroid_distance,
    detection_to_box,
    iou,
)

LOGGER = logging.getLogger(__name__)

# How much a close centre helps a pair that also overlaps. Small weight: IoU is
# the main signal, distance only breaks ties.
_CENTROID_SCORE_WEIGHT = 0.3


class ObjectTracker:
    """Assign stable IDs to detections across frames.

    Args:
        config: Tracking settings. Defaults to ``TrackingConfig()``.
    """

    def __init__(self, config: Optional[TrackingConfig] = None) -> None:
        self.config = config or TrackingConfig()
        self.manager = TrackManager(self.config)
        self.frames_processed = 0

    # ------------------------------------------------------------------ #
    # Public interface
    # ------------------------------------------------------------------ #
    def update(
        self,
        detections: Sequence[Detection],
        frame_number: int,
        timestamp: Optional[str] = None,
        frame_size: Optional[tuple[int, int]] = None,
    ) -> list[Track]:
        """Match detections to tracks, create and expire tracks, return active tracks.

        Args:
            detections: Module 1 ``Detection`` records for this frame.
            frame_number: 0-based frame index.
            timestamp: ISO 8601 time. Defaults to now.
            frame_size: ``(width, height)`` of the frame, used for the centroid
                gate. Estimated from the boxes when omitted.

        Returns:
            Active tracks after the update, sorted by track ID. Draw these on the
            masked frame.
        """
        if frame_number < 0:
            raise ValueError(f"frame_number must be 0 or more, got {frame_number}.")
        moment = timestamp or iso_timestamp()
        width, height = self._frame_size(frame_size, detections)

        candidates = [
            detection
            for detection in detections
            if detection.confidence >= self.config.confidence_threshold
            and self._class_is_tracked(detection.object_class)
        ]

        tracks = self.manager.active_tracks()
        matches, unmatched_tracks, unmatched_detections = self._match(
            tracks, candidates, width, height
        )

        for track, detection in matches:
            self.manager.update_track(track, detection, frame_number, moment)
        for track in unmatched_tracks:
            self.manager.mark_missed(track, frame_number)
        for detection in unmatched_detections:
            self.manager.create_track(detection, frame_number, moment)

        active = self.manager.active_tracks()
        self.manager.record_observations(frame_number, moment, active)
        self.frames_processed += 1
        return active

    def reset(self) -> None:
        """Drop all tracks. Use between videos."""
        self.manager.reset()
        self.frames_processed = 0

    def stats(self) -> TrackingStats:
        """Summary numbers of the run so far."""
        return self.manager.stats()

    def tracks(self) -> list[Track]:
        """Every track, including expired ones."""
        return self.manager.tracks

    def close(self) -> None:
        """Free memory. The tracker has no model to unload."""

    # ------------------------------------------------------------------ #
    # Matching
    # ------------------------------------------------------------------ #
    def _class_is_tracked(self, object_class: str) -> bool:
        return self.config.tracks_all_classes or object_class in self.config.tracked_classes

    def _match(
        self,
        tracks: Sequence[Track],
        detections: Sequence[Detection],
        frame_width: int,
        frame_height: int,
    ) -> tuple[
        list[tuple[Track, Detection]],
        list[Track],
        list[Detection],
    ]:
        """Greedy class-aware matching of tracks and detections."""
        if not tracks or not detections:
            return [], list(tracks), list(detections)

        max_distance = self.config.max_centroid_distance(frame_width, frame_height)
        scored: list[tuple[int, float, int, int]] = []

        for track_index, track in enumerate(tracks):
            for detection_index, detection in enumerate(detections):
                if detection.object_class != track.object_class:
                    continue

                overlap = iou(track.bounding_box, detection.bounding_box)
                distance = centroid_distance(
                    track.centroid, centroid(detection_to_box(detection))
                )
                if overlap < self.config.iou_threshold and distance > max_distance:
                    continue

                proximity = max(0.0, 1.0 - distance / max_distance) if max_distance > 0 else 0.0
                score = overlap + _CENTROID_SCORE_WEIGHT * proximity
                # Confirmed tracks pick first.
                priority = 0 if track.status is TrackStatus.CONFIRMED else 1
                scored.append((priority, -score, track_index, detection_index))

        scored.sort()

        used_tracks: set[int] = set()
        used_detections: set[int] = set()
        matches: list[tuple[Track, Detection]] = []
        for _priority, _negative_score, track_index, detection_index in scored:
            if track_index in used_tracks or detection_index in used_detections:
                continue
            used_tracks.add(track_index)
            used_detections.add(detection_index)
            matches.append((tracks[track_index], detections[detection_index]))

        unmatched_tracks = [
            track for index, track in enumerate(tracks) if index not in used_tracks
        ]
        unmatched_detections = [
            detection
            for index, detection in enumerate(detections)
            if index not in used_detections
        ]
        return matches, unmatched_tracks, unmatched_detections

    @staticmethod
    def _frame_size(
        frame_size: Optional[tuple[int, int]],
        detections: Sequence[Detection],
    ) -> tuple[int, int]:
        """Use the given frame size, else the largest box, else a 640x480 default."""
        if frame_size is not None:
            width, height = int(frame_size[0]), int(frame_size[1])
            if width > 0 and height > 0:
                return width, height

        width = max((detection.x2 for detection in detections), default=640)
        height = max((detection.y2 for detection in detections), default=480)
        return max(1, width), max(1, height)


def create_tracker(config: Optional[TrackingConfig] = None) -> ObjectTracker:
    """Build a tracker with the given or default config."""
    return ObjectTracker(config or TrackingConfig.from_env())
