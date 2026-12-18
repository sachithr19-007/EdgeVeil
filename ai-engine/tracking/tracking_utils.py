"""Shared records and helpers for EdgeVeil Module 3 tracking.

This module holds the geometry helpers, the track record, the metadata row and
the drawing code. It has no matching logic; that lives in ``object_tracker.py``.

No face pixels or identity data are stored here. A track is a box, a class, a
score and a path of centres.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Optional, Sequence

import cv2
import numpy as np

from detection.detection_utils import Detection, iso_timestamp

LOGGER = logging.getLogger(__name__)

Box = tuple[int, int, int, int]


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #
def iou(box_a: Box, box_b: Box) -> float:
    """Intersection over union of two boxes. 0.0 when they do not overlap."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0

    intersection = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - intersection
    return float(intersection / union) if union > 0 else 0.0


def centroid(box: Box) -> tuple[float, float]:
    """Centre of a box in pixels."""
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def centroid_distance(point_a: tuple[float, float], point_b: tuple[float, float]) -> float:
    """Euclidean distance between two centres, in pixels."""
    return math.hypot(point_a[0] - point_b[0], point_a[1] - point_b[1])


def clamp_box(box: Box, width: int, height: int) -> Box:
    """Clip a box to the frame and keep it at least one pixel wide and high."""
    x1, y1, x2, y2 = box
    x1 = max(0, min(int(x1), width - 1))
    y1 = max(0, min(int(y1), height - 1))
    x2 = max(x1 + 1, min(int(x2), width - 1))
    y2 = max(y1 + 1, min(int(y2), height - 1))
    return x1, y1, x2, y2


def detection_to_box(detection: Detection) -> Box:
    """Box of a Module 1 detection."""
    return detection.x1, detection.y1, detection.x2, detection.y2


# --------------------------------------------------------------------------- #
# Track record
# --------------------------------------------------------------------------- #
class TrackStatus(str, Enum):
    """Lifecycle state of one track."""

    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    LOST = "lost"
    EXPIRED = "expired"


@dataclass(slots=True)
class Track:
    """One tracked object.

    Attributes:
        track_id: Unique ID, assigned once and never reused.
        object_class: Class name from the detector.
        confidence: Score of the latest matching detection.
        x1, y1, x2, y2: Current box in pixels.
        previous_box: Box before the latest update, or None.
        first_frame: Frame where the track started.
        last_frame: Frame of the latest matching detection.
        frame_number: Latest frame in which the track was updated or missed.
        hits: Number of updates from a detection.
        missed: Consecutive frames without a matching detection.
        status: Tentative, confirmed, lost or expired.
        history: Trajectory points ``(frame_number, cx, cy)``.
        timestamp: ISO 8601 time of the latest update.
        ever_confirmed: True once the track reached ``confirmed``.
    """

    track_id: int
    object_class: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int
    first_frame: int
    last_frame: int
    frame_number: int
    hits: int = 1
    missed: int = 0
    status: TrackStatus = TrackStatus.TENTATIVE
    previous_box: Optional[Box] = None
    history: list[tuple[int, float, float]] = field(default_factory=list)
    max_history: int = 50
    timestamp: str = field(default_factory=iso_timestamp)
    ever_confirmed: bool = False

    @property
    def bounding_box(self) -> Box:
        return self.x1, self.y1, self.x2, self.y2

    @property
    def centroid(self) -> tuple[float, float]:
        return centroid(self.bounding_box)

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def duration_frames(self) -> int:
        """Frames from start to latest update, inclusive."""
        return self.last_frame - self.first_frame + 1

    @property
    def is_active(self) -> bool:
        return self.status is not TrackStatus.EXPIRED

    @property
    def velocity(self) -> tuple[float, float]:
        """Movement in pixels per frame from the last two trajectory points."""
        if len(self.history) < 2:
            return 0.0, 0.0
        (frame_a, x_a, y_a), (frame_b, x_b, y_b) = self.history[-2], self.history[-1]
        span = max(1, frame_b - frame_a)
        return (x_b - x_a) / span, (y_b - y_a) / span

    def observe(self, detection: Detection, frame_number: int, timestamp: str) -> None:
        """Apply a matching detection to this track."""
        box = detection_to_box(detection)
        if box != self.bounding_box:
            self.previous_box = self.bounding_box
        self.x1, self.y1, self.x2, self.y2 = box
        self.object_class = detection.object_class
        self.confidence = float(detection.confidence)
        self.last_frame = frame_number
        self.frame_number = frame_number
        self.timestamp = timestamp
        self.hits += 1
        self.missed = 0
        self._append_history(frame_number)

    def mark_updated(self, frame_number: int) -> None:
        """Note a frame in which the track was not matched."""
        self.frame_number = frame_number

    def _append_history(self, frame_number: int) -> None:
        cx, cy = self.centroid
        self.history.append((frame_number, cx, cy))
        if len(self.history) > self.max_history:
            del self.history[: len(self.history) - self.max_history]

    def to_dict(self) -> dict[str, Any]:
        """Summary of the track, for reports and later modules."""
        return {
            "track_id": int(self.track_id),
            "object_class": self.object_class,
            "confidence": round(float(self.confidence), 4),
            "bounding_box": {
                "x1": int(self.x1),
                "y1": int(self.y1),
                "x2": int(self.x2),
                "y2": int(self.y2),
            },
            "previous_box": (
                {
                    "x1": int(self.previous_box[0]),
                    "y1": int(self.previous_box[1]),
                    "x2": int(self.previous_box[2]),
                    "y2": int(self.previous_box[3]),
                }
                if self.previous_box
                else None
            ),
            "centroid": [round(self.centroid[0], 2), round(self.centroid[1], 2)],
            "first_frame": int(self.first_frame),
            "last_frame": int(self.last_frame),
            "duration_frames": int(self.duration_frames),
            "hits": int(self.hits),
            "missed": int(self.missed),
            "status": self.status.value,
            "timestamp": self.timestamp,
            "trajectory": [
                [int(frame), round(x, 2), round(y, 2)] for frame, x, y in self.history
            ],
        }


# --------------------------------------------------------------------------- #
# Metadata row
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class TrackObservation:
    """One frame row for one track. Written to the tracking metadata file."""

    frame_number: int
    timestamp: str
    track_id: int
    object_class: str
    x1: int
    y1: int
    x2: int
    y2: int
    centroid: tuple[float, float]
    confidence: float
    track_status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_number": int(self.frame_number),
            "timestamp": self.timestamp,
            "track_id": int(self.track_id),
            "object_class": self.object_class,
            "bounding_box": {
                "x1": int(self.x1),
                "y1": int(self.y1),
                "x2": int(self.x2),
                "y2": int(self.y2),
            },
            "centroid": [round(self.centroid[0], 2), round(self.centroid[1], 2)],
            "confidence": round(float(self.confidence), 4),
            "track_status": self.track_status,
        }


# --------------------------------------------------------------------------- #
# Visualisation
# --------------------------------------------------------------------------- #
# Twelve saturated colours. Boxes and trajectories of one ID always use the same
# colour. Small palette keeps the drawing cheap on a Raspberry Pi.
_TRACK_PALETTE: tuple[tuple[int, int, int], ...] = (
    (56, 56, 255),
    (31, 112, 255),
    (10, 249, 72),
    (134, 219, 61),
    (187, 212, 0),
    (49, 210, 207),
    (151, 157, 255),
    (255, 144, 30),
    (232, 62, 232),
    (60, 76, 231),
    (23, 204, 146),
    (29, 178, 255),
)


def track_color(track_id: int) -> tuple[int, int, int]:
    """Stable BGR colour for a track ID."""
    return _TRACK_PALETTE[int(track_id) % len(_TRACK_PALETTE)]


def _label_for(track: Track, show_confidence: bool) -> str:
    if show_confidence:
        return f"ID {track.track_id} {track.object_class} {track.confidence:.2f}"
    return f"ID {track.track_id} {track.object_class}"


def draw_tracks(
    frame: np.ndarray,
    tracks: Sequence[Track],
    show_confidence: bool = True,
    show_trajectory: bool = True,
    trajectory_length: int = 30,
    show_lost: bool = True,
) -> np.ndarray:
    """Return a copy of ``frame`` with boxes, IDs, labels and paths drawn.

    Lost tracks are drawn with a thinner line. Expired tracks are skipped.

    ``frame`` must already be the masked frame. Face pixels are never drawn back.
    """
    if frame is None or frame.size == 0:
        raise ValueError("Cannot draw tracks on an empty frame.")

    canvas = frame.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    for track in tracks:
        if track.status is TrackStatus.EXPIRED:
            continue
        if track.status is TrackStatus.LOST and not show_lost:
            continue

        color = track_color(track.track_id)
        thickness = 2 if track.status is not TrackStatus.LOST else 1
        cv2.rectangle(canvas, (track.x1, track.y1), (track.x2, track.y2), color, thickness)

        if show_trajectory and len(track.history) > 1:
            points = [
                (int(cx), int(cy))
                for _frame, cx, cy in track.history[-max(2, trajectory_length) :]
            ]
            cv2.polylines(canvas, [np.asarray(points, dtype=np.int32)], False, color, 1, cv2.LINE_AA)

        label = _label_for(track, show_confidence)
        scale, text_thickness = 0.45, 1
        (text_width, text_height), baseline = cv2.getTextSize(label, font, scale, text_thickness)
        top = max(track.y1 - text_height - baseline - 4, 0)
        cv2.rectangle(
            canvas,
            (track.x1, top),
            (min(canvas.shape[1] - 1, track.x1 + text_width + 6), top + text_height + baseline + 4),
            color,
            cv2.FILLED,
        )
        cv2.putText(
            canvas,
            label,
            (track.x1 + 3, top + text_height + 2),
            font,
            scale,
            (0, 0, 0),
            text_thickness,
            cv2.LINE_AA,
        )

    return canvas


def draw_track_summary(frame: np.ndarray, text: str) -> np.ndarray:
    """Return a copy of ``frame`` with one line of summary text at the top left."""
    canvas = frame.copy()
    cv2.putText(
        canvas,
        text,
        (8, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 0),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        text,
        (8, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas


def track_ids(tracks: Iterable[Track]) -> list[int]:
    """Sorted IDs of the given tracks."""
    return sorted({track.track_id for track in tracks})
