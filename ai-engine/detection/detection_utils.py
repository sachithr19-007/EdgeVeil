"""Shared data structures and helpers for EdgeVeil object detection.

This module has no detector code. It holds the result types, input validation,
drawing helpers and JSON helpers, so that image detection, video detection and
later modules (tracking, events, backend) can reuse them.
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import cv2
import numpy as np

LOGGER = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
class EdgeVeilError(Exception):
    """Base error for the detection engine."""


class InputFileError(EdgeVeilError, FileNotFoundError):
    """A required input file is missing or cannot be read."""


class UnsupportedInputError(EdgeVeilError, ValueError):
    """The input file type is not supported by this module."""


class ModelLoadError(EdgeVeilError, RuntimeError):
    """The detection model could not be loaded."""


class OutputWriteError(EdgeVeilError, RuntimeError):
    """An output file could not be written."""


# --------------------------------------------------------------------------- #
# Time helpers
# --------------------------------------------------------------------------- #
def utc_now() -> datetime:
    """Current time with time zone (UTC)."""
    return datetime.now(timezone.utc)


def iso_timestamp(moment: Optional[datetime] = None) -> str:
    """ISO 8601 timestamp in UTC, for example ``2026-12-14T09:15:00.123+00:00``."""
    moment = moment or utc_now()
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.isoformat(timespec="milliseconds")


def frame_timestamp(start: datetime, frame_number: int, fps: float) -> str:
    """Timestamp of a video frame, counted from the start of processing."""
    if fps <= 0:
        return iso_timestamp(start)
    return iso_timestamp(start + timedelta(seconds=frame_number / fps))


class Timer:
    """Measure elapsed time in milliseconds."""

    def __init__(self) -> None:
        self._start = 0.0
        self.elapsed_ms = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000.0


# --------------------------------------------------------------------------- #
# File helpers
# --------------------------------------------------------------------------- #
def resolve_path(path: str | Path) -> Path:
    """Return an absolute path. Relative paths resolve against the current folder."""
    candidate = Path(path).expanduser()
    return candidate.resolve() if candidate.is_absolute() else (Path.cwd() / candidate).resolve()


def validate_input_file(
    path: str | Path,
    allowed_suffixes: Iterable[str],
    label: str = "input",
) -> Path:
    """Check that an input file exists, is a file, and has an allowed suffix.

    Raises:
        InputFileError: the path is missing or is not a file.
        UnsupportedInputError: the suffix is not supported.
    """
    resolved = resolve_path(path)
    allowed = {suffix.lower() for suffix in allowed_suffixes}

    if not resolved.exists():
        raise InputFileError(
            f"{label.capitalize()} file not found: {resolved}. "
            f"Put the file in the input folder or pass a valid path."
        )
    if not resolved.is_file():
        raise InputFileError(f"{label.capitalize()} path is not a file: {resolved}.")

    suffix = resolved.suffix.lower()
    if suffix not in allowed:
        raise UnsupportedInputError(
            f"Unsupported {label} type '{suffix or '<none>'}' for {resolved.name}. "
            f"Supported types: {', '.join(sorted(allowed))}."
        )

    if resolved.stat().st_size == 0:
        raise InputFileError(f"{label.capitalize()} file is empty: {resolved}.")

    return resolved


def ensure_directory(path: str | Path) -> Path:
    """Create a folder (and parents) if needed and return it as a Path."""
    directory = Path(path)
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise OutputWriteError(f"Could not create folder {directory}: {exc}") from exc
    return directory


def load_image(image_path: str | Path) -> np.ndarray:
    """Read an image with OpenCV (BGR) and raise a clear error on failure."""
    resolved = resolve_path(image_path)
    image = cv2.imread(str(resolved), cv2.IMREAD_COLOR)
    if image is None:
        raise InputFileError(
            f"Could not read image: {resolved}. The file may be corrupt or not a real image."
        )
    return image


# --------------------------------------------------------------------------- #
# Detection record
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class Detection:
    """One detected object.

    Attributes:
        object_class: Class name from the model, for example ``person``.
        confidence: Model confidence in the range 0.0 - 1.0.
        x1, y1, x2, y2: Bounding box in pixels, top-left and bottom-right.
        frame_number: Video frame index (0-based), or None for images.
        timestamp: ISO 8601 UTC time of the detection.
    """

    object_class: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int
    frame_number: Optional[int] = None
    timestamp: str = field(default_factory=iso_timestamp)

    def __post_init__(self) -> None:
        if not self.object_class:
            raise ValueError("object_class must not be empty.")
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}.")
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError(
                "bounding box must have x2 > x1 and y2 > y1, got "
                f"({self.x1}, {self.y1}, {self.x2}, {self.y2})."
            )

    @property
    def bounding_box(self) -> tuple[int, int, int, int]:
        return self.x1, self.y1, self.x2, self.y2

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dictionary used by every module and output file."""
        return {
            "object_class": self.object_class,
            "confidence": round(float(self.confidence), 4),
            "bounding_box": {
                "x1": int(self.x1),
                "y1": int(self.y1),
                "x2": int(self.x2),
                "y2": int(self.y2),
            },
            "frame_number": self.frame_number,
            "timestamp": self.timestamp,
        }


def count_by_class(detections: Sequence[Detection]) -> dict[str, int]:
    """Number of detections per class, sorted by class name."""
    return dict(sorted(Counter(det.object_class for det in detections).items()))


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #
_PALETTE: tuple[tuple[int, int, int], ...] = (
    (56, 56, 255),
    (151, 157, 255),
    (31, 112, 255),
    (29, 178, 255),
    (49, 210, 207),
    (10, 249, 72),
    (23, 204, 146),
    (134, 219, 61),
    (52, 147, 26),
    (187, 212, 0),
)


def class_color(class_name: str) -> tuple[int, int, int]:
    """Stable BGR colour per class name, so colours do not change between runs."""
    index = sum(ord(char) for char in class_name) % len(_PALETTE)
    return _PALETTE[index]


def _readable_text_color(background: tuple[int, int, int]) -> tuple[int, int, int]:
    blue, green, red = background
    luminance = 0.114 * blue + 0.587 * green + 0.299 * red
    return (0, 0, 0) if luminance > 140 else (255, 255, 255)


def draw_detections(
    image: np.ndarray,
    detections: Sequence[Detection],
    show_confidence: bool = True,
) -> np.ndarray:
    """Return a copy of the image with bounding boxes and labels drawn on it."""
    canvas = image.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thickness = 0.5, 1

    for det in detections:
        color = class_color(det.object_class)
        cv2.rectangle(canvas, (det.x1, det.y1), (det.x2, det.y2), color, 2)

        label = f"{det.object_class} {det.confidence:.2f}" if show_confidence else det.object_class
        (text_width, text_height), baseline = cv2.getTextSize(label, font, scale, thickness)
        box_top = max(det.y1 - text_height - baseline - 4, 0)
        cv2.rectangle(
            canvas,
            (det.x1, box_top),
            (det.x1 + text_width + 6, box_top + text_height + baseline + 4),
            color,
            cv2.FILLED,
        )
        cv2.putText(
            canvas,
            label,
            (det.x1 + 3, box_top + text_height + 2),
            font,
            scale,
            _readable_text_color(color),
            thickness,
            cv2.LINE_AA,
        )

    return canvas


# --------------------------------------------------------------------------- #
# Result containers
# --------------------------------------------------------------------------- #
@dataclass
class ImageDetectionResult:
    """Structured result of one image detection run."""

    image_path: Path
    detections: list[Detection]
    inference_time_ms: float
    image_width: int
    image_height: int
    model_name: str
    output_path: Optional[Path] = None
    json_path: Optional[Path] = None

    @property
    def detection_count(self) -> int:
        return len(self.detections)

    @property
    def person_count(self) -> int:
        return sum(1 for det in self.detections if det.object_class == "person")

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "image",
            "input_path": str(self.image_path),
            "model": self.model_name,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "inference_time_ms": round(self.inference_time_ms, 2),
            "detection_count": self.detection_count,
            "class_counts": count_by_class(self.detections),
            "output_path": str(self.output_path) if self.output_path else None,
            "detections": [det.to_dict() for det in self.detections],
        }


@dataclass
class VideoDetectionResult:
    """Structured result of one video detection run."""

    video_path: Path
    detections: list[Detection]
    total_frames: int
    processed_frames: int
    average_inference_time_ms: float
    total_processing_time_ms: float
    fps: float
    model_name: str
    frame_stride: int = 1
    frames_with_detections: int = 0
    output_path: Optional[Path] = None
    json_path: Optional[Path] = None

    @property
    def detection_count(self) -> int:
        return len(self.detections)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "video",
            "input_path": str(self.video_path),
            "model": self.model_name,
            "fps": round(self.fps, 3),
            "total_frames": self.total_frames,
            "processed_frames": self.processed_frames,
            "frame_stride": self.frame_stride,
            "frames_with_detections": self.frames_with_detections,
            "average_inference_time_ms": round(self.average_inference_time_ms, 2),
            "total_processing_time_ms": round(self.total_processing_time_ms, 2),
            "detection_count": self.detection_count,
            "class_counts": count_by_class(self.detections),
            "output_path": str(self.output_path) if self.output_path else None,
            "detections": [det.to_dict() for det in self.detections],
        }


def write_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Write a dictionary as UTF-8 JSON and return the path."""
    target = Path(path)
    ensure_directory(target.parent)
    try:
        with target.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
    except OSError as exc:
        raise OutputWriteError(f"Could not write JSON file {target}: {exc}") from exc
    return target
