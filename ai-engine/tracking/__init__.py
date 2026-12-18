"""EdgeVeil Module 3: local multi-object tracking.

Public interface::

    from config import TrackingConfig
    from tracking import TrackingProcessor

    processor = TrackingProcessor(TrackingConfig(max_missed_frames=20))
    result = processor.process_video("input/sample_entry.mp4")

    print(result.output_video_path, result.unique_tracks, result.privacy_status)

Only masked, annotated video is saved. Faces are masked with Module 2 functions
before any box or label is drawn. No raw frame is saved, logged or sent.

The processing pipeline imports lazily, so
``python -m tracking.tracking_processor`` gives no import warning.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from tracking.object_tracker import ObjectTracker, create_tracker
from tracking.track_manager import TrackManager, TrackingStats
from tracking.tracking_utils import (
    Track,
    TrackObservation,
    TrackStatus,
    draw_tracks,
    iou,
    track_color,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from tracking.tracking_processor import (
        TrackingImageResult,
        TrackingProcessor,
        TrackingVideoResult,
    )

_PROCESSOR_NAMES = (
    "TrackingImageResult",
    "TrackingProcessor",
    "TrackingVideoResult",
    "create_tracking_processor",
)


def __getattr__(name: str) -> Any:
    """Import the processing pipeline on first use, not when the package loads."""
    if name in _PROCESSOR_NAMES:
        module = import_module("tracking.tracking_processor")
        return getattr(module, name)
    raise AttributeError(f"module 'tracking' has no attribute {name!r}")


__all__ = [
    "ObjectTracker",
    "TrackingImageResult",
    "TrackingProcessor",
    "TrackingStats",
    "TrackingVideoResult",
    "Track",
    "TrackManager",
    "TrackObservation",
    "TrackStatus",
    "create_tracker",
    "create_tracking_processor",
    "draw_tracks",
    "iou",
    "track_color",
]
