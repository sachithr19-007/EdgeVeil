"""EdgeVeil Module 1: local object detection.

Public interface::

    from config import DetectionConfig
    from detection import Detector

    detector = Detector(DetectionConfig())
    result = detector.detect_image("input/front_door.jpg")

No face masking, tracking, event logic or network code lives here. Those belong
to later modules.
"""

from detection.detection_utils import (
    Detection,
    EdgeVeilError,
    ImageDetectionResult,
    InputFileError,
    ModelLoadError,
    OutputWriteError,
    UnsupportedInputError,
    VideoDetectionResult,
    count_by_class,
)
from detection.detector import (
    CombinedDetectionBackend,
    DetectionBackend,
    Detector,
    RawDetection,
    YOLOBackend,
    available_backends,
    create_detector,
    register_backend,
)

__all__ = [
    "CombinedDetectionBackend",
    "Detection",
    "DetectionBackend",
    "Detector",
    "EdgeVeilError",
    "ImageDetectionResult",
    "InputFileError",
    "ModelLoadError",
    "OutputWriteError",
    "RawDetection",
    "UnsupportedInputError",
    "VideoDetectionResult",
    "YOLOBackend",
    "available_backends",
    "count_by_class",
    "create_detector",
    "register_backend",
]
