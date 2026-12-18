"""EdgeVeil Module 2: local face detection and irreversible privacy masking.

Public interface::

    from config import PrivacyConfig
    from privacy import PrivacyProcessor

    processor = PrivacyProcessor(PrivacyConfig(masking_method="solid"))
    result = processor.process_image("input/front_door.jpg")

    print(result.masked_image_path, result.faces_detected, result.privacy_status)

Only masked images and masked videos are written to disk. The raw input is read
from disk, held in memory, and never saved again or sent anywhere.

No face recognition, identity data, event logic or network code lives here.

The processor is imported lazily. That keeps ``python -m
privacy.privacy_processor`` free of import warnings and keeps startup fast.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from privacy.face_detector import (
    FaceDetection,
    FaceDetector,
    FaceDetectorBackend,
    RawFace,
    YuNetBackend,
    create_face_detector,
    ensure_face_model,
)
from privacy.face_masking import (
    MaskingMethod,
    MaskingSettings,
    expand_box,
    mask_faces,
)
from privacy.privacy_verification import (
    PrivacyVerificationResult,
    verify_masked_image,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from privacy.privacy_processor import (
        MaskedImageResult,
        MaskedVideoResult,
        PrivacyProcessor,
    )

_PROCESSOR_NAMES = (
    "MaskedImageResult",
    "MaskedVideoResult",
    "PrivacyProcessor",
    "create_privacy_processor",
)


def __getattr__(name: str) -> Any:
    """Import the processor pipeline on first use, not when the package loads."""
    if name in _PROCESSOR_NAMES:
        module = import_module("privacy.privacy_processor")
        return getattr(module, name)
    raise AttributeError(f"module 'privacy' has no attribute {name!r}")


__all__ = [
    "FaceDetection",
    "FaceDetector",
    "FaceDetectorBackend",
    "MaskedImageResult",
    "MaskedVideoResult",
    "MaskingMethod",
    "MaskingSettings",
    "PrivacyProcessor",
    "PrivacyVerificationResult",
    "RawFace",
    "YuNetBackend",
    "create_face_detector",
    "create_privacy_processor",
    "ensure_face_model",
    "expand_box",
    "mask_faces",
    "verify_masked_image",
]
