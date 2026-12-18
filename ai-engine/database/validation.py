"""Privacy validation for stored and received EdgeVeil metadata (Module 8).

The database and the API share these checks. They reject raw camera frames,
pixel arrays, binary data, raw image paths and data URIs. Only approved Module 2
masked-image references are accepted.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

FORBIDDEN_KEYS: frozenset[str] = frozenset(
    {
        "frame",
        "frames",
        "frame_image",
        "frame_bytes",
        "camera_frame",
        "image",
        "images",
        "image_data",
        "image_bytes",
        "image_b64",
        "image_path",
        "pixels",
        "pixel_data",
        "video",
        "video_data",
        "video_bytes",
        "video_path",
        "raw_frame",
        "raw_frames",
        "raw_image",
        "raw_video",
        "raw_image_path",
        "raw_video_path",
        "raw_frame_path",
        "raw_bytes",
        "base64",
    }
)

MASKED_REFERENCE_KEYS: frozenset[str] = frozenset(
    {
        "masked_preview_path",
        "masked_image_path",
        "masked_video_path",
        "masked_image_reference",
    }
)


class MetadataValidationError(ValueError):
    """Raised when a payload is not safe metadata."""


def _is_masked_reference_path(value: str) -> bool:
    text = value.strip().replace("\\", "/")
    if not text:
        return False
    lowered = text.lower()
    if lowered.startswith("data:") or lowered.startswith("http://") or lowered.startswith("https://"):
        return False
    if "\x00" in text or ".." in text.split("/"):
        return False
    parts = [part for part in text.split("/") if part]
    if not parts:
        return False
    if "privacy" in [part.lower() for part in parts[:-1]]:
        return True
    return "masked" in parts[-1].lower()


def check_key(key: str, where: str = "payload") -> None:
    lowered = key.strip().lower()
    if lowered in FORBIDDEN_KEYS or lowered.startswith("raw_"):
        raise MetadataValidationError(
            f"{where} key {key!r} is not allowed. The API accepts metadata and "
            "approved masked-image references only."
        )


def _check_value(value: Any, where: str) -> None:
    if value is None or isinstance(value, (bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise MetadataValidationError(f"{where} must not contain NaN or infinity.")
        return
    if isinstance(value, (bytes, bytearray, memoryview)):
        raise MetadataValidationError(
            f"{where} contains binary data. Only metadata is allowed, never frames."
        )
    if isinstance(value, str):
        if value.strip().lower().startswith("data:"):
            raise MetadataValidationError(
                f"{where} contains an inline data URI. Raw frames are not allowed."
            )
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str) or not key.strip():
                raise MetadataValidationError(f"{where} keys must be non-empty strings.")
            check_key(key, where)
            _check_value(item, f"{where}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _check_value(item, f"{where}[{index}]")
        return
    raise MetadataValidationError(
        f"{where} contains {type(value).__name__}, which is not JSON metadata."
    )


def validate_masked_references(payload: Mapping[str, Any]) -> None:
    def visit(value: Any, where: str) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                lowered = str(key).strip().lower()
                if lowered in MASKED_REFERENCE_KEYS:
                    if item is None:
                        continue
                    if not isinstance(item, str):
                        raise MetadataValidationError(
                            f"{where}.{key} must be a string path to a masked image or None."
                        )
                    if not _is_masked_reference_path(item):
                        raise MetadataValidationError(
                            f"{where}.{key} is not an approved masked-image reference. "
                            "Use a Module 2 masked output path under the privacy folder "
                            "or a file with 'masked' in its name."
                        )
                visit(item, f"{where}.{key}")
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                visit(item, f"{where}[{index}]")

    visit(payload, "payload")


def validate_event_payload(payload: Any) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping):
        raise MetadataValidationError(
            "Request body must be a JSON object with event metadata."
        )
    _check_value(payload, "payload")
    validate_masked_references(payload)
    return payload
