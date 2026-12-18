"""Privacy masking for detected faces (Module 2).

Two methods:

``solid``
    Fill the face box with one opaque colour. No face pixels remain. This is the
    recommended default for a high-security entryway system.

``blur``
    Apply a strong Gaussian blur to the face box. The face is hard to recognise,
    but pixel information remains and blur can be attacked in some cases. Use it
    only when the scene must stay readable, for example to check a delivery.

Both methods change a copy of the image. The caller's array is never modified,
which makes it easy to compare the original and the masked result.

Usage::

    from config import PrivacyConfig
    from privacy.face_masking import MaskingSettings, mask_faces

    settings = MaskingSettings.from_config(PrivacyConfig())
    masked = mask_faces(image, faces, settings)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Sequence

import cv2
import numpy as np

from config import (
    DEFAULT_MASK_COLOUR,
    MASKING_METHOD_BLUR,
    MASKING_METHOD_SOLID,
    SUPPORTED_MASKING_METHODS,
    PrivacyConfig,
)

LOGGER = logging.getLogger(__name__)

Box = tuple[int, int, int, int]


class MaskingMethod(str, Enum):
    """Supported masking methods."""

    SOLID = MASKING_METHOD_SOLID
    BLUR = MASKING_METHOD_BLUR


def parse_masking_method(value: str | MaskingMethod) -> MaskingMethod:
    """Turn a string into a ``MaskingMethod`` and reject unknown names.

    Raises:
        ValueError: the method is not supported.
    """
    if isinstance(value, MaskingMethod):
        return value
    key = str(value).strip().lower()
    if key not in SUPPORTED_MASKING_METHODS:
        raise ValueError(
            f"Unknown masking method {value!r}. Choose one of "
            f"{', '.join(sorted(SUPPORTED_MASKING_METHODS))}."
        )
    return MaskingMethod(key)


@dataclass(frozen=True, slots=True)
class MaskingSettings:
    """How to mask one face box.

    Attributes:
        method: ``solid`` (default) or ``blur``.
        blur_strength: Gaussian kernel size. Made odd automatically.
        mask_colour: B, G, R colour of a solid mask.
        box_margin: Grow each box by this fraction of its width and height, so
            ears and chin are covered. 0.15 is the default.
    """

    method: MaskingMethod = MaskingMethod.SOLID
    blur_strength: int = 51
    mask_colour: tuple[int, int, int] = DEFAULT_MASK_COLOUR
    box_margin: float = 0.15

    def __post_init__(self) -> None:
        if self.blur_strength < 3:
            raise ValueError(f"blur_strength must be at least 3, got {self.blur_strength}.")
        if len(self.mask_colour) != 3 or not all(
            0 <= int(value) <= 255 for value in self.mask_colour
        ):
            raise ValueError(f"mask_colour must be three values in 0-255, got {self.mask_colour}.")
        if not 0.0 <= self.box_margin <= 1.0:
            raise ValueError(f"box_margin must be in [0, 1], got {self.box_margin}.")

    @property
    def method_name(self) -> str:
        return self.method.value

    @classmethod
    def from_config(cls, config: PrivacyConfig) -> "MaskingSettings":
        """Build settings from a ``PrivacyConfig``."""
        return cls(
            method=parse_masking_method(config.masking_method),
            blur_strength=config.blur_strength,
            mask_colour=tuple(int(value) for value in config.mask_colour),
            box_margin=config.box_margin,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "method": self.method_name,
            "blur_strength": int(self.blur_strength),
            "mask_colour": [int(value) for value in self.mask_colour],
            "box_margin": float(self.box_margin),
        }


def expand_box(
    box: Box,
    margin: float,
    image_width: int,
    image_height: int,
) -> Box:
    """Grow a box by ``margin`` of its size and clip it to the image.

    Raises:
        ValueError: the box is empty or the image size is not positive.
    """
    x1, y1, x2, y2 = (int(value) for value in box)
    if image_width <= 0 or image_height <= 0:
        raise ValueError(f"Image size must be positive, got {image_width}x{image_height}.")
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Box must have x2 > x1 and y2 > y1, got {box}.")

    pad_x = int(round((x2 - x1) * margin))
    pad_y = int(round((y2 - y1) * margin))
    return (
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(image_width - 1, x2 + pad_x),
        min(image_height - 1, y2 + pad_y),
    )


def _odd_kernel(size: int) -> int:
    """Return an odd kernel size of at least 3."""
    kernel = max(3, int(size))
    return kernel if kernel % 2 == 1 else kernel + 1


def solid_mask(image: np.ndarray, box: Box, colour: tuple[int, int, int]) -> None:
    """Fill ``box`` in ``image`` with an opaque colour. Changes the array in place."""
    x1, y1, x2, y2 = box
    image[y1 : y2 + 1, x1 : x2 + 1] = colour


def gaussian_blur_mask(image: np.ndarray, box: Box, strength: int) -> None:
    """Blur ``box`` in ``image`` with a strong Gaussian kernel. Changes it in place."""
    x1, y1, x2, y2 = box
    region = image[y1 : y2 + 1, x1 : x2 + 1]
    if region.size == 0:
        return

    kernel = _odd_kernel(strength)
    # sigma = 0 lets OpenCV derive sigma from the kernel size, which is strong.
    blurred = cv2.GaussianBlur(region, (kernel, kernel), 0)
    image[y1 : y2 + 1, x1 : x2 + 1] = blurred


def mask_region(image: np.ndarray, box: Box, settings: MaskingSettings) -> np.ndarray:
    """Return a copy of ``image`` with one region masked."""
    masked = image.copy()
    if settings.method is MaskingMethod.SOLID:
        solid_mask(masked, box, settings.mask_colour)
    else:
        gaussian_blur_mask(masked, box, settings.blur_strength)
    return masked


def face_boxes(
    faces: Iterable[object],
    settings: MaskingSettings,
    image_width: int,
    image_height: int,
) -> list[Box]:
    """Expanded, clipped boxes for face records or plain box tuples.

    Accepts ``FaceDetection`` objects or ``(x1, y1, x2, y2)`` tuples.
    """
    boxes: list[Box] = []
    for face in faces:
        if hasattr(face, "bounding_box"):
            box = tuple(getattr(face, "bounding_box"))
        else:
            box = tuple(face)  # type: ignore[arg-type]
        if len(box) != 4:
            raise ValueError(f"Expected a 4-value box, got {box}.")
        boxes.append(expand_box(box, settings.box_margin, image_width, image_height))
    return boxes


def mask_faces(
    image: np.ndarray,
    faces: Sequence[object],
    settings: MaskingSettings,
) -> np.ndarray:
    """Return a masked copy of ``image`` with every face box covered.

    The input array is not changed. With no faces the copy is returned unchanged.

    Raises:
        ValueError: the image is empty or a face box is invalid.
    """
    if image is None or image.size == 0:
        raise ValueError("Cannot mask an empty image.")
    height, width = image.shape[:2]
    masked = image.copy()

    for box in face_boxes(faces, settings, width, height):
        if settings.method is MaskingMethod.SOLID:
            solid_mask(masked, box, settings.mask_colour)
        else:
            gaussian_blur_mask(masked, box, settings.blur_strength)

    if faces:
        LOGGER.debug("Masked %d face region(s) with %s.", len(faces), settings.method_name)
    return masked


def describe_settings(settings: MaskingSettings) -> str:
    """Short human-readable description, used in logs and reports."""
    if settings.method is MaskingMethod.SOLID:
        return f"solid mask, colour BGR {settings.mask_colour}"
    return f"gaussian blur, kernel {_odd_kernel(settings.blur_strength)}"
