"""Unit tests for face masking (EdgeVeil Module 2).

These tests build their own pixels, so they need no model and no image files.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

AI_ENGINE_DIR = Path(__file__).resolve().parents[1]
if str(AI_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_ENGINE_DIR))

from privacy.face_detector import FaceDetection  # noqa: E402
from privacy.face_masking import (  # noqa: E402
    MaskingMethod,
    MaskingSettings,
    expand_box,
    mask_faces,
    parse_masking_method,
)


@pytest.fixture()
def photo() -> np.ndarray:
    """A 200x200 image with structure, so blur and solid mask are visible."""
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    image[:] = (40, 120, 200)
    image[50:120, 40:100] = (255, 255, 255)
    for y in range(55, 120, 12):
        image[y : y + 4, 40:100] = (0, 0, 128)
    return image


FACE = FaceDetection(0.9, 40, 50, 100, 120)


def test_solid_mask_covers_the_face_region(photo: np.ndarray) -> None:
    settings = MaskingSettings(method=MaskingMethod.SOLID, mask_colour=(0, 0, 0), box_margin=0.0)
    masked = mask_faces(photo, [FACE], settings)

    assert np.all(masked[50:120, 40:100] == 0)
    assert masked.shape == photo.shape
    assert masked.dtype == photo.dtype


def test_solid_mask_leaves_the_rest_of_the_image_alone(photo: np.ndarray) -> None:
    settings = MaskingSettings(method=MaskingMethod.SOLID, mask_colour=(0, 0, 0), box_margin=0.0)
    masked = mask_faces(photo, [FACE], settings)

    assert np.array_equal(masked[:50], photo[:50])
    assert np.array_equal(masked[121:], photo[121:])
    assert np.array_equal(masked[:, :40], photo[:, :40])


def test_solid_mask_uses_the_configured_colour(photo: np.ndarray) -> None:
    settings = MaskingSettings(method=MaskingMethod.SOLID, mask_colour=(0, 255, 0), box_margin=0.0)
    masked = mask_faces(photo, [FACE], settings)
    assert np.all(masked[60:110, 50:90] == (0, 255, 0))


def test_blur_mask_changes_the_face_region(photo: np.ndarray) -> None:
    settings = MaskingSettings(method=MaskingMethod.BLUR, blur_strength=51, box_margin=0.0)
    masked = mask_faces(photo, [FACE], settings)

    difference = np.abs(masked[50:120, 40:100].astype(int) - photo[50:120, 40:100].astype(int))
    assert difference.mean() > 5
    assert masked.shape == photo.shape


def test_blur_mask_leaves_the_rest_of_the_image_alone(photo: np.ndarray) -> None:
    settings = MaskingSettings(method=MaskingMethod.BLUR, blur_strength=51, box_margin=0.0)
    masked = mask_faces(photo, [FACE], settings)
    assert np.array_equal(masked[:50], photo[:50])


def test_masking_does_not_change_the_input_image(photo: np.ndarray) -> None:
    original = photo.copy()
    mask_faces(photo, [FACE], MaskingSettings(method=MaskingMethod.SOLID))
    assert np.array_equal(photo, original)


def test_image_without_faces_is_returned_unchanged(photo: np.ndarray) -> None:
    masked = mask_faces(photo, [], MaskingSettings())
    assert np.array_equal(masked, photo)
    assert masked is not photo


def test_many_faces_are_all_masked(photo: np.ndarray) -> None:
    faces = [
        FaceDetection(0.9, 10, 10, 40, 40),
        FaceDetection(0.8, 100, 100, 150, 160),
        FaceDetection(0.7, 160, 20, 190, 60),
    ]
    settings = MaskingSettings(method=MaskingMethod.SOLID, box_margin=0.0)
    masked = mask_faces(photo, faces, settings)

    for face in faces:
        x1, y1, x2, y2 = face.bounding_box
        assert np.all(masked[y1:y2, x1:x2] == 0)


def test_box_margin_grows_the_region() -> None:
    assert expand_box((50, 50, 100, 100), 0.2, 200, 200) == (40, 40, 110, 110)


def test_box_margin_is_clipped_to_the_image() -> None:
    assert expand_box((0, 0, 20, 20), 0.5, 200, 200) == (0, 0, 30, 30)
    assert expand_box((180, 180, 200, 200), 0.5, 200, 200) == (170, 170, 199, 199)


def test_expand_box_rejects_a_bad_box() -> None:
    with pytest.raises(ValueError):
        expand_box((10, 10, 10, 40), 0.1, 100, 100)


def test_plain_box_tuples_are_accepted(photo: np.ndarray) -> None:
    settings = MaskingSettings(method=MaskingMethod.SOLID, box_margin=0.0)
    masked = mask_faces(photo, [(40, 50, 100, 120)], settings)
    assert np.all(masked[60:110, 50:90] == 0)


def test_unknown_masking_method_raises() -> None:
    with pytest.raises(ValueError, match="Unknown masking method"):
        parse_masking_method("pixelate")
    assert parse_masking_method("BLUR") is MaskingMethod.BLUR


def test_mask_colour_validation() -> None:
    with pytest.raises(ValueError):
        MaskingSettings(mask_colour=(0, 0))
    with pytest.raises(ValueError):
        MaskingSettings(mask_colour=(-1, 0, 0))


def test_empty_image_raises() -> None:
    with pytest.raises(ValueError):
        mask_faces(np.zeros((0, 0, 3), dtype=np.uint8), [], MaskingSettings())


def test_settings_from_config() -> None:
    from config import PrivacyConfig

    settings = MaskingSettings.from_config(
        PrivacyConfig(masking_method="blur", blur_strength=31, mask_colour=(1, 2, 3))
    )
    assert settings.method is MaskingMethod.BLUR
    assert settings.blur_strength == 31
    assert settings.to_dict()["mask_colour"] == [1, 2, 3]
