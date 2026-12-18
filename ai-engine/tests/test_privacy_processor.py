"""Unit tests for the privacy processing pipeline (EdgeVeil Module 2).

The pipeline tests use a fake face backend, so they need no model download. They
still write real images and a real MP4 video, so output validity is checked on
real files.

Run from ``ai-engine``::

    python -m pytest tests -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

AI_ENGINE_DIR = Path(__file__).resolve().parents[1]
if str(AI_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_ENGINE_DIR))

from config import PrivacyConfig  # noqa: E402
from detection.detection_utils import InputFileError, UnsupportedInputError  # noqa: E402
from privacy.face_detector import FaceDetector, FaceDetectorBackend, RawFace  # noqa: E402
from privacy.face_masking import MaskingMethod, MaskingSettings  # noqa: E402
from privacy.privacy_processor import PrivacyProcessor  # noqa: E402
from privacy.privacy_verification import verify_masked_image  # noqa: E402

FACE_BOX = (40.0, 50.0, 100.0, 120.0)


class FakeFaceBackend(FaceDetectorBackend):
    """Returns fixed boxes on detection calls and ``residual`` boxes on checks."""

    def __init__(self, residual: list[tuple[float, float, float, float]] | None = None) -> None:
        self.residual = residual or []
        self.calls = 0

    @property
    def name(self) -> str:
        return "fake/face-model"

    def detect(self, image: np.ndarray, config: PrivacyConfig) -> list[RawFace]:
        self.calls += 1
        boxes = [FACE_BOX] if self.calls % 2 == 1 else self.residual
        return [RawFace(0.9, *box) for box in boxes]


def make_processor(tmp_path: Path, backend: FakeFaceBackend | None = None, **overrides) -> PrivacyProcessor:
    config = PrivacyConfig(output_dir=tmp_path / "output", **overrides)
    return PrivacyProcessor(config, face_detector=FaceDetector(config, backend=backend or FakeFaceBackend()))


@pytest.fixture()
def image_path(tmp_path: Path) -> Path:
    path = tmp_path / "door.png"
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    image[:] = (40, 120, 200)
    image[50:120, 40:100] = (255, 255, 255)
    # Stripes inside the face box, so a blur is visible in the result.
    for y in range(55, 120, 12):
        image[y : y + 4, 40:100] = (0, 0, 255)
    cv2.imwrite(str(path), image)
    return path


@pytest.fixture()
def video_path(tmp_path: Path) -> Path:
    path = tmp_path / "porch.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    if not writer.isOpened():
        pytest.skip("OpenCV cannot write mp4 in this environment.")
    for index in range(5):
        frame = np.full((120, 160, 3), 30 + index * 20, dtype=np.uint8)
        frame[10:60, 20:80] = (250, 250, 250)
        writer.write(frame)
    writer.release()
    assert path.exists() and path.stat().st_size > 0
    return path


# --------------------------------------------------------------------------- #
# Image processing
# --------------------------------------------------------------------------- #
def test_process_image_masks_and_saves(tmp_path: Path, image_path: Path) -> None:
    original_bytes = image_path.read_bytes()
    result = make_processor(tmp_path).process_image(image_path)

    assert result.faces_detected == 1
    assert result.masking_method == "solid"
    assert result.privacy_status == "verified"
    assert result.image_width == 200 and result.image_height == 200
    assert result.masked_image_path is not None and result.masked_image_path.exists()
    assert result.masked_image_path.name == "door_masked.png"
    assert result.json_path is not None and result.json_path.exists()

    # The raw input file must not be changed or replaced.
    assert image_path.read_bytes() == original_bytes

    masked = cv2.imread(str(result.masked_image_path))
    assert masked.shape == (200, 200, 3)
    # The box was grown by 15 %, so check the centre of the face.
    assert np.all(masked[70:100, 55:85] == 0)


def test_process_image_writes_a_complete_report(tmp_path: Path, image_path: Path) -> None:
    result = make_processor(tmp_path).process_image(image_path)
    payload = json.loads(result.json_path.read_text(encoding="utf-8"))

    assert payload["image_path"].endswith("door.png")
    assert payload["masked_image_path"].endswith("door_masked.png")
    assert payload["faces_detected"] == 1
    assert payload["masking_method"] == "solid"
    assert payload["processing_time_ms"] >= 0
    assert payload["privacy_status"] == "verified"
    assert payload["raw_image_saved"] is False
    assert payload["verification"]["regions_masked"] == 1
    assert payload["verification"]["residual_faces"] == 0
    assert payload["faces"][0]["bounding_box"] == {"x1": 40, "y1": 50, "x2": 100, "y2": 120}
    assert "embedding" not in payload["faces"][0]


def test_only_masked_files_are_saved(tmp_path: Path, image_path: Path) -> None:
    result = make_processor(tmp_path).process_image(image_path)
    files = [path.name for path in result.masked_image_path.parent.iterdir()]
    assert files == ["door_masked.png"]
    assert all("masked" in name for name in files)
    assert not any(name == image_path.name for name in files)


def test_process_image_without_faces(tmp_path: Path) -> None:
    path = tmp_path / "empty_porch.png"
    cv2.imwrite(str(path), np.full((120, 160, 3), 90, dtype=np.uint8))

    class NoFaceBackend(FakeFaceBackend):
        def detect(self, image: np.ndarray, config: PrivacyConfig) -> list[RawFace]:
            self.calls += 1
            return []

    result = make_processor(tmp_path, backend=NoFaceBackend()).process_image(path)
    assert result.faces_detected == 0
    assert result.privacy_status == "no_faces_detected"
    assert result.masked_image_path is not None and result.masked_image_path.exists()

    masked = cv2.imread(str(result.masked_image_path))
    assert np.array_equal(masked, cv2.imread(str(path)))


def test_process_image_with_blur(tmp_path: Path, image_path: Path) -> None:
    result = make_processor(tmp_path, masking_method="blur", blur_strength=31).process_image(image_path)

    assert result.masking_method == "blur"
    assert result.privacy_status == "verified"
    masked = cv2.imread(str(result.masked_image_path))
    assert not np.array_equal(masked[60:110, 50:90], np.full((50, 40, 3), 255, dtype=np.uint8))


def test_process_image_custom_output_path(tmp_path: Path, image_path: Path) -> None:
    target = tmp_path / "custom" / "masked.png"
    result = make_processor(tmp_path).process_image(image_path, output_path=target)
    assert result.masked_image_path == target.resolve()
    assert target.exists()


def test_process_image_without_saving(tmp_path: Path, image_path: Path) -> None:
    result = make_processor(tmp_path).process_image(image_path, save=False)
    assert result.masked_image_path is None
    assert result.json_path is None
    assert not (tmp_path / "output").exists()


def test_process_image_missing_file(tmp_path: Path) -> None:
    with pytest.raises(InputFileError, match="not found"):
        make_processor(tmp_path).process_image("input/devices/missing.jpg")


def test_process_image_unsupported_type(tmp_path: Path) -> None:
    path = tmp_path / "note.gif"
    path.write_bytes(b"GIF89a")
    with pytest.raises(UnsupportedInputError):
        make_processor(tmp_path).process_image(path)


def test_process_image_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.jpg"
    path.touch()
    with pytest.raises(InputFileError, match="empty"):
        make_processor(tmp_path).process_image(path)


# --------------------------------------------------------------------------- #
# Video processing
# --------------------------------------------------------------------------- #
def test_process_video_saves_masked_video(tmp_path: Path, video_path: Path) -> None:
    result = make_processor(tmp_path).process_video(video_path)

    assert result.frames_processed == 5
    assert result.total_frames == 5
    assert result.faces_detected == 5
    assert result.frames_with_faces == 5
    assert result.privacy_status == "verified"
    assert result.masked_video_path is not None and result.masked_video_path.exists()
    assert result.masked_video_path.name == "porch_masked.mp4"
    assert result.masked_video_path.stat().st_size > 0
    assert result.average_frame_time_ms >= 0
    assert result.verification is not None
    assert result.verification.frames_checked == 5
    assert result.verification.frames_verified == 5

    capture = cv2.VideoCapture(str(result.masked_video_path))
    ok, frame = capture.read()
    capture.release()
    assert ok and frame.shape == (120, 160, 3)

    payload = json.loads(result.json_path.read_text(encoding="utf-8"))
    assert payload["type"] == "video"
    assert payload["faces_detected"] == 5
    assert payload["raw_video_saved"] is False
    assert payload["verification"]["privacy_status"] == "verified"


def test_process_video_missing_file(tmp_path: Path) -> None:
    with pytest.raises(InputFileError):
        make_processor(tmp_path).process_video("input/devices/missing.mp4")


def test_process_video_rejects_unreadable_file(tmp_path: Path) -> None:
    path = tmp_path / "broken.mp4"
    path.write_bytes(b"not a video")
    with pytest.raises(Exception):
        make_processor(tmp_path).process_video(path)


# --------------------------------------------------------------------------- #
# Privacy verification
# --------------------------------------------------------------------------- #
def test_verification_fails_when_region_is_unchanged() -> None:
    image = np.full((120, 120, 3), 200, dtype=np.uint8)
    settings = MaskingSettings(method=MaskingMethod.SOLID, box_margin=0.0)
    result = verify_masked_image(image, image.copy(), [(40, 40, 80, 80)], settings)

    assert result.regions_checked == 1
    assert result.regions_masked == 0
    assert result.privacy_status == "failed"
    assert result.is_verified is False
    assert result.all_regions_masked is False


def test_verification_records_size_method_and_face_count() -> None:
    image = np.full((120, 160, 3), 200, dtype=np.uint8)
    masked = image.copy()
    masked[40:80, 40:80] = 0
    settings = MaskingSettings(method=MaskingMethod.SOLID, box_margin=0.0)
    result = verify_masked_image(image, masked, [(40, 40, 80, 80)], settings)

    payload = result.to_dict()
    assert payload["privacy_status"] == "verified"
    assert payload["masking_method"] == "solid"
    assert payload["image_width"] == 160 and payload["image_height"] == 120
    assert payload["faces_detected"] == 1
    assert payload["regions_masked"] == 1


def test_verification_flags_a_still_detectable_face(tmp_path: Path) -> None:
    config = PrivacyConfig(output_dir=tmp_path / "output")
    detector = FaceDetector(config, backend=FakeFaceBackend(residual=[FACE_BOX]))
    detector.backend.calls = 1  # make the next call return the residual face
    image = np.full((200, 200, 3), 180, dtype=np.uint8)
    masked = image.copy()
    masked[45:125, 35:105] = 0
    settings = MaskingSettings(method=MaskingMethod.SOLID, box_margin=0.0)

    result = verify_masked_image(image, masked, [FACE_BOX], settings, detector=detector)

    assert result.residual_faces == 1
    assert result.privacy_status == "needs_review"
    assert result.is_verified is False


def test_verification_rejects_size_mismatch() -> None:
    settings = MaskingSettings()
    with pytest.raises(ValueError, match="sizes differ"):
        verify_masked_image(
            np.zeros((100, 100, 3), np.uint8), np.zeros((100, 80, 3), np.uint8), [], settings
        )


def test_verification_without_faces_reports_no_faces() -> None:
    image = np.full((50, 50, 3), 10, dtype=np.uint8)
    result = verify_masked_image(image, image.copy(), [], MaskingSettings())
    assert result.privacy_status == "no_faces_detected"
    assert result.regions_checked == 0
