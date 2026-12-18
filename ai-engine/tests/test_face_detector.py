"""Unit tests for face detection (EdgeVeil Module 2).

Run from ``ai-engine``::

    python -m pytest tests -q

Most tests use a fake backend and need no model download. The last tests use the
real YuNet model and the real images in ``input/faces/``; they are skipped when
those files are missing. Create them with ``tests/create_face_fixtures.py``
(see the README section "Manual face tests").
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

AI_ENGINE_DIR = Path(__file__).resolve().parents[1]
if str(AI_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_ENGINE_DIR))

from config import DEFAULT_FACE_MODEL_PATH, PrivacyConfig  # noqa: E402
from detection.detection_utils import InputFileError, ModelLoadError, UnsupportedInputError  # noqa: E402
from privacy.face_detector import (  # noqa: E402
    FaceDetection,
    FaceDetector,
    FaceDetectorBackend,
    RawFace,
    YuNetBackend,
    raw_to_faces,
)

FIXTURE_DIR = AI_ENGINE_DIR / "input" / "faces"
SINGLE_FACE_IMAGE = FIXTURE_DIR / "face_single.jpg"
PAIR_FACE_IMAGE = FIXTURE_DIR / "faces_pair.jpg"
NO_FACE_IMAGE = FIXTURE_DIR / "faces_none.jpg"


class FakeFaceBackend(FaceDetectorBackend):
    """Returns fixed face boxes. Odd calls return faces, even calls return none."""

    def __init__(self, boxes: list[tuple[float, float, float, float]], score: float = 0.9) -> None:
        self.boxes = boxes
        self.score = score
        self.calls = 0
        self.closed = False

    @property
    def name(self) -> str:
        return "fake/face-model"

    def detect(self, image: np.ndarray, config: PrivacyConfig) -> list[RawFace]:
        self.calls += 1
        return [RawFace(self.score, *box) for box in self.boxes]

    def close(self) -> None:
        self.closed = True


@pytest.fixture()
def config(tmp_path: Path) -> PrivacyConfig:
    return PrivacyConfig(output_dir=tmp_path / "output")


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
def test_face_detection_to_dict_has_no_identity_data() -> None:
    face = FaceDetection(0.91234, 10, 20, 60, 90, frame_number=4)
    payload = face.to_dict()

    assert payload["confidence"] == 0.9123
    assert payload["bounding_box"] == {"x1": 10, "y1": 20, "x2": 60, "y2": 90}
    assert payload["frame_number"] == 4
    assert set(payload) == {"confidence", "bounding_box", "frame_number", "timestamp"}


def test_face_detection_rejects_bad_values() -> None:
    with pytest.raises(ValueError):
        FaceDetection(1.4, 0, 0, 10, 10)
    with pytest.raises(ValueError):
        FaceDetection(0.5, 10, 10, 10, 20)


def test_raw_faces_are_clipped_to_the_image() -> None:
    raw = [
        RawFace(0.9, -8.0, 5.0, 40.0, 50.0),
        RawFace(0.9, 70.0, 80.0, 70.0, 80.0),
        RawFace(0.95, 30.0, 30.0, 120.0, 140.0),
    ]
    faces = raw_to_faces(raw, 100, 100, "2026-12-14T10:00:00.000+00:00")

    assert len(faces) == 2
    assert faces[0].bounding_box == (0, 5, 40, 50)
    assert faces[1].bounding_box == (30, 30, 99, 99)


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def test_privacy_config_defaults_are_secure() -> None:
    config = PrivacyConfig()
    assert config.masking_method == "solid"
    assert config.face_model_path == DEFAULT_FACE_MODEL_PATH
    assert config.verify_residual_faces is True


def test_privacy_config_rejects_bad_values() -> None:
    with pytest.raises(ValueError):
        PrivacyConfig(confidence_threshold=0.0)
    with pytest.raises(ValueError):
        PrivacyConfig(masking_method="pixelate")
    with pytest.raises(ValueError):
        PrivacyConfig(blur_strength=2)
    with pytest.raises(ValueError):
        PrivacyConfig(box_margin=1.5)
    with pytest.raises(ValueError):
        PrivacyConfig(mask_colour=(0, 0, 300))


def test_privacy_config_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("EDGEVEIL_FACE_CONFIDENCE", "0.75")
    monkeypatch.setenv("EDGEVEIL_FACE_MASKING", "BLUR")
    monkeypatch.setenv("EDGEVEIL_FACE_BLUR", "77")
    monkeypatch.setenv("EDGEVEIL_FACE_COLOUR", "10, 20, 30")
    monkeypatch.setenv("EDGEVEIL_FACE_MODEL_PATH", str(tmp_path / "face.onnx"))
    config = PrivacyConfig.from_env()

    assert config.confidence_threshold == 0.75
    assert config.masking_method == "blur"
    assert config.blur_strength == 77
    assert config.mask_colour == (10, 20, 30)
    assert config.face_model_path == tmp_path / "face.onnx"


# --------------------------------------------------------------------------- #
# Detector facade
# --------------------------------------------------------------------------- #
def test_detector_returns_clipped_faces(config: PrivacyConfig) -> None:
    backend = FakeFaceBackend([(-10.0, 4.0, 50.0, 60.0)])
    detector = FaceDetector(config, backend=backend)

    faces = detector.detect(np.zeros((100, 120, 3), dtype=np.uint8))

    assert len(faces) == 1
    assert faces[0].bounding_box == (0, 4, 50, 60)
    assert backend.calls == 1


def test_detector_returns_empty_list_for_no_faces(config: PrivacyConfig) -> None:
    detector = FaceDetector(config, backend=FakeFaceBackend([]))
    assert detector.detect(np.zeros((64, 64, 3), dtype=np.uint8)) == []


def test_detector_rejects_empty_array(config: PrivacyConfig) -> None:
    detector = FaceDetector(config, backend=FakeFaceBackend([]))
    with pytest.raises(InputFileError):
        detector.detect(np.zeros((0, 0, 3), dtype=np.uint8))


def test_detector_missing_file(config: PrivacyConfig) -> None:
    detector = FaceDetector(config, backend=FakeFaceBackend([]))
    with pytest.raises(InputFileError, match="not found"):
        detector.detect_image_file("input/faces/definitely_missing.jpg")


def test_detector_unsupported_file(config: PrivacyConfig, tmp_path: Path) -> None:
    path = tmp_path / "note.gif"
    path.write_bytes(b"GIF89a")
    detector = FaceDetector(config, backend=FakeFaceBackend([]))
    with pytest.raises(UnsupportedInputError):
        detector.detect_image_file(path)


def test_detector_reports_model_name(config: PrivacyConfig) -> None:
    assert FaceDetector(config, backend=FakeFaceBackend([])).model_name == "fake/face-model"


def test_invalid_model_file_raises_clear_error(tmp_path: Path) -> None:
    """A file that is big enough but not a real ONNX model must fail clearly."""
    bad_model = tmp_path / "broken.onnx"
    bad_model.write_bytes(b"\0" * 60_000)

    detector = FaceDetector(PrivacyConfig(face_model_path=bad_model), backend=YuNetBackend(bad_model))
    with pytest.raises(ModelLoadError, match="Could not load the YuNet face model"):
        detector.detect(np.zeros((64, 64, 3), dtype=np.uint8))


# --------------------------------------------------------------------------- #
# Real YuNet tests (skipped when the model or images are missing)
# --------------------------------------------------------------------------- #
needs_model = pytest.mark.skipif(
    not DEFAULT_FACE_MODEL_PATH.is_file(),
    reason="YuNet model not downloaded. Run: python -c \"from privacy import ensure_face_model; ensure_face_model('models/face_detection_yunet_2023mar.onnx')\"",
)


@needs_model
@pytest.mark.skipif(not SINGLE_FACE_IMAGE.is_file(), reason="run tests/create_face_fixtures.py")
def test_real_model_finds_one_face() -> None:
    detector = FaceDetector(PrivacyConfig())
    faces = detector.detect_image_file(SINGLE_FACE_IMAGE)

    assert len(faces) >= 1
    assert all(face.confidence > 0.5 for face in faces)
    assert all(0 <= face.x1 < face.x2 < 10000 for face in faces)


@needs_model
@pytest.mark.skipif(not PAIR_FACE_IMAGE.is_file(), reason="run tests/create_face_fixtures.py")
def test_real_model_finds_multiple_faces() -> None:
    faces = FaceDetector(PrivacyConfig()).detect_image_file(PAIR_FACE_IMAGE)
    assert len(faces) >= 2


@needs_model
@pytest.mark.skipif(not NO_FACE_IMAGE.is_file(), reason="run tests/create_face_fixtures.py")
def test_real_model_handles_image_without_faces() -> None:
    assert FaceDetector(PrivacyConfig()).detect_image_file(NO_FACE_IMAGE) == []
