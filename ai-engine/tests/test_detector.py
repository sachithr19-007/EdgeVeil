"""Unit tests for EdgeVeil Module 1.

Run from the ``ai-engine`` folder::

    python -m pytest tests -q

The tests use a fake backend, so they do not download a model and do not need
the ultralytics package. They do need OpenCV and numpy.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

AI_ENGINE_DIR = Path(__file__).resolve().parents[1]
if str(AI_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_ENGINE_DIR))

from config import DetectionConfig  # noqa: E402
from detection import (  # noqa: E402
    Detection,
    Detector,
    EdgeVeilError,
    InputFileError,
    RawDetection,
    UnsupportedInputError,
    available_backends,
    count_by_class,
    register_backend,
)
from detection.detection_utils import frame_timestamp, iso_timestamp, utc_now  # noqa: E402
from detection.detector import YOLOBackend, raw_to_detections  # noqa: E402


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
class FakeBackend:
    """Backend that returns fixed detections. No model, no network."""

    def __init__(self, detections: list[RawDetection] | None = None) -> None:
        self.detections = detections or []
        self.calls = 0
        self.closed = False

    @property
    def name(self) -> str:
        return "fake/test-model"

    @property
    def class_names(self) -> dict[int, str]:
        return {0: "person", 1: "backpack"}

    def warm_up(self, config: DetectionConfig) -> None:
        return None

    def predict(self, image: np.ndarray, config: DetectionConfig) -> list[RawDetection]:
        self.calls += 1
        return list(self.detections)

    def close(self) -> None:
        self.closed = True


@pytest.fixture()
def config(tmp_path: Path) -> DetectionConfig:
    return DetectionConfig(output_dir=tmp_path / "output")


@pytest.fixture()
def image_path(tmp_path: Path) -> Path:
    path = tmp_path / "door.png"
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.imwrite(str(path), image)
    return path


@pytest.fixture()
def video_path(tmp_path: Path) -> Path:
    path = tmp_path / "porch.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    if not writer.isOpened():
        pytest.skip("OpenCV cannot write mp4 in this environment.")
    for index in range(5):
        frame = np.full((120, 160, 3), index * 40, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    assert path.exists() and path.stat().st_size > 0
    return path


# --------------------------------------------------------------------------- #
# Detection record and helpers
# --------------------------------------------------------------------------- #
def test_detection_to_dict_has_required_fields() -> None:
    det = Detection("person", 0.8123, 10, 20, 60, 120, frame_number=3, timestamp=iso_timestamp())
    payload = det.to_dict()

    assert payload["object_class"] == "person"
    assert payload["confidence"] == 0.8123
    assert payload["bounding_box"] == {"x1": 10, "y1": 20, "x2": 60, "y2": 120}
    assert payload["frame_number"] == 3
    assert payload["timestamp"].endswith("+00:00")


def test_detection_rejects_bad_values() -> None:
    with pytest.raises(ValueError):
        Detection("person", 1.5, 0, 0, 10, 10)
    with pytest.raises(ValueError):
        Detection("person", 0.5, 10, 10, 10, 20)
    with pytest.raises(ValueError):
        Detection("", 0.5, 0, 0, 10, 10)


def test_raw_to_detections_clips_and_drops_empty_boxes() -> None:
    raw = [
        RawDetection("person", 0.9, -5.0, 10.0, 400.0, 200.0),
        RawDetection("person", 0.9, 50.0, 60.0, 50.0, 60.0),
    ]
    detections = raw_to_detections(raw, 320, 240, iso_timestamp())

    assert len(detections) == 1
    assert detections[0].bounding_box == (0, 10, 319, 200)


def test_count_by_class() -> None:
    detections = [
        Detection("person", 0.9, 0, 0, 10, 10),
        Detection("person", 0.8, 0, 0, 10, 10),
        Detection("backpack", 0.7, 0, 0, 10, 10),
    ]
    assert count_by_class(detections) == {"backpack": 1, "person": 2}


def test_frame_timestamp_uses_fps() -> None:
    start = utc_now()
    first = frame_timestamp(start, 0, 10.0)
    second = frame_timestamp(start, 5, 10.0)
    assert first != second
    assert second > first


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def test_config_rejects_bad_thresholds() -> None:
    with pytest.raises(ValueError):
        DetectionConfig(confidence_threshold=0.0)
    with pytest.raises(ValueError):
        DetectionConfig(confidence_threshold=1.5)
    with pytest.raises(ValueError):
        DetectionConfig(video_frame_stride=0)


def test_config_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("EDGEVEIL_CONFIDENCE", "0.6")
    monkeypatch.setenv("EDGEVEIL_MODEL_PATH", str(tmp_path / "custom.pt"))
    config = DetectionConfig.from_env()

    assert config.confidence_threshold == 0.6
    assert config.model_path == tmp_path / "custom.pt"


def test_package_detection_is_enabled_by_default() -> None:
    config = DetectionConfig()
    assert config.package_detection_enabled is True
    assert config.package_class_names == ("package",)
    assert config.package_model_path.name == "package_best.pt"


# --------------------------------------------------------------------------- #
# Image detection
# --------------------------------------------------------------------------- #
def test_detect_image_saves_outputs(config: DetectionConfig, image_path: Path) -> None:
    backend = FakeBackend([RawDetection("person", 0.85, 10, 20, 100, 200)])
    detector = Detector(config, backend=backend)

    result = detector.detect_image(image_path)

    assert result.detection_count == 1
    assert result.detections[0].object_class == "person"
    assert result.detections[0].frame_number is None
    assert result.inference_time_ms >= 0
    assert result.output_path is not None and result.output_path.exists()
    assert result.json_path is not None and result.json_path.exists()

    payload = json.loads(result.json_path.read_text(encoding="utf-8"))
    assert payload["detection_count"] == 1
    assert payload["detections"][0]["bounding_box"] == {"x1": 10, "y1": 20, "x2": 100, "y2": 200}


def test_detect_image_handles_empty_detections(config: DetectionConfig, image_path: Path) -> None:
    detector = Detector(config, backend=FakeBackend([]))

    result = detector.detect_image(image_path)

    assert result.detection_count == 0
    assert result.detections == []
    assert result.output_path is not None and result.output_path.exists()
    payload = json.loads(result.json_path.read_text(encoding="utf-8"))
    assert payload["detections"] == []
    assert payload["class_counts"] == {}


def test_detect_image_without_saving(config: DetectionConfig, image_path: Path) -> None:
    result = Detector(config, backend=FakeBackend()).detect_image(image_path, save=False)
    assert result.output_path is None
    assert result.json_path is None


def test_detect_image_missing_file(config: DetectionConfig) -> None:
    detector = Detector(config, backend=FakeBackend())
    with pytest.raises(InputFileError, match="not found"):
        detector.detect_image("input/definitely_missing.jpg")
    with pytest.raises(FileNotFoundError):
        detector.detect_image("input/definitely_missing.jpg")


def test_detect_image_unsupported_type(config: DetectionConfig, tmp_path: Path) -> None:
    path = tmp_path / "note.gif"
    path.write_bytes(b"GIF89a")
    with pytest.raises(UnsupportedInputError):
        Detector(config, backend=FakeBackend()).detect_image(path)


def test_detect_image_empty_file(config: DetectionConfig, tmp_path: Path) -> None:
    path = tmp_path / "empty.jpg"
    path.touch()
    with pytest.raises(InputFileError, match="empty"):
        Detector(config, backend=FakeBackend()).detect_image(path)


# --------------------------------------------------------------------------- #
# Video detection
# --------------------------------------------------------------------------- #
def test_detect_video_processes_frames(config: DetectionConfig, video_path: Path) -> None:
    backend = FakeBackend([RawDetection("person", 0.75, 20, 10, 80, 110)])
    detector = Detector(config, backend=backend)

    result = detector.detect_video(video_path)

    assert result.processed_frames > 0
    assert result.detections
    assert all(det.frame_number is not None for det in result.detections)
    assert result.detections[0].frame_number == 0
    assert result.average_inference_time_ms >= 0
    assert result.output_path is not None and result.output_path.exists()
    assert result.output_path.stat().st_size > 0
    assert result.json_path is not None and result.json_path.exists()

    payload = json.loads(result.json_path.read_text(encoding="utf-8"))
    assert payload["type"] == "video"
    assert payload["detections"][0]["frame_number"] == 0


def test_detect_video_frame_stride(config: DetectionConfig, video_path: Path) -> None:
    backend = FakeBackend([])
    result = Detector(config, backend=backend).detect_video(video_path, frame_stride=2)

    assert backend.calls == result.processed_frames
    assert result.processed_frames < result.total_frames
    assert result.detection_count == 0


def test_detect_video_missing_file(config: DetectionConfig) -> None:
    with pytest.raises(InputFileError):
        Detector(config, backend=FakeBackend()).detect_video("input/missing.mp4")


def test_detect_video_unsupported_type(config: DetectionConfig, tmp_path: Path) -> None:
    path = tmp_path / "clip.avi"
    path.write_bytes(b"RIFF")
    with pytest.raises(UnsupportedInputError):
        Detector(config, backend=FakeBackend()).detect_video(path)


def test_detect_video_unreadable_file(config: DetectionConfig, tmp_path: Path) -> None:
    path = tmp_path / "broken.mp4"
    path.write_bytes(b"not a video")
    with pytest.raises(EdgeVeilError):
        Detector(config, backend=FakeBackend()).detect_video(path)


# --------------------------------------------------------------------------- #
# Backend registry and facade
# --------------------------------------------------------------------------- #
def test_register_custom_backend(config: DetectionConfig) -> None:
    register_backend("fake_test", lambda _config: FakeBackend([]), overwrite=True)

    assert "fake_test" in available_backends()
    detector = Detector(config, backend_name="fake_test")
    assert detector.model_name == "fake/test-model"

    with pytest.raises(ValueError, match="already registered"):
        register_backend("fake_test", lambda _config: FakeBackend([]))


def test_unknown_backend_raises(config: DetectionConfig) -> None:
    with pytest.raises(ValueError, match="Unknown backend"):
        Detector(config, backend_name="does_not_exist")


def test_detector_close_closes_backend(config: DetectionConfig) -> None:
    backend = FakeBackend([])
    Detector(config, backend=backend).close()
    assert backend.closed is True


def test_yolo_backend_name_is_model_file() -> None:
    backend = YOLOBackend("models/yolo11n.pt")
    assert backend.name == "ultralytics/yolo11n.pt"
    assert backend.class_names == {}


def test_detector_uses_config_snapshot(config: DetectionConfig) -> None:
    detector = Detector(config, backend=FakeBackend([]))
    assert detector.config is config
    assert replace(config, confidence_threshold=0.5).confidence_threshold == 0.5
