"""Tests for the dual-model (COCO + package) detection backend.

These tests use fake backends. They do not load YOLO weights and do not need
Ultralytics.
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

from config import DEFAULT_PACKAGE_MODEL_PATH, MODELS_DIR, DetectionConfig  # noqa: E402
from detection import (  # noqa: E402
    CombinedDetectionBackend,
    Detector,
    ModelLoadError,
    RawDetection,
    YOLOBackend,
    available_backends,
    create_detector,
)


class FakeBackend:
    """Backend returning fixed detections and recording calls."""

    def __init__(
        self,
        detections: list[RawDetection] | None = None,
        *,
        name: str = "fake/model",
        names: dict[int, str] | None = None,
        load_error: Exception | None = None,
    ) -> None:
        self.detections = detections or []
        self._name = name
        self._names = names or {0: "person"}
        self.load_error = load_error
        self.predict_calls: list[tuple[np.ndarray, DetectionConfig]] = []
        self.warm_up_calls = 0
        self.closed = False

    @property
    def name(self) -> str:
        return self._name

    @property
    def class_names(self) -> dict[int, str]:
        return dict(self._names)

    def warm_up(self, config: DetectionConfig) -> None:
        if self.load_error is not None:
            raise self.load_error
        self.warm_up_calls += 1

    def predict(self, image: np.ndarray, config: DetectionConfig) -> list[RawDetection]:
        if self.load_error is not None:
            raise self.load_error
        self.predict_calls.append((image, config))
        return list(self.detections)

    def close(self) -> None:
        self.closed = True


PERSON = RawDetection("person", 0.91, 10.0, 20.0, 80.0, 200.0)
PACKAGE = RawDetection("package", 0.83, 100.0, 120.0, 180.0, 190.0)


@pytest.fixture()
def config(tmp_path: Path) -> DetectionConfig:
    return DetectionConfig(output_dir=tmp_path / "output")


def make_combined(
    primary: FakeBackend | None = None,
    package: FakeBackend | None = None,
    tmp_path: Path | None = None,
) -> CombinedDetectionBackend:
    root = tmp_path or Path("/tmp")
    return CombinedDetectionBackend(
        root / "yolo11n.pt",
        root / "package_best.pt",
        primary_backend=primary or FakeBackend(),
        package_backend=package or FakeBackend(),
    )


# --------------------------------------------------------------------------- #
# Config and registration
# --------------------------------------------------------------------------- #
def test_package_model_path_and_class_defaults() -> None:
    config = DetectionConfig()
    assert DEFAULT_PACKAGE_MODEL_PATH == MODELS_DIR / "package_best.pt"
    assert config.package_model_path == MODELS_DIR / "package_best.pt"
    assert config.package_class_names == ("package",)


def test_package_model_path_env_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    custom = tmp_path / "custom_package.pt"
    monkeypatch.setenv("EDGEVEIL_PACKAGE_MODEL_PATH", str(custom))

    config = DetectionConfig.from_env()

    assert config.package_model_path == custom


def test_combined_backend_is_registered_and_is_default(config: DetectionConfig) -> None:
    assert "combined" in available_backends()
    assert "yolo" in available_backends()

    default_detector = Detector(config)
    assert isinstance(default_detector.backend, CombinedDetectionBackend)
    assert default_detector.model_name == "combined/yolo11n.pt+package_best.pt"

    factory_detector = create_detector(config)
    assert isinstance(factory_detector.backend, CombinedDetectionBackend)


def test_yolo_only_backend_can_be_selected_explicitly(config: DetectionConfig) -> None:
    detector = Detector(config, backend_name="yolo")
    assert isinstance(detector.backend, YOLOBackend)
    assert detector.model_name == "ultralytics/yolo11n.pt"

    factory_detector = create_detector(config, backend_name="yolo")
    assert isinstance(factory_detector.backend, YOLOBackend)


def test_models_load_lazily(config: DetectionConfig) -> None:
    detector = Detector(config)
    assert isinstance(detector.backend, CombinedDetectionBackend)
    primary = detector.backend.primary_backend
    package = detector.backend.package_backend
    assert isinstance(primary, YOLOBackend)
    assert isinstance(package, YOLOBackend)
    assert primary._model is None
    assert package._model is None


# --------------------------------------------------------------------------- #
# Combined prediction
# --------------------------------------------------------------------------- #
def test_combined_result_keeps_people_and_adds_package(config: DetectionConfig) -> None:
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    primary = FakeBackend([PERSON], name="fake/coco", names={0: "person", 2: "car"})
    package = FakeBackend([PACKAGE], name="fake/package", names={0: "package"})
    backend = make_combined(primary, package)

    result = backend.predict(image, config)

    assert [det.object_class for det in result] == ["person", "package"]
    assert result[0] == PERSON
    assert result[1].confidence == pytest.approx(0.83)
    assert (result[1].x1, result[1].y1, result[1].x2, result[1].y2) == (
        100.0,
        120.0,
        180.0,
        190.0,
    )
    assert len(primary.predict_calls) == 1
    assert len(package.predict_calls) == 1
    assert primary.predict_calls[0][0] is image
    assert package.predict_calls[0][0] is image
    assert primary.predict_calls[0][1] is config
    assert package.predict_calls[0][1] is config


def test_package_class_id_zero_never_becomes_person(config: DetectionConfig) -> None:
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    primary = FakeBackend([PERSON])
    # Simulate a package model whose class table wrongly says class 0 is person.
    package = FakeBackend(
        [RawDetection("person", 0.77, 5.0, 6.0, 50.0, 60.0)],
        names={0: "person"},
    )
    backend = make_combined(primary, package)

    result = backend.predict(image, config)

    assert [det.object_class for det in result] == ["person", "package"]
    assert sum(1 for det in result if det.object_class == "person") == 1
    assert result[1].object_class == "package"


def test_empty_primary_detections_are_handled(config: DetectionConfig) -> None:
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    backend = make_combined(FakeBackend([]), FakeBackend([PACKAGE]))

    result = backend.predict(image, config)

    assert [det.object_class for det in result] == ["package"]


def test_empty_package_detections_are_handled(config: DetectionConfig) -> None:
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    backend = make_combined(FakeBackend([PERSON]), FakeBackend([]))

    result = backend.predict(image, config)

    assert [det.object_class for det in result] == ["person"]


def test_empty_results_from_both_models(config: DetectionConfig) -> None:
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    backend = make_combined(FakeBackend([]), FakeBackend([]))

    assert backend.predict(image, config) == []


def test_warm_up_and_close_apply_to_both_models(config: DetectionConfig) -> None:
    primary = FakeBackend()
    package = FakeBackend()
    backend = make_combined(primary, package)

    backend.warm_up(config)
    assert primary.warm_up_calls == 1
    assert package.warm_up_calls == 1

    backend.close()
    assert primary.closed is True
    assert package.closed is True


# --------------------------------------------------------------------------- #
# Model file errors
# --------------------------------------------------------------------------- #
def test_missing_package_model_raises_clear_error(config: DetectionConfig, tmp_path: Path) -> None:
    backend = CombinedDetectionBackend(
        tmp_path / "yolo11n.pt",
        tmp_path / "missing_package.pt",
        primary_backend=FakeBackend([PERSON]),
    )
    image = np.zeros((240, 320, 3), dtype=np.uint8)

    with pytest.raises(ModelLoadError, match="Package model file not found") as info:
        backend.predict(image, config)
    assert "EDGEVEIL_PACKAGE_MODEL_PATH" in str(info.value)
    assert "missing_package.pt" in str(info.value)


def test_missing_original_model_raises_clear_error(config: DetectionConfig, tmp_path: Path) -> None:
    backend = CombinedDetectionBackend(
        tmp_path / "missing_yolo.pt",
        tmp_path / "package_best.pt",
        package_backend=FakeBackend([PACKAGE]),
    )
    image = np.zeros((240, 320, 3), dtype=np.uint8)

    with pytest.raises(ModelLoadError, match="Original YOLO model file not found") as info:
        backend.predict(image, config)
    assert "EDGEVEIL_MODEL_PATH" in str(info.value)


def test_empty_package_model_file_raises_clear_error(
    config: DetectionConfig, tmp_path: Path
) -> None:
    package_path = tmp_path / "empty.pt"
    package_path.touch()
    backend = CombinedDetectionBackend(
        tmp_path / "yolo11n.pt",
        package_path,
        primary_backend=FakeBackend([PERSON]),
    )

    with pytest.raises(ModelLoadError, match="Package model file is empty"):
        backend.warm_up(config)


def test_invalid_package_model_error_is_wrapped(
    config: DetectionConfig, tmp_path: Path
) -> None:
    package_path = tmp_path / "broken.pt"
    package_path.write_bytes(b"not a model")
    package = FakeBackend(load_error=ModelLoadError("bad weights"))
    backend = CombinedDetectionBackend(
        tmp_path / "yolo11n.pt",
        package_path,
        primary_backend=FakeBackend([PERSON]),
        package_backend=package,
    )

    with pytest.raises(ModelLoadError, match="Could not load package model") as info:
        backend.warm_up(config)
    assert "broken.pt" in str(info.value)
    assert "bad weights" in str(info.value)


# --------------------------------------------------------------------------- #
# Image and video pipelines
# --------------------------------------------------------------------------- #
def test_image_pipeline_with_combined_backend(tmp_path: Path) -> None:
    config = DetectionConfig(output_dir=tmp_path / "output")
    image_path = tmp_path / "door.png"
    cv2.imwrite(str(image_path), np.zeros((240, 320, 3), dtype=np.uint8))
    backend = make_combined(
        FakeBackend([PERSON], name="fake/coco"),
        FakeBackend([PACKAGE], name="fake/package"),
    )

    result = Detector(config, backend=backend).detect_image(image_path)

    assert [det.object_class for det in result.detections] == ["person", "package"]
    assert result.model_name == "combined/yolo11n.pt+package_best.pt"
    assert result.json_path is not None and result.json_path.exists()
    payload = json.loads(result.json_path.read_text(encoding="utf-8"))
    assert payload["class_counts"] == {"package": 1, "person": 1}
    assert result.output_path is not None and result.output_path.exists()


def test_video_pipeline_with_combined_backend(tmp_path: Path) -> None:
    config = DetectionConfig(output_dir=tmp_path / "output")
    video_path = tmp_path / "porch.mp4"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120)
    )
    if not writer.isOpened():
        pytest.skip("OpenCV cannot write mp4 in this environment.")
    for _ in range(3):
        writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    writer.release()
    assert video_path.exists() and video_path.stat().st_size > 0

    primary = FakeBackend(
        [RawDetection("person", 0.9, 10.0, 10.0, 60.0, 110.0)], name="fake/coco"
    )
    package = FakeBackend(
        [RawDetection("package", 0.8, 80.0, 60.0, 150.0, 110.0)], name="fake/package"
    )
    backend = make_combined(primary, package)

    result = Detector(config, backend=backend).detect_video(video_path)

    assert result.processed_frames == 3
    assert result.detection_count == 6
    assert [det.object_class for det in result.detections[:2]] == ["person", "package"]
    assert all(det.frame_number is not None for det in result.detections)
    assert result.json_path is not None and result.json_path.exists()
    payload = json.loads(result.json_path.read_text(encoding="utf-8"))
    assert payload["class_counts"] == {"package": 3, "person": 3}
