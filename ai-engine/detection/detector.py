"""Detector facade and detection backends.

``Detector`` is the public interface for Modules 2, 3, 5 and 6::

    from config import DetectionConfig
    from detection import Detector

    detector = Detector(DetectionConfig())
    image_result = detector.detect_image("input/front_door.jpg")
    video_result = detector.detect_video("input/porch.mp4")

A *backend* wraps a model. ``YOLOBackend`` uses Ultralytics YOLO on the CPU.
``CombinedDetectionBackend`` runs the original COCO model and the package model
on the same image. Other backends can be added with ``register_backend``
without changing the facade.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import numpy as np

from config import DetectionConfig
from detection.detection_utils import (
    Detection,
    ImageDetectionResult,
    ModelLoadError,
    VideoDetectionResult,
)

LOGGER = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Backend contract
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class RawDetection:
    """One detection as returned by a backend, before it becomes a ``Detection``.

    Boxes are in pixel coordinates and may be fractional; the facade clips and
    converts them.
    """

    object_class: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


class DetectionBackend(ABC):
    """A pluggable object detection model."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short model name, written into results and logs."""

    @property
    def class_names(self) -> Mapping[int, str]:
        """Class id to class name. Empty when the model is not loaded."""
        return {}

    def warm_up(self, config: DetectionConfig) -> None:
        """Optional: load the model and run one dummy inference."""

    @abstractmethod
    def predict(self, image: np.ndarray, config: DetectionConfig) -> list[RawDetection]:
        """Return detections for one BGR image."""

    def close(self) -> None:
        """Optional: free model resources."""


class YOLOBackend(DetectionBackend):
    """Ultralytics YOLO backend. Works on CPU; CUDA is possible on other hardware."""

    def __init__(self, model_path: str | Path) -> None:
        self._model_path = Path(model_path)
        self._model: Any = None
        self._names: dict[int, str] = {}

    @property
    def name(self) -> str:
        return f"ultralytics/{self._model_path.name}"

    @property
    def class_names(self) -> Mapping[int, str]:
        return dict(self._names)

    def load(self) -> Any:
        """Load the model once. Ultralytics downloads missing default weights."""
        if self._model is not None:
            return self._model

        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ModelLoadError(
                "Ultralytics is not installed. Run: pip install -r requirements.txt"
            ) from exc

        try:
            model = YOLO(str(self._model_path))
        except Exception as exc:  # ultralytics raises many error types
            raise ModelLoadError(
                f"Could not load YOLO model '{self._model_path}'. "
                f"Check the path and that the file is a valid .pt model. Details: {exc}"
            ) from exc

        names = getattr(model, "names", {}) or {}
        self._names = {int(key): str(value) for key, value in dict(names).items()}
        self._model = model
        LOGGER.info("Loaded %s with %d classes.", self.name, len(self._names))
        return model

    def warm_up(self, config: DetectionConfig) -> None:
        self.load()
        try:
            dummy = np.zeros((config.image_size, config.image_size, 3), dtype=np.uint8)
            self.predict(dummy, config)
        except Exception as exc:  # warm-up failure must not stop the run
            LOGGER.warning("Warm-up inference failed: %s", exc)

    def predict(self, image: np.ndarray, config: DetectionConfig) -> list[RawDetection]:
        model = self.load()
        results = model.predict(
            source=image,
            conf=config.confidence_threshold,
            iou=config.iou_threshold,
            imgsz=config.image_size,
            max_det=config.max_detections,
            device=config.device,
            verbose=False,
        )
        if not results:
            return []

        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        names = self._names or {int(k): str(v) for k, v in dict(result.names).items()}
        detections: list[RawDetection] = []
        for box in boxes:
            x1, y1, x2, y2 = (float(value) for value in box.xyxy[0].tolist())
            class_id = int(box.cls[0].item())
            detections.append(
                RawDetection(
                    object_class=names.get(class_id, f"class_{class_id}"),
                    confidence=float(box.conf[0].item()),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )
        return detections

    def close(self) -> None:
        self._model = None


class CombinedDetectionBackend(DetectionBackend):
    """Run the original COCO model and the package-only model on one image.

    Both models load lazily on the first prediction or warm-up. The original model
    keeps its COCO class names, including ``person``. Every detection from the
    package model is labelled ``package``, so its class ID 0 can never become
    ``person``.
    """

    def __init__(
        self,
        primary_model_path: str | Path,
        package_model_path: str | Path,
        *,
        primary_backend: Optional[DetectionBackend] = None,
        package_backend: Optional[DetectionBackend] = None,
        package_class_name: str = "package",
    ) -> None:
        self._primary_path = Path(primary_model_path)
        self._package_path = Path(package_model_path)
        # Custom backends are used by tests and callers that supply their own
        # model wrapper. Then no file check is done here.
        self._primary_requires_file = primary_backend is None
        self._package_requires_file = package_backend is None
        self._primary = primary_backend or YOLOBackend(self._primary_path)
        self._package = package_backend or YOLOBackend(self._package_path)
        self._package_class_name = package_class_name.strip() or "package"

    @property
    def name(self) -> str:
        return f"combined/{self._primary_path.name}+{self._package_path.name}"

    @property
    def class_names(self) -> Mapping[int, str]:
        """Class names of the original COCO model.

        The package model uses a separate namespace. Its detections are always
        reported as ``package`` regardless of the model's own class table.
        """
        return dict(self._primary.class_names)

    @property
    def primary_backend(self) -> DetectionBackend:
        return self._primary

    @property
    def package_backend(self) -> DetectionBackend:
        return self._package

    @staticmethod
    def _validate_model_file(path: Path, label: str, env_name: str) -> None:
        if not path.exists():
            raise ModelLoadError(
                f"{label} file not found: '{path}'. "
                f"Put the model file there or set {env_name} to a valid .pt file."
            )
        if not path.is_file():
            raise ModelLoadError(f"{label} path is not a file: '{path}'.")
        if path.stat().st_size == 0:
            raise ModelLoadError(f"{label} file is empty: '{path}'.")

    def _check_model_files(self) -> None:
        if self._primary_requires_file:
            self._validate_model_file(
                self._primary_path, "Original YOLO model", "EDGEVEIL_MODEL_PATH"
            )
        if self._package_requires_file:
            self._validate_model_file(
                self._package_path, "Package model", "EDGEVEIL_PACKAGE_MODEL_PATH"
            )

    def _predict_primary(self, image: np.ndarray, config: DetectionConfig) -> list[RawDetection]:
        try:
            return list(self._primary.predict(image, config))
        except ModelLoadError as exc:
            raise ModelLoadError(
                f"Could not load original YOLO model '{self._primary_path}': {exc}"
            ) from exc

    def _predict_package(self, image: np.ndarray, config: DetectionConfig) -> list[RawDetection]:
        try:
            raw_detections = self._package.predict(image, config)
        except ModelLoadError as exc:
            raise ModelLoadError(
                f"Could not load package model '{self._package_path}': {exc}"
            ) from exc

        # The package model has one class: class ID 0 named "package". Force the
        # exact label, so a class table mix-up can never produce "person".
        return [
            RawDetection(
                object_class=self._package_class_name,
                confidence=detection.confidence,
                x1=detection.x1,
                y1=detection.y1,
                x2=detection.x2,
                y2=detection.y2,
            )
            for detection in raw_detections
        ]

    def warm_up(self, config: DetectionConfig) -> None:
        self._check_model_files()
        self._primary.warm_up(config)
        try:
            self._package.warm_up(config)
        except ModelLoadError as exc:
            raise ModelLoadError(
                f"Could not load package model '{self._package_path}': {exc}"
            ) from exc

    def predict(self, image: np.ndarray, config: DetectionConfig) -> list[RawDetection]:
        self._check_model_files()
        primary_detections = self._predict_primary(image, config)
        package_detections = self._predict_package(image, config)
        return [*primary_detections, *package_detections]

    def close(self) -> None:
        try:
            self._primary.close()
        finally:
            self._package.close()


# --------------------------------------------------------------------------- #
# Backend registry
# --------------------------------------------------------------------------- #
BackendFactory = Callable[[DetectionConfig], DetectionBackend]
_BACKENDS: dict[str, BackendFactory] = {}


def register_backend(name: str, factory: BackendFactory, overwrite: bool = False) -> None:
    """Register a backend factory under ``name``.

    The built-in backends are ``combined`` (default) and ``yolo``. A custom
    backend plugs in here::

        register_backend("my_backend", lambda config: YOLOBackend(config.model_path))
        detector = Detector(config, backend_name="my_backend")
    """
    key = name.strip().lower()
    if not key:
        raise ValueError("Backend name must not be empty.")
    if key in _BACKENDS and not overwrite:
        raise ValueError(f"Backend '{key}' is already registered.")
    _BACKENDS[key] = factory


def available_backends() -> tuple[str, ...]:
    """Names of registered backends."""
    return tuple(sorted(_BACKENDS))


def _yolo_factory(config: DetectionConfig) -> DetectionBackend:
    return YOLOBackend(config.model_path)


def _combined_factory(config: DetectionConfig) -> DetectionBackend:
    return CombinedDetectionBackend(config.model_path, config.package_model_path)


DEFAULT_BACKEND_NAME = "combined"

register_backend("yolo", _yolo_factory)
register_backend("combined", _combined_factory)


# --------------------------------------------------------------------------- #
# Facade
# --------------------------------------------------------------------------- #
class Detector:
    """Public detection interface used by this and later EdgeVeil modules."""

    def __init__(
        self,
        config: Optional[DetectionConfig] = None,
        backend: Optional[DetectionBackend] = None,
        backend_name: str = DEFAULT_BACKEND_NAME,
    ) -> None:
        self.config = config or DetectionConfig.from_env()
        if backend is None:
            key = backend_name.strip().lower()
            if key not in _BACKENDS:
                raise ValueError(
                    f"Unknown backend '{backend_name}'. Available: {', '.join(available_backends())}."
                )
            backend = _BACKENDS[key](self.config)
        self.backend = backend

    @property
    def model_name(self) -> str:
        return self.backend.name

    @property
    def class_names(self) -> Mapping[int, str]:
        """Class names of the loaded model (empty before the first inference)."""
        return self.backend.class_names

    def warm_up(self) -> None:
        """Load the model and run one dummy inference, so timing excludes startup."""
        self.backend.warm_up(self.config)

    def detect_image(
        self,
        image_path: str | Path,
        output_path: Optional[str | Path] = None,
        save: Optional[bool] = None,
    ) -> ImageDetectionResult:
        """Detect objects in one image.

        Args:
            image_path: JPG, JPEG or PNG file.
            output_path: Optional annotated image path.
            save: Override ``config.save_annotated``.

        Returns:
            ImageDetectionResult with detections, timing and output paths.
        """
        from detection.image_detection import run_image_detection

        return run_image_detection(
            self.backend,
            self.config,
            image_path,
            output_path=output_path,
            save=save,
        )

    def detect_video(
        self,
        video_path: str | Path,
        output_path: Optional[str | Path] = None,
        save: Optional[bool] = None,
        frame_stride: Optional[int] = None,
    ) -> VideoDetectionResult:
        """Detect objects in every frame of an MP4 video.

        Args:
            video_path: MP4 file.
            output_path: Optional annotated video path.
            save: Override ``config.save_annotated``.
            frame_stride: Override ``config.video_frame_stride``.

        Returns:
            VideoDetectionResult with per-frame detections, timing and output paths.
        """
        from detection.video_detection import run_video_detection

        return run_video_detection(
            self.backend,
            self.config,
            video_path,
            output_path=output_path,
            save=save,
            frame_stride=frame_stride,
        )

    def close(self) -> None:
        self.backend.close()


def create_detector(
    config: Optional[DetectionConfig] = None,
    backend_name: str = DEFAULT_BACKEND_NAME,
) -> Detector:
    """Build a detector for a registered backend."""
    return Detector(config=config or DetectionConfig.from_env(), backend_name=backend_name)


def raw_to_detections(
    raw_detections: list[RawDetection],
    image_width: int,
    image_height: int,
    timestamp: str,
    frame_number: Optional[int] = None,
) -> list[Detection]:
    """Clip raw boxes to the image and convert them to ``Detection`` records.

    Boxes that become empty after clipping are dropped. Out-of-range confidence
    values are clamped, so a faulty model cannot break the pipeline.
    """
    detections: list[Detection] = []
    for raw in raw_detections:
        x1 = int(round(max(0.0, min(float(raw.x1), image_width - 1))))
        y1 = int(round(max(0.0, min(float(raw.y1), image_height - 1))))
        x2 = int(round(max(0.0, min(float(raw.x2), image_width - 1))))
        y2 = int(round(max(0.0, min(float(raw.y2), image_height - 1))))
        if x2 <= x1 or y2 <= y1:
            LOGGER.debug("Dropping clipped box for %s: %s", raw.object_class, raw)
            continue
        confidence = min(1.0, max(0.0, float(raw.confidence)))
        detections.append(
            Detection(
                object_class=raw.object_class,
                confidence=confidence,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                frame_number=frame_number,
                timestamp=timestamp,
            )
        )
    return detections
