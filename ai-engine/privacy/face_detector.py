"""Face detection with OpenCV YuNet (Module 2).

YuNet is a small ONNX face detector that OpenCV can run directly, with no
PyTorch and no extra runtime. It runs on a CPU and returns a box and a score for
each face. It does not identify people and it stores no face embeddings.

The model file is downloaded once into ``models/`` when it is missing. Nothing
about an image is sent anywhere: the download is a fixed model file.

Usage::

    from config import PrivacyConfig
    from privacy.face_detector import FaceDetector

    detector = FaceDetector(PrivacyConfig())
    faces = detector.detect_image_file("input/front_door.jpg")
    for face in faces:
        print(face.bounding_box, face.confidence)
"""

from __future__ import annotations

import logging
import shutil
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

from config import SUPPORTED_IMAGE_SUFFIXES, PrivacyConfig
from detection.detection_utils import (
    InputFileError,
    ModelLoadError,
    iso_timestamp,
    load_image,
    validate_input_file,
)

LOGGER = logging.getLogger(__name__)

# Fixed download used only when the model file is missing. About 230 KB.
YUNET_DOWNLOAD_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
# A real YuNet file is much larger than this. A smaller file is a failed download.
_MIN_MODEL_BYTES = 50_000


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class RawFace:
    """One face as returned by a backend, before clipping.

    Boxes are in pixels and may be fractional. No landmarks are kept: the
    pipeline needs the box only.
    """

    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True, slots=True)
class FaceDetection:
    """One detected face, clipped to the image.

    Attributes:
        confidence: Detector score in the range 0.0 - 1.0.
        x1, y1, x2, y2: Box in pixels, top-left and bottom-right.
        frame_number: Video frame index (0-based), or None for an image.
        timestamp: ISO 8601 UTC time of the detection.

    This record has no name, embedding or other identity data.
    """

    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int
    frame_number: Optional[int] = None
    timestamp: str = field(default_factory=iso_timestamp)

    def __post_init__(self) -> None:
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}.")
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError(
                "face box must have x2 > x1 and y2 > y1, got "
                f"({self.x1}, {self.y1}, {self.x2}, {self.y2})."
            )

    @property
    def bounding_box(self) -> tuple[int, int, int, int]:
        return self.x1, self.y1, self.x2, self.y2

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def area(self) -> int:
        return self.width * self.height

    def to_dict(self) -> dict[str, object]:
        """JSON-ready dictionary. No raw image data is included."""
        return {
            "confidence": round(float(self.confidence), 4),
            "bounding_box": {
                "x1": int(self.x1),
                "y1": int(self.y1),
                "x2": int(self.x2),
                "y2": int(self.y2),
            },
            "frame_number": self.frame_number,
            "timestamp": self.timestamp,
        }


def raw_to_faces(
    raw_faces: Sequence[RawFace],
    image_width: int,
    image_height: int,
    timestamp: str,
    frame_number: Optional[int] = None,
) -> list[FaceDetection]:
    """Clip raw boxes to the image and drop boxes that become empty."""
    faces: list[FaceDetection] = []
    for raw in raw_faces:
        x1 = int(round(max(0.0, min(float(raw.x1), image_width - 1))))
        y1 = int(round(max(0.0, min(float(raw.y1), image_height - 1))))
        x2 = int(round(max(0.0, min(float(raw.x2), image_width - 1))))
        y2 = int(round(max(0.0, min(float(raw.y2), image_height - 1))))
        if x2 <= x1 or y2 <= y1:
            LOGGER.debug("Dropping clipped face box: %s", raw)
            continue
        confidence = min(1.0, max(0.0, float(raw.confidence)))
        faces.append(
            FaceDetection(
                confidence=confidence,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                frame_number=frame_number,
                timestamp=timestamp,
            )
        )
    return faces


# --------------------------------------------------------------------------- #
# Model file
# --------------------------------------------------------------------------- #
def ensure_face_model(model_path: str | Path) -> Path:
    """Return the YuNet model file, downloading it once when it is missing.

    Raises:
        ModelLoadError: the file is missing and cannot be downloaded.
    """
    target = Path(model_path).expanduser()
    if target.is_file() and target.stat().st_size >= _MIN_MODEL_BYTES:
        return target
    if target.is_file():
        LOGGER.warning("Face model looks incomplete, downloading again: %s", target)

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".part")
    LOGGER.info("Downloading YuNet face model to %s ...", target)
    try:
        with urllib.request.urlopen(YUNET_DOWNLOAD_URL, timeout=60) as response:
            with temporary.open("wb") as handle:
                shutil.copyfileobj(response, handle)
        if temporary.stat().st_size < _MIN_MODEL_BYTES:
            raise ModelLoadError(
                f"Downloaded face model is too small: {temporary.stat().st_size} bytes."
            )
        temporary.replace(target)
    except Exception as exc:  # urllib raises many error types
        temporary.unlink(missing_ok=True)
        raise ModelLoadError(
            f"Face model not found and could not be downloaded: {target}. "
            f"Download it by hand from {YUNET_DOWNLOAD_URL} and save it as {target}. "
            f"Details: {exc}"
        ) from exc

    LOGGER.info("Face model ready: %s", target)
    return target


# --------------------------------------------------------------------------- #
# Backends
# --------------------------------------------------------------------------- #
class FaceDetectorBackend(ABC):
    """A pluggable face detector, so another model can replace YuNet."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short model name, written into results and logs."""

    @abstractmethod
    def detect(self, image: np.ndarray, config: PrivacyConfig) -> list[RawFace]:
        """Return raw face boxes for one BGR image."""

    def warm_up(self, config: PrivacyConfig) -> None:
        """Optional: load the model and run one dummy inference."""

    def close(self) -> None:
        """Optional: free model resources."""


class YuNetBackend(FaceDetectorBackend):
    """OpenCV YuNet face detector, CPU by default."""

    def __init__(self, model_path: str | Path) -> None:
        self._model_path = Path(model_path)
        self._detector: Optional[cv2.FaceDetectorYN] = None
        self._input_size: Optional[tuple[int, int]] = None
        self._score_threshold: Optional[float] = None
        self._nms_threshold: Optional[float] = None

    @property
    def name(self) -> str:
        return f"opencv-yunet/{self._model_path.name}"

    def load(self) -> cv2.FaceDetectorYN:
        """Load the ONNX model once."""
        if self._detector is not None:
            return self._detector

        model_file = ensure_face_model(self._model_path)
        try:
            # Positional arguments: OpenCV does not accept keywords here.
            self._detector = cv2.FaceDetectorYN.create(
                str(model_file), "", (320, 320), 0.6, 0.3, 5000
            )
        except cv2.error as exc:
            raise ModelLoadError(
                f"Could not load the YuNet face model '{model_file}'. "
                f"Check that the file is the 2023mar ONNX model. Details: {exc}"
            ) from exc

        LOGGER.info("Loaded face detector %s.", self.name)
        return self._detector

    def warm_up(self, config: PrivacyConfig) -> None:
        try:
            self.detect(np.zeros((64, 64, 3), dtype=np.uint8), config)
        except Exception as exc:  # warm-up failure must not stop a run
            LOGGER.warning("Face detector warm-up failed: %s", exc)

    def detect(self, image: np.ndarray, config: PrivacyConfig) -> list[RawFace]:
        detector = self.load()
        height, width = image.shape[:2]
        if height <= 0 or width <= 0:
            return []

        if self._input_size != (width, height):
            detector.setInputSize((width, height))
            self._input_size = (width, height)
        if self._score_threshold != config.confidence_threshold:
            detector.setScoreThreshold(config.confidence_threshold)
            self._score_threshold = config.confidence_threshold
        if self._nms_threshold != config.nms_threshold:
            detector.setNMSThreshold(config.nms_threshold)
            self._nms_threshold = config.nms_threshold

        try:
            _retval, faces = detector.detect(image)
        except cv2.error as exc:
            raise ModelLoadError(f"Face detection failed: {exc}") from exc

        if faces is None or len(faces) == 0:
            return []

        # YuNet returns one row per face: x, y, w, h, 5 landmarks (x, y), score.
        raw: list[RawFace] = []
        for row in np.asarray(faces, dtype=np.float32):
            x, y, w, h = (float(value) for value in row[:4])
            raw.append(
                RawFace(
                    confidence=float(row[-1]),
                    x1=x,
                    y1=y,
                    x2=x + w,
                    y2=y + h,
                )
            )
        return raw

    def close(self) -> None:
        self._detector = None
        self._input_size = None


# --------------------------------------------------------------------------- #
# Facade
# --------------------------------------------------------------------------- #
class FaceDetector:
    """Public face detection interface for later EdgeVeil modules."""

    def __init__(
        self,
        config: Optional[PrivacyConfig] = None,
        backend: Optional[FaceDetectorBackend] = None,
    ) -> None:
        self.config = config or PrivacyConfig.from_env()
        self.backend = backend or YuNetBackend(self.config.face_model_path)

    @property
    def model_name(self) -> str:
        return self.backend.name

    def warm_up(self) -> None:
        """Load the model and run one dummy inference, so timing excludes startup."""
        self.backend.warm_up(self.config)

    def detect(
        self,
        image: np.ndarray,
        frame_number: Optional[int] = None,
        timestamp: Optional[str] = None,
    ) -> list[FaceDetection]:
        """Detect faces in one BGR image array, already in memory."""
        if image is None or image.size == 0:
            raise InputFileError("Cannot detect faces in an empty image array.")
        height, width = image.shape[:2]
        raw = self.backend.detect(image, self.config)
        return raw_to_faces(
            raw,
            width,
            height,
            timestamp or iso_timestamp(),
            frame_number=frame_number,
        )

    def detect_image_file(self, image_path: str | Path) -> list[FaceDetection]:
        """Detect faces in a JPG, JPEG or PNG file.

        Raises:
            InputFileError: the file is missing or cannot be read.
            UnsupportedInputError: the file type is not supported.
        """
        source = validate_input_file(image_path, SUPPORTED_IMAGE_SUFFIXES, label="image")
        return self.detect(load_image(source))

    def close(self) -> None:
        self.backend.close()


def create_face_detector(config: Optional[PrivacyConfig] = None) -> FaceDetector:
    """Build a face detector with the default YuNet backend."""
    return FaceDetector(config=config or PrivacyConfig.from_env())
