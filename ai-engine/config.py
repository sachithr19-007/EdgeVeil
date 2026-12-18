"""Central configuration for the EdgeVeil detection engine.

All paths are built from the location of this file, so no absolute path is
hardcoded. Values can be overridden with environment variables, without editing
this file.

Environment variables:
    EDGEVEIL_MODEL_PATH        Path to the YOLO weights file (default: models/yolo11n.pt).
    EDGEVEIL_PACKAGE_MODEL_PATH  Path to the package weights file
                               (default: models/package_best.pt).
    EDGEVEIL_CONFIDENCE        Detection confidence threshold, 0.0 - 1.0 (default: 0.35).
    EDGEVEIL_IOU               Non-max suppression IoU threshold (default: 0.45).
    EDGEVEIL_IMAGE_SIZE        Inference image size in pixels (default: 640).
    EDGEVEIL_MAX_DETECTIONS    Maximum detections per frame (default: 100).
    EDGEVEIL_DEVICE            Inference device, "cpu" by default.
    EDGEVEIL_VIDEO_STRIDE      Run detection on every Nth video frame (default: 1).
    EDGEVEIL_OUTPUT_DIR        Folder for annotated output (default: output/).
    EDGEVEIL_API_HOST          Backend API bind address (default: 127.0.0.1).
    EDGEVEIL_API_PORT          Backend API port, 1 - 65535 (default: 5000).
    EDGEVEIL_API_MAX_BODY_BYTES  Maximum JSON request body in bytes (default: 65536).
    EDGEVEIL_DATABASE_PATH    SQLite database file (default: data/edgeveil.db).
    EDGEVEIL_DATABASE_TIMEOUT_MS  SQLite busy timeout in milliseconds (default: 5000).
    EDGEVEIL_MQTT_HOST        MQTT broker address (default: 127.0.0.1).
    EDGEVEIL_MQTT_PORT        MQTT broker port (default: 1883).
    EDGEVEIL_MQTT_QOS         MQTT QoS 0, 1 or 2 (default: 1).
    EDGEVEIL_MQTT_TOPIC_PREFIX  Topic prefix (default: edgeveil).
    EDGEVEIL_MQTT_TLS         1 turns on MQTT over TLS (default: 0).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# --------------------------------------------------------------------------- #
# Project folders (absolute, derived from this file)
# --------------------------------------------------------------------------- #
AI_ENGINE_DIR: Path = Path(__file__).resolve().parent
MODELS_DIR: Path = AI_ENGINE_DIR / "models"
INPUT_DIR: Path = AI_ENGINE_DIR / "input"
OUTPUT_DIR: Path = Path(os.getenv("EDGEVEIL_OUTPUT_DIR", AI_ENGINE_DIR / "output")).expanduser()

OUTPUT_IMAGE_DIR: Path = OUTPUT_DIR / "images"
OUTPUT_VIDEO_DIR: Path = OUTPUT_DIR / "videos"
OUTPUT_JSON_DIR: Path = OUTPUT_DIR / "json"

# --------------------------------------------------------------------------- #
# Model defaults
# --------------------------------------------------------------------------- #
# Lightweight Ultralytics model that runs on a CPU. Ultralytics downloads it
# automatically the first time it is missing.
DEFAULT_MODEL_NAME: str = "yolo11n.pt"
DEFAULT_MODEL_PATH: Path = MODELS_DIR / DEFAULT_MODEL_NAME

# Fine-tuned package model. It has one class: class ID 0 named "package".
DEFAULT_PACKAGE_MODEL_NAME: str = "package_best.pt"
DEFAULT_PACKAGE_MODEL_PATH: Path = MODELS_DIR / DEFAULT_PACKAGE_MODEL_NAME

# COCO class name for people. Used for reporting only; all model classes are
# returned as detections.
PERSON_CLASS_NAME: str = "person"

# Class name reported for detections from the package model.
PACKAGE_CLASS_NAMES: tuple[str, ...] = ("package",)

# File types accepted by this module.
SUPPORTED_IMAGE_SUFFIXES: frozenset[str] = frozenset({".jpg", ".jpeg", ".png"})
SUPPORTED_VIDEO_SUFFIXES: frozenset[str] = frozenset({".mp4"})


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number, got {raw!r}.") from exc


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}.") from exc


def _env_path(name: str, default: Path) -> Path:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    path = Path(raw).expanduser()
    return path if path.is_absolute() else (AI_ENGINE_DIR / path).resolve()


@dataclass(frozen=True)
class DetectionConfig:
    """Settings for one detector instance.

    A frozen dataclass keeps results reproducible. Use ``dataclasses.replace``
    to make a changed copy, for example in a CLI or a test.
    """

    model_path: Path = DEFAULT_MODEL_PATH
    package_model_path: Path = DEFAULT_PACKAGE_MODEL_PATH
    confidence_threshold: float = 0.35
    iou_threshold: float = 0.45
    image_size: int = 640
    max_detections: int = 100
    device: str = "cpu"
    video_frame_stride: int = 1
    output_dir: Path = field(default=OUTPUT_DIR)
    save_annotated: bool = True
    save_json: bool = True
    person_class_name: str = PERSON_CLASS_NAME
    package_class_names: tuple[str, ...] = PACKAGE_CLASS_NAMES

    def __post_init__(self) -> None:
        if not 0.0 < self.confidence_threshold <= 1.0:
            raise ValueError(
                f"confidence_threshold must be in (0, 1], got {self.confidence_threshold}."
            )
        if not 0.0 < self.iou_threshold <= 1.0:
            raise ValueError(f"iou_threshold must be in (0, 1], got {self.iou_threshold}.")
        if self.image_size <= 0:
            raise ValueError(f"image_size must be positive, got {self.image_size}.")
        if self.max_detections <= 0:
            raise ValueError(f"max_detections must be positive, got {self.max_detections}.")
        if self.video_frame_stride <= 0:
            raise ValueError(
                f"video_frame_stride must be positive, got {self.video_frame_stride}."
            )

    @property
    def image_output_dir(self) -> Path:
        return self.output_dir / "images"

    @property
    def video_output_dir(self) -> Path:
        return self.output_dir / "videos"

    @property
    def json_output_dir(self) -> Path:
        return self.output_dir / "json"

    @property
    def package_detection_enabled(self) -> bool:
        """True when explicit package class names are configured.

        The combined backend uses the separate package model for these classes.
        The original COCO model is never asked to produce a package class.
        """
        return bool(self.package_class_names)

    @classmethod
    def from_env(cls) -> "DetectionConfig":
        """Build a config from the environment, then from the defaults above."""
        return cls(
            model_path=_env_path("EDGEVEIL_MODEL_PATH", DEFAULT_MODEL_PATH),
            package_model_path=_env_path(
                "EDGEVEIL_PACKAGE_MODEL_PATH", DEFAULT_PACKAGE_MODEL_PATH
            ),
            confidence_threshold=_env_float("EDGEVEIL_CONFIDENCE", 0.35),
            iou_threshold=_env_float("EDGEVEIL_IOU", 0.45),
            image_size=_env_int("EDGEVEIL_IMAGE_SIZE", 640),
            max_detections=_env_int("EDGEVEIL_MAX_DETECTIONS", 100),
            device=os.getenv("EDGEVEIL_DEVICE", "cpu").strip() or "cpu",
            video_frame_stride=_env_int("EDGEVEIL_VIDEO_STRIDE", 1),
            output_dir=OUTPUT_DIR,
        )


# --------------------------------------------------------------------------- #
# Module 2: face detection and privacy masking
# --------------------------------------------------------------------------- #
# OpenCV YuNet face detector. It is a small ONNX model (about 230 KB) that runs
# well on a CPU and is a good fit for a Raspberry Pi 4.
FACE_MODEL_FILENAME: str = "face_detection_yunet_2023mar.onnx"
DEFAULT_FACE_MODEL_PATH: Path = MODELS_DIR / FACE_MODEL_FILENAME

# Masking methods. Solid mask is the high-security default: no face pixels are
# recoverable. Gaussian blur keeps the scene readable but is weaker.
MASKING_METHOD_SOLID: str = "solid"
MASKING_METHOD_BLUR: str = "blur"
SUPPORTED_MASKING_METHODS: frozenset[str] = frozenset({MASKING_METHOD_SOLID, MASKING_METHOD_BLUR})
DEFAULT_MASK_COLOUR: tuple[int, int, int] = (0, 0, 0)

PRIVACY_OUTPUT_DIR: Path = OUTPUT_DIR / "privacy"


def _env_colour(name: str, default: tuple[int, int, int]) -> tuple[int, int, int]:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        parts = [int(part.strip()) for part in raw.split(",")]
    except ValueError as exc:
        raise ValueError(
            f"Environment variable {name} must be three numbers like 0,0,0, got {raw!r}."
        ) from exc
    if len(parts) != 3:
        raise ValueError(
            f"Environment variable {name} must be three numbers like 0,0,0, got {raw!r}."
        )
    return parts[0], parts[1], parts[2]


@dataclass(frozen=True)
class PrivacyConfig:
    """Settings for face detection and privacy masking (Module 2).

    Environment variables:
        EDGEVEIL_FACE_MODEL_PATH   YuNet ONNX file (default: models/).
        EDGEVEIL_FACE_CONFIDENCE   Face score threshold, 0.0 - 1.0 (default: 0.6).
        EDGEVEIL_FACE_MASKING      "solid" or "blur" (default: solid).
        EDGEVEIL_FACE_BLUR         Gaussian blur kernel size, odd number (default: 51).
        EDGEVEIL_FACE_COLOUR       Solid mask colour as B,G,R (default: 0,0,0).
        EDGEVEIL_FACE_MARGIN       Box growth before masking, 0.0 - 1.0 (default: 0.15).
        EDGEVEIL_FACE_OUTPUT_DIR   Masked output folder (default: output/privacy).
    """

    face_model_path: Path = DEFAULT_FACE_MODEL_PATH
    confidence_threshold: float = 0.6
    nms_threshold: float = 0.3
    masking_method: str = MASKING_METHOD_SOLID
    blur_strength: int = 51
    mask_colour: tuple[int, int, int] = DEFAULT_MASK_COLOUR
    box_margin: float = 0.15
    output_dir: Path = field(default=PRIVACY_OUTPUT_DIR)
    save_json: bool = True
    verify_residual_faces: bool = True

    def __post_init__(self) -> None:
        if not 0.0 < self.confidence_threshold <= 1.0:
            raise ValueError(
                f"confidence_threshold must be in (0, 1], got {self.confidence_threshold}."
            )
        if not 0.0 < self.nms_threshold <= 1.0:
            raise ValueError(f"nms_threshold must be in (0, 1], got {self.nms_threshold}.")
        if str(self.masking_method).strip().lower() not in SUPPORTED_MASKING_METHODS:
            raise ValueError(
                f"masking_method must be one of {sorted(SUPPORTED_MASKING_METHODS)}, "
                f"got {self.masking_method!r}."
            )
        if self.blur_strength < 3:
            raise ValueError(f"blur_strength must be at least 3, got {self.blur_strength}.")
        if len(self.mask_colour) != 3 or not all(0 <= int(value) <= 255 for value in self.mask_colour):
            raise ValueError(f"mask_colour must be three values in 0-255, got {self.mask_colour}.")
        if not 0.0 <= self.box_margin <= 1.0:
            raise ValueError(f"box_margin must be in [0, 1], got {self.box_margin}.")

    @property
    def image_output_dir(self) -> Path:
        return self.output_dir / "images"

    @property
    def video_output_dir(self) -> Path:
        return self.output_dir / "videos"

    @property
    def json_output_dir(self) -> Path:
        return self.output_dir / "json"

    @classmethod
    def from_env(cls) -> "PrivacyConfig":
        """Build a privacy config from the environment, then the defaults above."""
        return cls(
            face_model_path=_env_path("EDGEVEIL_FACE_MODEL_PATH", DEFAULT_FACE_MODEL_PATH),
            confidence_threshold=_env_float("EDGEVEIL_FACE_CONFIDENCE", 0.6),
            nms_threshold=_env_float("EDGEVEIL_FACE_NMS", 0.3),
            masking_method=(os.getenv("EDGEVEIL_FACE_MASKING", MASKING_METHOD_SOLID).strip().lower()
                            or MASKING_METHOD_SOLID),
            blur_strength=_env_int("EDGEVEIL_FACE_BLUR", 51),
            mask_colour=_env_colour("EDGEVEIL_FACE_COLOUR", DEFAULT_MASK_COLOUR),
            box_margin=_env_float("EDGEVEIL_FACE_MARGIN", 0.15),
            output_dir=_env_path("EDGEVEIL_FACE_OUTPUT_DIR", PRIVACY_OUTPUT_DIR),
            verify_residual_faces=os.getenv("EDGEVEIL_FACE_VERIFY_RESIDUAL", "1").strip()
            not in {"0", "false", "no"},
        )


# --------------------------------------------------------------------------- #
# Module 3: object tracking
# --------------------------------------------------------------------------- #
TRACKING_OUTPUT_DIR: Path = OUTPUT_DIR / "tracking"


def _env_classes(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    """Parse a comma-separated class list. ``all`` or ``*`` means every class."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    text = raw.strip().lower()
    if text in {"all", "*"}:
        return ()
    return tuple(part.strip() for part in text.split(",") if part.strip())


@dataclass(frozen=True)
class TrackingConfig:
    """Settings for multi-object tracking (Module 3).

    Matching: a detection joins a track when their boxes overlap enough (IoU) or
    their centres are close enough (centroid distance). Both gates are class
    aware: a ``person`` track never takes a ``bus`` detection.

    Environment variables:
        EDGEVEIL_TRACK_IOU             IoU gate for matching (default: 0.3).
        EDGEVEIL_TRACK_CENTROID_RATIO  Centroid gate as a fraction of the frame
                                       diagonal (default: 0.1).
        EDGEVEIL_TRACK_MAX_MISSED      Missed frames before a track expires (default: 15).
        EDGEVEIL_TRACK_MIN_CONFIRM     Hits before a track is confirmed (default: 3).
        EDGEVEIL_TRACK_HISTORY         Stored trajectory points per track (default: 50).
        EDGEVEIL_TRACK_CONFIDENCE      Minimum detection confidence to track (default: 0.35).
        EDGEVEIL_TRACK_CLASSES         Comma-separated classes, or ``all`` (default: person).
        EDGEVEIL_TRACK_OUTPUT_DIR      Output folder (default: output/tracking).
    """

    iou_threshold: float = 0.3
    centroid_distance_ratio: float = 0.1
    max_missed_frames: int = 15
    min_confirmation_frames: int = 3
    max_track_history: int = 50
    confidence_threshold: float = 0.35
    # An empty tuple means every detected class is tracked.
    tracked_classes: tuple[str, ...] = ("person",)
    output_dir: Path = field(default=TRACKING_OUTPUT_DIR)
    save_video: bool = True
    save_metadata: bool = True
    show_trajectory: bool = True
    trajectory_length: int = 30
    # Process detection and tracking on every Nth frame. Masking stays on every
    # frame. 1 is recommended, because larger values make IDs less stable.
    frame_stride: int = 1
    # 0 means all frames.
    max_frames: int = 0

    def __post_init__(self) -> None:
        if not 0.0 <= self.iou_threshold <= 1.0:
            raise ValueError(f"iou_threshold must be in [0, 1], got {self.iou_threshold}.")
        if not 0.0 <= self.centroid_distance_ratio <= 1.0:
            raise ValueError(
                f"centroid_distance_ratio must be in [0, 1], got {self.centroid_distance_ratio}."
            )
        if self.max_missed_frames < 0:
            raise ValueError(
                f"max_missed_frames must be 0 or more, got {self.max_missed_frames}."
            )
        if self.min_confirmation_frames < 1:
            raise ValueError(
                f"min_confirmation_frames must be at least 1, got {self.min_confirmation_frames}."
            )
        if self.max_track_history < 2:
            raise ValueError(
                f"max_track_history must be at least 2, got {self.max_track_history}."
            )
        if not 0.0 < self.confidence_threshold <= 1.0:
            raise ValueError(
                f"confidence_threshold must be in (0, 1], got {self.confidence_threshold}."
            )
        if self.frame_stride < 1:
            raise ValueError(f"frame_stride must be at least 1, got {self.frame_stride}.")
        if self.max_frames < 0:
            raise ValueError(f"max_frames must be 0 or more, got {self.max_frames}.")
        if self.trajectory_length < 2:
            raise ValueError(f"trajectory_length must be at least 2, got {self.trajectory_length}.")
        if any(not name.strip() for name in self.tracked_classes):
            raise ValueError("tracked_classes must not contain empty names.")

    @property
    def video_output_dir(self) -> Path:
        return self.output_dir / "videos"

    @property
    def image_output_dir(self) -> Path:
        return self.output_dir / "images"

    @property
    def metadata_output_dir(self) -> Path:
        return self.output_dir / "json"

    @property
    def tracks_all_classes(self) -> bool:
        """True when every detected class is tracked."""
        return not self.tracked_classes

    def max_centroid_distance(self, frame_width: int, frame_height: int) -> float:
        """Centroid gate in pixels for this frame size."""
        diagonal = (float(frame_width) ** 2 + float(frame_height) ** 2) ** 0.5
        return diagonal * self.centroid_distance_ratio

    @classmethod
    def from_env(cls) -> "TrackingConfig":
        """Build a tracking config from the environment, then the defaults above."""
        return cls(
            iou_threshold=_env_float("EDGEVEIL_TRACK_IOU", 0.3),
            centroid_distance_ratio=_env_float("EDGEVEIL_TRACK_CENTROID_RATIO", 0.1),
            max_missed_frames=_env_int("EDGEVEIL_TRACK_MAX_MISSED", 15),
            min_confirmation_frames=_env_int("EDGEVEIL_TRACK_MIN_CONFIRM", 3),
            max_track_history=_env_int("EDGEVEIL_TRACK_HISTORY", 50),
            confidence_threshold=_env_float("EDGEVEIL_TRACK_CONFIDENCE", 0.35),
            tracked_classes=_env_classes("EDGEVEIL_TRACK_CLASSES", ("person",)),
            output_dir=_env_path("EDGEVEIL_TRACK_OUTPUT_DIR", TRACKING_OUTPUT_DIR),
        )


# --------------------------------------------------------------------------- #
# Module 4: sensor fusion (PIR + mmWave -> camera wake decision)
# --------------------------------------------------------------------------- #
SENSOR_FUSION_OUTPUT_DIR: Path = OUTPUT_DIR / "sensor_fusion"


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


@dataclass(frozen=True)
class SensorFusionConfig:
    """Settings for the PIR and mmWave sensor fusion (Module 4).

    Timing windows are in seconds and are not hardcoded in the logic. The
    defaults assume a door with one person walking past: a 3 s agreement window,
    a 2 s confirmation window, and a 10 s hold before the camera sleeps again.

    Environment variables:
        EDGEVEIL_FUSION_MODE            strict, standard or sensitive (default: standard).
        EDGEVEIL_AGREEMENT_WINDOW       Seconds allowed between the two activations
                                        in strict mode (default: 3.0).
        EDGEVEIL_CONFIRM_WINDOW         Seconds to wait for the second sensor in
                                        standard mode (default: 2.0).
        EDGEVEIL_FUSION_FALLBACK        Wake on one sensor after the confirmation
                                        window in standard mode (default: 1).
        EDGEVEIL_SENSOR_TIMEOUT         Seconds without a reading before a sensor is
                                        unknown (default: 10.0).
        EDGEVEIL_STALE_READING          Seconds after which a reading is stale
                                        (default: 5.0).
        EDGEVEIL_FUSION_MAX_SKEW        Allowed future clock skew (default: 5.0).
        EDGEVEIL_CAMERA_HOLD            Seconds the camera stays awake after the
                                        last activity (default: 10.0).
        EDGEVEIL_FUSION_AGREEMENT_CONF  Confidence when both sensors agree (default: 1.0).
        EDGEVEIL_FUSION_SINGLE_CONF     Confidence for one sensor (default: 0.6).
        EDGEVEIL_SERIAL_PORT            ESP32 serial port (default: COM3).
        EDGEVEIL_SERIAL_BAUD            Baud rate (default: 115200).
        EDGEVEIL_SERIAL_TIMEOUT         Serial read timeout (default: 0.5).
        EDGEVEIL_RECONNECT_INTERVAL     Seconds between reconnect attempts (default: 2.0).
        EDGEVEIL_MAX_RECONNECTS         Reconnect limit, 0 means no limit (default: 0).
        EDGEVEIL_SIM_TICK               Simulator step in seconds (default: 0.1).
        EDGEVEIL_SIM_DURATION           Simulator run length in seconds (default: 25.0).
        EDGEVEIL_SIM_START              Simulator start time, ISO 8601 (default: fixed).
        EDGEVEIL_FUSION_OUTPUT_DIR      Simulation report folder (default: output/sensor_fusion).
    """

    fusion_mode: str = "standard"
    agreement_window_seconds: float = 3.0
    confirmation_window_seconds: float = 2.0
    standard_fallback_to_single_sensor: bool = True
    sensor_timeout_seconds: float = 10.0
    stale_reading_seconds: float = 5.0
    max_future_skew_seconds: float = 5.0
    camera_hold_seconds: float = 10.0
    agreement_confidence: float = 1.0
    single_sensor_confidence: float = 0.6
    serial_port: str = "COM3"
    baud_rate: int = 115200
    serial_timeout_seconds: float = 0.5
    reconnect_interval_seconds: float = 2.0
    max_reconnect_attempts: int = 0
    simulator_tick_seconds: float = 0.1
    simulator_duration_seconds: float = 25.0
    simulator_start_timestamp: str = "2026-01-01T00:00:00+00:00"
    output_dir: Path = field(default=SENSOR_FUSION_OUTPUT_DIR)

    def __post_init__(self) -> None:
        mode = str(self.fusion_mode).strip().lower()
        if mode not in {"strict", "standard", "sensitive"}:
            raise ValueError(
                "fusion_mode must be 'strict', 'standard' or 'sensitive', "
                f"got {self.fusion_mode!r}."
            )
        object.__setattr__(self, "fusion_mode", mode)
        for name in (
            "agreement_window_seconds",
            "confirmation_window_seconds",
            "max_future_skew_seconds",
            "camera_hold_seconds",
            "serial_timeout_seconds",
            "reconnect_interval_seconds",
            "simulator_duration_seconds",
        ):
            if float(getattr(self, name)) < 0:
                raise ValueError(f"{name} must be 0 or more, got {getattr(self, name)}.")
        if self.sensor_timeout_seconds <= 0:
            raise ValueError(
                "sensor_timeout_seconds must be positive, "
                f"got {self.sensor_timeout_seconds}."
            )
        if not 0 < self.stale_reading_seconds <= self.sensor_timeout_seconds:
            raise ValueError(
                "stale_reading_seconds must be in (0, sensor_timeout_seconds], got "
                f"{self.stale_reading_seconds}."
            )
        if not 0.0 <= self.single_sensor_confidence <= 1.0:
            raise ValueError(
                f"single_sensor_confidence must be in [0, 1], got {self.single_sensor_confidence}."
            )
        if not 0.0 <= self.agreement_confidence <= 1.0:
            raise ValueError(
                f"agreement_confidence must be in [0, 1], got {self.agreement_confidence}."
            )
        if self.baud_rate <= 0:
            raise ValueError(f"baud_rate must be positive, got {self.baud_rate}.")
        if self.simulator_tick_seconds <= 0:
            raise ValueError(
                f"simulator_tick_seconds must be positive, got {self.simulator_tick_seconds}."
            )
        if self.max_reconnect_attempts < 0:
            raise ValueError(
                f"max_reconnect_attempts must be 0 or more, got {self.max_reconnect_attempts}."
            )
        if not str(self.serial_port).strip():
            raise ValueError("serial_port must not be empty.")

    @property
    def report_output_dir(self) -> Path:
        return self.output_dir / "reports"

    @classmethod
    def from_env(cls) -> "SensorFusionConfig":
        """Build a fusion config from the environment, then the defaults above."""
        return cls(
            fusion_mode=os.getenv("EDGEVEIL_FUSION_MODE", "standard").strip().lower()
            or "standard",
            agreement_window_seconds=_env_float("EDGEVEIL_AGREEMENT_WINDOW", 3.0),
            confirmation_window_seconds=_env_float("EDGEVEIL_CONFIRM_WINDOW", 2.0),
            standard_fallback_to_single_sensor=_env_flag("EDGEVEIL_FUSION_FALLBACK", True),
            sensor_timeout_seconds=_env_float("EDGEVEIL_SENSOR_TIMEOUT", 10.0),
            stale_reading_seconds=_env_float("EDGEVEIL_STALE_READING", 5.0),
            max_future_skew_seconds=_env_float("EDGEVEIL_FUSION_MAX_SKEW", 5.0),
            camera_hold_seconds=_env_float("EDGEVEIL_CAMERA_HOLD", 10.0),
            agreement_confidence=_env_float("EDGEVEIL_FUSION_AGREEMENT_CONF", 1.0),
            single_sensor_confidence=_env_float("EDGEVEIL_FUSION_SINGLE_CONF", 0.6),
            serial_port=os.getenv("EDGEVEIL_SERIAL_PORT", "COM3").strip() or "COM3",
            baud_rate=_env_int("EDGEVEIL_SERIAL_BAUD", 115200),
            serial_timeout_seconds=_env_float("EDGEVEIL_SERIAL_TIMEOUT", 0.5),
            reconnect_interval_seconds=_env_float("EDGEVEIL_RECONNECT_INTERVAL", 2.0),
            max_reconnect_attempts=_env_int("EDGEVEIL_MAX_RECONNECTS", 0),
            simulator_tick_seconds=_env_float("EDGEVEIL_SIM_TICK", 0.1),
            simulator_duration_seconds=_env_float("EDGEVEIL_SIM_DURATION", 25.0),
            simulator_start_timestamp=os.getenv(
                "EDGEVEIL_SIM_START", "2026-01-01T00:00:00+00:00"
            ).strip()
            or "2026-01-01T00:00:00+00:00",
            output_dir=_env_path("EDGEVEIL_FUSION_OUTPUT_DIR", SENSOR_FUSION_OUTPUT_DIR),
        )


# --------------------------------------------------------------------------- #
# Module 5: event classification (rule-based, metadata only)
# --------------------------------------------------------------------------- #
EVENT_CLASSIFICATION_OUTPUT_DIR: Path = OUTPUT_DIR / "event_classification"


def _env_zone(name: str, default: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Parse a zone as four comma-separated numbers x1,y1,x2,y2."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        parts = [float(part.strip()) for part in raw.split(",")]
    except ValueError as exc:
        raise ValueError(
            f"Environment variable {name} must be four numbers like 0.25,0.2,0.75,0.95, got {raw!r}."
        ) from exc
    if len(parts) != 4:
        raise ValueError(
            f"Environment variable {name} must be four numbers like 0.25,0.2,0.75,0.95, got {raw!r}."
        )
    return parts[0], parts[1], parts[2], parts[3]


def _env_class_list(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    """Comma-separated class names. ``none`` gives an empty tuple."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    text = raw.strip().lower()
    if text in {"none", "-"}:
        return ()
    return tuple(part.strip() for part in text.split(",") if part.strip())


def _valid_clock_time(value: str) -> bool:
    from datetime import datetime as _datetime

    for pattern in ("%H:%M", "%H:%M:%S"):
        try:
            _datetime.strptime(value, pattern)
            return True
        except ValueError:
            continue
    return False


def _valid_timezone(value: str) -> bool:
    import re as _re

    text = value.strip()
    if not text:
        return False
    if text.upper() in {"UTC", "Z", "GMT"}:
        return True
    match = _re.match(r"^([+-])(\d{2}):?(\d{2})$", text)
    if match:
        hours, minutes = int(match.group(2)), int(match.group(3))
        return hours <= 23 and minutes <= 59
    try:
        from zoneinfo import ZoneInfo

        ZoneInfo(text)
        return True
    except Exception:
        return False


@dataclass(frozen=True)
class EventClassificationConfig:
    """Settings for rule-based event classification (Module 5).

    All times are in seconds. The night window is read in the configured
    timezone and may cross midnight (default 22:00 to 06:00 UTC). The doorstep
    zone defaults to a normalized rectangle (0..1 of frame width and height), so
    the same settings work at different resolutions.

    Environment variables:
        EDGEVEIL_EVENT_NIGHT_START        Night start, ``HH:MM`` (default 22:00).
        EDGEVEIL_EVENT_NIGHT_END          Night end, ``HH:MM`` (default 06:00).
        EDGEVEIL_EVENT_TIMEZONE           Timezone name or offset (default UTC).
        EDGEVEIL_EVENT_LOITER_SECONDS     Loitering threshold (default 30.0).
        EDGEVEIL_EVENT_VISITOR_DWELL      Minimum dwell for a normal visitor (default 1.0).
        EDGEVEIL_EVENT_PACKAGE_CONFIRM    Package confirmation time (default 2.0).
        EDGEVEIL_EVENT_PACKAGE_TIMEOUT    Package disappearance timeout (default 5.0).
        EDGEVEIL_EVENT_DOORSTEP_ZONE      ``x1,y1,x2,y2`` (default 0.25,0.20,0.75,0.95).
        EDGEVEIL_EVENT_ZONE_ID            Doorstep zone ID (default doorstep).
        EDGEVEIL_EVENT_ZONE_NORMALIZED    1 for 0..1 coordinates, 0 for pixels (default 1).
        EDGEVEIL_EVENT_DEDUP_WINDOW       Deduplication window in seconds (default 60.0).
        EDGEVEIL_EVENT_MIN_CONF          Minimum detector confidence (default 0.35).
        EDGEVEIL_EVENT_MIN_PERSON_OBS    Minimum person observations (default 1).
        EDGEVEIL_EVENT_MIN_PACKAGE_OBS   Minimum package observations (default 2).
        EDGEVEIL_EVENT_PERSON_ABSENCE    Gap that ends a person presence (default 3.0).
        EDGEVEIL_EVENT_SENSOR_MAX_AGE    Max age of supporting sensor context (default 5.0).
        EDGEVEIL_EVENT_PERSON_CLASSES    Person class names (default person).
        EDGEVEIL_EVENT_PACKAGE_CLASSES   Package class names; ``none`` disables packages
                                         (default package).
        EDGEVEIL_EVENT_OUTPUT_DIR        Report folder (default output/event_classification).
    """

    night_start: str = "22:00"
    night_end: str = "06:00"
    timezone: str = "UTC"
    loitering_threshold_seconds: float = 30.0
    visitor_dwell_threshold_seconds: float = 1.0
    package_confirmation_seconds: float = 2.0
    package_disappearance_timeout_seconds: float = 5.0
    doorstep_zone: tuple[float, float, float, float] = (0.25, 0.20, 0.75, 0.95)
    doorstep_zone_id: str = "doorstep"
    doorstep_zone_normalized: bool = True
    event_dedup_window_seconds: float = 60.0
    min_detection_confidence: float = 0.35
    min_person_observations: int = 1
    min_package_observations: int = 2
    person_absence_timeout_seconds: float = 3.0
    sensor_max_age_seconds: float = 5.0
    person_class_names: tuple[str, ...] = ("person",)
    package_class_names: tuple[str, ...] = ("package",)
    output_dir: Path = field(default=EVENT_CLASSIFICATION_OUTPUT_DIR)

    def __post_init__(self) -> None:
        start = str(self.night_start).strip()
        end = str(self.night_end).strip()
        if not _valid_clock_time(start):
            raise ValueError(f"night_start must be HH:MM, got {self.night_start!r}.")
        if not _valid_clock_time(end):
            raise ValueError(f"night_end must be HH:MM, got {self.night_end!r}.")
        if start == end:
            raise ValueError("night_start and night_end must differ.")
        object.__setattr__(self, "night_start", start)
        object.__setattr__(self, "night_end", end)

        tz = str(self.timezone).strip()
        if not _valid_timezone(tz):
            raise ValueError(
                f"timezone must be 'UTC', an offset like '+02:00' or an installed IANA name, "
                f"got {self.timezone!r}."
            )
        object.__setattr__(self, "timezone", tz)

        for name in (
            "loitering_threshold_seconds",
            "visitor_dwell_threshold_seconds",
            "package_confirmation_seconds",
            "package_disappearance_timeout_seconds",
            "event_dedup_window_seconds",
            "person_absence_timeout_seconds",
            "sensor_max_age_seconds",
        ):
            value = float(getattr(self, name))
            if value < 0:
                raise ValueError(f"{name} must be 0 or more, got {getattr(self, name)}.")
        if self.loitering_threshold_seconds <= 0:
            raise ValueError("loitering_threshold_seconds must be positive.")
        if self.visitor_dwell_threshold_seconds > self.loitering_threshold_seconds:
            raise ValueError(
                "visitor_dwell_threshold_seconds must not exceed loitering_threshold_seconds."
            )
        if self.package_disappearance_timeout_seconds <= 0:
            raise ValueError("package_disappearance_timeout_seconds must be positive.")
        if self.person_absence_timeout_seconds <= 0:
            raise ValueError("person_absence_timeout_seconds must be positive.")
        if self.sensor_max_age_seconds <= 0:
            raise ValueError("sensor_max_age_seconds must be positive.")

        if not 0.0 < float(self.min_detection_confidence) <= 1.0:
            raise ValueError(
                f"min_detection_confidence must be in (0, 1], got {self.min_detection_confidence}."
            )
        for name in ("min_person_observations", "min_package_observations"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be at least 1, got {getattr(self, name)}.")

        zone = tuple(float(value) for value in self.doorstep_zone)
        if len(zone) != 4:
            raise ValueError(f"doorstep_zone must be four numbers, got {self.doorstep_zone!r}.")
        x1, y1, x2, y2 = zone
        if not (x2 > x1 and y2 > y1):
            raise ValueError(
                f"doorstep_zone must have x2 > x1 and y2 > y1, got {self.doorstep_zone!r}."
            )
        if self.doorstep_zone_normalized and not (
            0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0
        ):
            raise ValueError(
                "Normalized doorstep_zone values must be in [0, 1] with x1 < x2 and y1 < y2, "
                f"got {self.doorstep_zone!r}."
            )
        object.__setattr__(self, "doorstep_zone", zone)
        zone_id = str(self.doorstep_zone_id).strip()
        if not zone_id:
            raise ValueError("doorstep_zone_id must not be empty.")
        object.__setattr__(self, "doorstep_zone_id", zone_id)
        object.__setattr__(self, "doorstep_zone_normalized", bool(self.doorstep_zone_normalized))

        person_classes = tuple(
            str(name).strip().lower() for name in self.person_class_names if str(name).strip()
        )
        if not person_classes:
            raise ValueError("person_class_names must contain at least one class name.")
        package_classes = tuple(
            str(name).strip().lower() for name in self.package_class_names if str(name).strip()
        )
        object.__setattr__(self, "person_class_names", person_classes)
        object.__setattr__(self, "package_class_names", package_classes)

    @property
    def report_output_dir(self) -> Path:
        return self.output_dir / "reports"

    @property
    def package_detection_enabled(self) -> bool:
        """True only when explicit package class names are configured."""
        return bool(self.package_class_names)

    @classmethod
    def from_env(cls) -> "EventClassificationConfig":
        """Build an event config from the environment, then the defaults above."""
        return cls(
            night_start=os.getenv("EDGEVEIL_EVENT_NIGHT_START", "22:00").strip() or "22:00",
            night_end=os.getenv("EDGEVEIL_EVENT_NIGHT_END", "06:00").strip() or "06:00",
            timezone=os.getenv("EDGEVEIL_EVENT_TIMEZONE", "UTC").strip() or "UTC",
            loitering_threshold_seconds=_env_float("EDGEVEIL_EVENT_LOITER_SECONDS", 30.0),
            visitor_dwell_threshold_seconds=_env_float("EDGEVEIL_EVENT_VISITOR_DWELL", 1.0),
            package_confirmation_seconds=_env_float("EDGEVEIL_EVENT_PACKAGE_CONFIRM", 2.0),
            package_disappearance_timeout_seconds=_env_float("EDGEVEIL_EVENT_PACKAGE_TIMEOUT", 5.0),
            doorstep_zone=_env_zone(
                "EDGEVEIL_EVENT_DOORSTEP_ZONE", (0.25, 0.20, 0.75, 0.95)
            ),
            doorstep_zone_id=os.getenv("EDGEVEIL_EVENT_ZONE_ID", "doorstep").strip() or "doorstep",
            doorstep_zone_normalized=_env_flag("EDGEVEIL_EVENT_ZONE_NORMALIZED", True),
            event_dedup_window_seconds=_env_float("EDGEVEIL_EVENT_DEDUP_WINDOW", 60.0),
            min_detection_confidence=_env_float("EDGEVEIL_EVENT_MIN_CONF", 0.35),
            min_person_observations=_env_int("EDGEVEIL_EVENT_MIN_PERSON_OBS", 1),
            min_package_observations=_env_int("EDGEVEIL_EVENT_MIN_PACKAGE_OBS", 2),
            person_absence_timeout_seconds=_env_float("EDGEVEIL_EVENT_PERSON_ABSENCE", 3.0),
            sensor_max_age_seconds=_env_float("EDGEVEIL_EVENT_SENSOR_MAX_AGE", 5.0),
            person_class_names=_env_class_list("EDGEVEIL_EVENT_PERSON_CLASSES", ("person",)),
            package_class_names=_env_class_list("EDGEVEIL_EVENT_PACKAGE_CLASSES", ("package",)),
            output_dir=_env_path("EDGEVEIL_EVENT_OUTPUT_DIR", EVENT_CLASSIFICATION_OUTPUT_DIR),
        )


# --------------------------------------------------------------------------- #
# Module 6: explainable risk scoring (deterministic, metadata only)
# --------------------------------------------------------------------------- #
RISK_SCORING_OUTPUT_DIR: Path = OUTPUT_DIR / "risk_scoring"

RISK_EVENT_TYPE_NAMES: tuple[str, ...] = (
    "NORMAL_VISITOR",
    "NIGHT_TIME_PRESENCE",
    "DOORSTEP_LOITERING",
    "PACKAGE_DELIVERED",
    "PACKAGE_REMOVED",
    "UNKNOWN_ACTIVITY",
)

# Starting weights. These are design parameters, not measured probabilities.
DEFAULT_RISK_EVENT_BASE_WEIGHTS: dict[str, float] = {
    "NORMAL_VISITOR": 5.0,
    "NIGHT_TIME_PRESENCE": 35.0,
    "DOORSTEP_LOITERING": 40.0,
    "PACKAGE_DELIVERED": 10.0,
    "PACKAGE_REMOVED": 45.0,
    "UNKNOWN_ACTIVITY": 15.0,
}

# (minimum observed dwell in seconds, adjustment). The highest qualifying band wins.
DEFAULT_RISK_LOITERING_BANDS: tuple[tuple[float, float], ...] = (
    (30.0, 5.0),
    (60.0, 10.0),
    (120.0, 20.0),
)

RISK_AWAY_MODES: frozenset[str] = frozenset({"unknown", "home", "away"})
RISK_DUPLICATE_POLICIES: frozenset[str] = frozenset(
    {"return_existing", "reassess_without_repeat"}
)
RISK_UNCERTAINTY_POLICIES: frozenset[str] = frozenset(
    {"flag_only", "cap_score", "reduce"}
)


def _risk_env_choice(name: str, default: str, choices: frozenset[str]) -> str:
    raw = os.getenv(name)
    text = default if raw is None or not raw.strip() else raw.strip().lower()
    if text not in choices:
        raise ValueError(
            f"Environment variable {name} must be one of {sorted(choices)}, got {raw!r}."
        )
    return text


def _risk_env_bands(
    name: str, default: tuple[tuple[float, float], ...]
) -> tuple[tuple[float, float], ...]:
    """Parse bands like ``30:5,60:10,120:20``. ``none`` gives an empty tuple."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    text = raw.strip().lower()
    if text in {"none", "-"}:
        return ()
    bands: list[tuple[float, float]] = []
    for part in text.split(","):
        item = part.strip()
        pieces = item.split(":")
        if len(pieces) != 2:
            raise ValueError(
                f"Environment variable {name} must look like 30:5,60:10,120:20, got {raw!r}."
            )
        try:
            bands.append((float(pieces[0].strip()), float(pieces[1].strip())))
        except ValueError as exc:
            raise ValueError(
                f"Environment variable {name} must contain numbers, got {raw!r}."
            ) from exc
    return tuple(bands)


@dataclass(frozen=True)
class RiskScoringConfig:
    """Settings for explainable risk scoring (Module 6).

    Risk scores are configurable heuristic scores, not statistically calibrated
    probabilities or guarantees of danger. Every base weight and contextual
    adjustment can be changed here or with an environment variable.

    Categories cover every integer score without overlap or gaps:
        LOW      0 .. low_max_score
        MODERATE low_max_score + 1 .. moderate_max_score
        HIGH     moderate_max_score + 1 .. high_max_score
        CRITICAL high_max_score + 1 .. max_score

    Environment variables:
        EDGEVEIL_RISK_OUTPUT_DIR             Report folder (default output/risk_scoring).
        EDGEVEIL_RISK_WEIGHT_<EVENT>         Base weight, e.g. EDGEVEIL_RISK_WEIGHT_NIGHT_TIME_PRESENCE.
        EDGEVEIL_RISK_MAX_SCORE              Upper score bound, 1-100 (default 100).
        EDGEVEIL_RISK_LOW_MAX                LOW upper bound (default 24).
        EDGEVEIL_RISK_MODERATE_MAX           MODERATE upper bound (default 49).
        EDGEVEIL_RISK_HIGH_MAX               HIGH upper bound (default 74).
        EDGEVEIL_RISK_NIGHT_START            Night start HH:MM (default 22:00).
        EDGEVEIL_RISK_NIGHT_END              Night end HH:MM (default 06:00).
        EDGEVEIL_RISK_TIMEZONE               Timezone name or offset (default UTC).
        EDGEVEIL_RISK_NIGHT_ADJ              Night-time adjustment (default 10).
        EDGEVEIL_RISK_LOITER_BANDS           Bands like 30:5,60:10,120:20 (or none).
        EDGEVEIL_RISK_SENSOR_ADJ             Sensor confirmation adjustment (default 5).
        EDGEVEIL_RISK_REPEAT_ADJ             Repeated activity adjustment (default 5).
        EDGEVEIL_RISK_REPEAT_WINDOW          Repeated activity window in seconds (default 300).
        EDGEVEIL_RISK_HISTORY_MAX            Maximum history entries (default 500).
        EDGEVEIL_RISK_AWAY_MODE              unknown, home or away (default unknown).
        EDGEVEIL_RISK_AWAY_ADJ               Away-mode adjustment (default 15).
        EDGEVEIL_RISK_PACKAGE_DELIVERED_ADJ  Package delivered adjustment (default 0).
        EDGEVEIL_RISK_PACKAGE_REMOVED_ADJ    Package removed adjustment (default 5).
        EDGEVEIL_RISK_DUPLICATE_POLICY       return_existing or reassess_without_repeat.
        EDGEVEIL_RISK_UNCERTAINTY_POLICY     flag_only, cap_score or reduce (default cap_score).
        EDGEVEIL_RISK_UNCERTAINTY_CAP        Score cap for cap_score (default 40).
        EDGEVEIL_RISK_UNCERTAINTY_REDUCTION  Reduction for reduce policy (default 10).
        EDGEVEIL_RISK_MIN_CONFIDENCE         Low-confidence threshold, 0 disables (default 0.35).
        EDGEVEIL_RISK_POLICY_VERSION         Policy version text (default 1.0).
    """

    event_base_weights: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_RISK_EVENT_BASE_WEIGHTS)
    )
    low_max_score: int = 24
    moderate_max_score: int = 49
    high_max_score: int = 74
    max_score: int = 100
    night_adjustment: float = 10.0
    night_start: str = "22:00"
    night_end: str = "06:00"
    timezone: str = "UTC"
    loitering_duration_bands: tuple[tuple[float, float], ...] = DEFAULT_RISK_LOITERING_BANDS
    sensor_confirmation_adjustment: float = 5.0
    repeated_activity_adjustment: float = 5.0
    repeated_activity_window_seconds: float = 300.0
    history_max_entries: int = 500
    away_mode: str = "unknown"
    away_mode_adjustment: float = 15.0
    package_delivered_adjustment: float = 0.0
    package_removed_adjustment: float = 5.0
    duplicate_event_policy: str = "return_existing"
    uncertainty_policy: str = "cap_score"
    uncertainty_score_cap: float = 40.0
    uncertainty_reduction: float = 10.0
    low_confidence_threshold: float = 0.35
    policy_version: str = "1.0"
    output_dir: Path = field(default=RISK_SCORING_OUTPUT_DIR)

    def __post_init__(self) -> None:
        # Base weights: all six event types, no unknown keys, finite 0-100.
        if not isinstance(self.event_base_weights, dict):
            raise ValueError("event_base_weights must be a mapping of event type to weight.")
        weights: dict[str, float] = {}
        for raw_name, raw_value in self.event_base_weights.items():
            name = str(raw_name).strip().upper()
            if name not in RISK_EVENT_TYPE_NAMES:
                raise ValueError(
                    f"Unknown event type {raw_name!r} in event_base_weights. "
                    f"Use only: {', '.join(RISK_EVENT_TYPE_NAMES)}."
                )
            if isinstance(raw_value, bool):
                raise ValueError(f"Base weight for {name} must be a number, not a bool.")
            try:
                value = float(raw_value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Base weight for {name} must be a number.") from exc
            if not math.isfinite(value) or not 0.0 <= value <= 100.0:
                raise ValueError(
                    f"Base weight for {name} must be finite and in [0, 100], got {raw_value!r}."
                )
            weights[name] = value
        missing = [name for name in RISK_EVENT_TYPE_NAMES if name not in weights]
        if missing:
            raise ValueError(
                "event_base_weights is missing event type(s): " + ", ".join(missing) + "."
            )
        object.__setattr__(
            self, "event_base_weights", {name: weights[name] for name in RISK_EVENT_TYPE_NAMES}
        )

        # Category bounds: integer, contiguous, ending at max_score (<= 100).
        for name in (
            "low_max_score",
            "moderate_max_score",
            "high_max_score",
            "max_score",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer, got {value!r}.")
        if not 1 <= self.max_score <= 100:
            raise ValueError(f"max_score must be in [1, 100], got {self.max_score}.")
        if self.low_max_score < 0:
            raise ValueError(
                f"low_max_score must be 0 or more, got {self.low_max_score}."
            )
        if not self.low_max_score < self.moderate_max_score < self.high_max_score < self.max_score:
            raise ValueError(
                "Risk thresholds must be strictly increasing and end below max_score: "
                "0 <= low_max_score < moderate_max_score < high_max_score < max_score. "
                f"Got {self.low_max_score}, {self.moderate_max_score}, "
                f"{self.high_max_score}, {self.max_score}."
            )

        # Night window.
        start = str(self.night_start).strip()
        end = str(self.night_end).strip()
        if not _valid_clock_time(start):
            raise ValueError(f"night_start must be HH:MM, got {self.night_start!r}.")
        if not _valid_clock_time(end):
            raise ValueError(f"night_end must be HH:MM, got {self.night_end!r}.")
        if start == end:
            raise ValueError("night_start and night_end must differ.")
        object.__setattr__(self, "night_start", start)
        object.__setattr__(self, "night_end", end)
        tz = str(self.timezone).strip()
        if not _valid_timezone(tz):
            raise ValueError(
                "timezone must be 'UTC', an offset like '+02:00' or an installed "
                f"IANA name, got {self.timezone!r}."
            )
        object.__setattr__(self, "timezone", tz)

        # Adjustments must be finite and inside a documented safety range.
        adjustment_fields = (
            "night_adjustment",
            "sensor_confirmation_adjustment",
            "repeated_activity_adjustment",
            "away_mode_adjustment",
            "package_delivered_adjustment",
            "package_removed_adjustment",
        )
        for name in adjustment_fields:
            value = getattr(self, name)
            if isinstance(value, bool):
                raise ValueError(f"{name} must be a number, not a bool.")
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} must be a number.") from exc
            if not math.isfinite(number) or not -100.0 <= number <= 100.0:
                raise ValueError(
                    f"{name} must be finite and in [-100, 100], got {value!r}."
                )
            object.__setattr__(self, name, number)

        # Loitering bands: increasing minimum dwell and finite adjustments.
        try:
            raw_bands = list(self.loitering_duration_bands)
        except TypeError as exc:
            raise ValueError("loitering_duration_bands must be a sequence of pairs.") from exc
        bands: list[tuple[float, float]] = []
        previous_min = -1.0
        for item in raw_bands:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError(
                    "Each loitering_duration_bands entry must be (minimum_seconds, adjustment), "
                    f"got {item!r}."
                )
            minimum, adjustment = item
            if isinstance(minimum, bool) or isinstance(adjustment, bool):
                raise ValueError("loitering_duration_bands values must be numbers, not bools.")
            try:
                minimum_float = float(minimum)
                adjustment_float = float(adjustment)
            except (TypeError, ValueError) as exc:
                raise ValueError("loitering_duration_bands values must be numbers.") from exc
            if not math.isfinite(minimum_float) or minimum_float < 0.0:
                raise ValueError(
                    "loitering_duration_bands minimum dwell must be finite and 0 or more, "
                    f"got {minimum!r}."
                )
            if not math.isfinite(adjustment_float) or not -100.0 <= adjustment_float <= 100.0:
                raise ValueError(
                    "loitering_duration_bands adjustment must be finite and in [-100, 100], "
                    f"got {adjustment!r}."
                )
            if minimum_float <= previous_min:
                raise ValueError(
                    "loitering_duration_bands minimum dwell values must be strictly increasing."
                )
            previous_min = minimum_float
            bands.append((minimum_float, adjustment_float))
        object.__setattr__(self, "loitering_duration_bands", tuple(bands))

        if float(self.repeated_activity_window_seconds) <= 0.0:
            raise ValueError("repeated_activity_window_seconds must be positive.")
        object.__setattr__(
            self, "repeated_activity_window_seconds", float(self.repeated_activity_window_seconds)
        )
        if isinstance(self.history_max_entries, bool) or int(self.history_max_entries) < 1:
            raise ValueError(
                f"history_max_entries must be at least 1, got {self.history_max_entries!r}."
            )
        object.__setattr__(self, "history_max_entries", int(self.history_max_entries))

        away = str(self.away_mode).strip().lower()
        if away not in RISK_AWAY_MODES:
            raise ValueError(
                f"away_mode must be one of {sorted(RISK_AWAY_MODES)}, got {self.away_mode!r}."
            )
        object.__setattr__(self, "away_mode", away)

        duplicate_policy = str(self.duplicate_event_policy).strip().lower()
        if duplicate_policy not in RISK_DUPLICATE_POLICIES:
            raise ValueError(
                "duplicate_event_policy must be one of "
                f"{sorted(RISK_DUPLICATE_POLICIES)}, got {self.duplicate_event_policy!r}."
            )
        object.__setattr__(self, "duplicate_event_policy", duplicate_policy)

        uncertainty_policy = str(self.uncertainty_policy).strip().lower()
        if uncertainty_policy not in RISK_UNCERTAINTY_POLICIES:
            raise ValueError(
                "uncertainty_policy must be one of "
                f"{sorted(RISK_UNCERTAINTY_POLICIES)}, got {self.uncertainty_policy!r}."
            )
        object.__setattr__(self, "uncertainty_policy", uncertainty_policy)

        for name in ("uncertainty_score_cap", "uncertainty_reduction"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not 0.0 <= value <= 100.0:
                raise ValueError(f"{name} must be finite and in [0, 100], got {value!r}.")
            object.__setattr__(self, name, value)

        threshold = float(self.low_confidence_threshold)
        if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError(
                "low_confidence_threshold must be finite and in [0, 1], "
                f"got {self.low_confidence_threshold!r}."
            )
        object.__setattr__(self, "low_confidence_threshold", threshold)

        policy_version = str(self.policy_version).strip()
        if not policy_version:
            raise ValueError("policy_version must not be empty.")
        object.__setattr__(self, "policy_version", policy_version)

    @property
    def report_output_dir(self) -> Path:
        return self.output_dir / "reports"

    def event_weight(self, event_type: Any) -> float:
        """Configured base weight for an event type name."""
        name = str(event_type).strip().upper()
        if name not in self.event_base_weights:
            raise ValueError(f"Unknown event type {event_type!r}.")
        return float(self.event_base_weights[name])

    def category_for_score(self, score: Any) -> str:
        """Return LOW, MODERATE, HIGH or CRITICAL for a score in [0, max_score]."""
        value = float(score)
        if not 0.0 <= value <= float(self.max_score):
            raise ValueError(
                f"score must be in [0, {self.max_score}], got {score!r}."
            )
        if value <= self.low_max_score:
            return "LOW"
        if value <= self.moderate_max_score:
            return "MODERATE"
        if value <= self.high_max_score:
            return "HIGH"
        return "CRITICAL"

    @classmethod
    def from_env(cls) -> "RiskScoringConfig":
        """Build a risk config from the environment, then from the defaults above."""
        weights = {
            name: _env_float(
                f"EDGEVEIL_RISK_WEIGHT_{name}", DEFAULT_RISK_EVENT_BASE_WEIGHTS[name]
            )
            for name in RISK_EVENT_TYPE_NAMES
        }
        return cls(
            event_base_weights=weights,
            low_max_score=_env_int("EDGEVEIL_RISK_LOW_MAX", 24),
            moderate_max_score=_env_int("EDGEVEIL_RISK_MODERATE_MAX", 49),
            high_max_score=_env_int("EDGEVEIL_RISK_HIGH_MAX", 74),
            max_score=_env_int("EDGEVEIL_RISK_MAX_SCORE", 100),
            night_adjustment=_env_float("EDGEVEIL_RISK_NIGHT_ADJ", 10.0),
            night_start=os.getenv("EDGEVEIL_RISK_NIGHT_START", "22:00").strip() or "22:00",
            night_end=os.getenv("EDGEVEIL_RISK_NIGHT_END", "06:00").strip() or "06:00",
            timezone=os.getenv("EDGEVEIL_RISK_TIMEZONE", "UTC").strip() or "UTC",
            loitering_duration_bands=_risk_env_bands(
                "EDGEVEIL_RISK_LOITER_BANDS", DEFAULT_RISK_LOITERING_BANDS
            ),
            sensor_confirmation_adjustment=_env_float("EDGEVEIL_RISK_SENSOR_ADJ", 5.0),
            repeated_activity_adjustment=_env_float("EDGEVEIL_RISK_REPEAT_ADJ", 5.0),
            repeated_activity_window_seconds=_env_float("EDGEVEIL_RISK_REPEAT_WINDOW", 300.0),
            history_max_entries=_env_int("EDGEVEIL_RISK_HISTORY_MAX", 500),
            away_mode=_risk_env_choice("EDGEVEIL_RISK_AWAY_MODE", "unknown", RISK_AWAY_MODES),
            away_mode_adjustment=_env_float("EDGEVEIL_RISK_AWAY_ADJ", 15.0),
            package_delivered_adjustment=_env_float("EDGEVEIL_RISK_PACKAGE_DELIVERED_ADJ", 0.0),
            package_removed_adjustment=_env_float("EDGEVEIL_RISK_PACKAGE_REMOVED_ADJ", 5.0),
            duplicate_event_policy=_risk_env_choice(
                "EDGEVEIL_RISK_DUPLICATE_POLICY", "return_existing", RISK_DUPLICATE_POLICIES
            ),
            uncertainty_policy=_risk_env_choice(
                "EDGEVEIL_RISK_UNCERTAINTY_POLICY", "cap_score", RISK_UNCERTAINTY_POLICIES
            ),
            uncertainty_score_cap=_env_float("EDGEVEIL_RISK_UNCERTAINTY_CAP", 40.0),
            uncertainty_reduction=_env_float("EDGEVEIL_RISK_UNCERTAINTY_REDUCTION", 10.0),
            low_confidence_threshold=_env_float("EDGEVEIL_RISK_MIN_CONFIDENCE", 0.35),
            policy_version=os.getenv("EDGEVEIL_RISK_POLICY_VERSION", "1.0").strip() or "1.0",
            output_dir=_env_path("EDGEVEIL_RISK_OUTPUT_DIR", RISK_SCORING_OUTPUT_DIR),
        )


# --------------------------------------------------------------------------- #
# Module 7: backend REST API (metadata only)
# --------------------------------------------------------------------------- #
API_DEFAULT_HOST: str = "127.0.0.1"
API_DEFAULT_PORT: int = 5000
API_DEFAULT_MAX_BODY_BYTES: int = 65536


@dataclass(frozen=True)
class ApiConfig:
    """Settings for the EdgeVeil backend API (Module 7).

    The API is metadata only. It stores no camera frames and sends no camera
    frames. The request body limit is small for that reason.

    Environment variables:
        EDGEVEIL_API_HOST            Bind address (default: 127.0.0.1).
        EDGEVEIL_API_PORT            Port, 1 - 65535 (default: 5000).
        EDGEVEIL_API_MAX_BODY_BYTES  Maximum JSON body in bytes (default: 65536).
    """

    host: str = API_DEFAULT_HOST
    port: int = API_DEFAULT_PORT
    max_request_bytes: int = API_DEFAULT_MAX_BODY_BYTES

    def __post_init__(self) -> None:
        host = str(self.host).strip()
        if not host:
            raise ValueError("host must not be empty.")
        object.__setattr__(self, "host", host)
        if isinstance(self.port, bool) or not isinstance(self.port, int):
            raise ValueError(f"port must be an integer, got {self.port!r}.")
        if not 1 <= self.port <= 65535:
            raise ValueError(f"port must be in [1, 65535], got {self.port}.")
        if (
            isinstance(self.max_request_bytes, bool)
            or not isinstance(self.max_request_bytes, int)
            or self.max_request_bytes < 1
        ):
            raise ValueError(
                "max_request_bytes must be a positive integer, "
                f"got {self.max_request_bytes!r}."
            )

    @classmethod
    def from_env(cls) -> "ApiConfig":
        """Build an API config from the environment, then the defaults above."""
        return cls(
            host=os.getenv("EDGEVEIL_API_HOST", API_DEFAULT_HOST).strip() or API_DEFAULT_HOST,
            port=_env_int("EDGEVEIL_API_PORT", API_DEFAULT_PORT),
            max_request_bytes=_env_int(
                "EDGEVEIL_API_MAX_BODY_BYTES", API_DEFAULT_MAX_BODY_BYTES
            ),
        )


# --------------------------------------------------------------------------- #
# Module 8: SQLite database management
# --------------------------------------------------------------------------- #
DATABASE_DIR: Path = AI_ENGINE_DIR / "data"
DEFAULT_DATABASE_NAME: str = "edgeveil.db"
DEFAULT_DATABASE_PATH: Path = DATABASE_DIR / DEFAULT_DATABASE_NAME


@dataclass(frozen=True)
class DatabaseConfig:
    """Settings for the local SQLite database (Module 8).

    SQLite is in the Python standard library, so no extra package is needed.
    The database file holds metadata only: event records, risk assessments,
    system settings and audit metadata. Raw camera frames are never stored.

    Environment variables:
        EDGEVEIL_DATABASE_PATH        SQLite file (default: data/edgeveil.db).
        EDGEVEIL_DATABASE_TIMEOUT_MS  Busy timeout in milliseconds (default: 5000).
    """

    database_path: Path = DEFAULT_DATABASE_PATH
    busy_timeout_ms: int = 5000

    def __post_init__(self) -> None:
        path = Path(self.database_path).expanduser()
        if not str(path).strip():
            raise ValueError("database_path must not be empty.")
        object.__setattr__(self, "database_path", path)
        if isinstance(self.busy_timeout_ms, bool) or not isinstance(
            self.busy_timeout_ms, int
        ):
            raise ValueError(
                f"busy_timeout_ms must be an integer, got {self.busy_timeout_ms!r}."
            )
        if self.busy_timeout_ms < 0:
            raise ValueError(
                f"busy_timeout_ms must be 0 or more, got {self.busy_timeout_ms}."
            )

    @classmethod
    def from_env(cls) -> "DatabaseConfig":
        """Build a database config from the environment, then the defaults above."""
        return cls(
            database_path=_env_path("EDGEVEIL_DATABASE_PATH", DEFAULT_DATABASE_PATH),
            busy_timeout_ms=_env_int("EDGEVEIL_DATABASE_TIMEOUT_MS", 5000),
        )


# --------------------------------------------------------------------------- #
# Module 9: MQTT communication (metadata only)
# --------------------------------------------------------------------------- #
MQTT_DEFAULT_HOST: str = "127.0.0.1"
MQTT_DEFAULT_PORT: int = 1883
MQTT_DEFAULT_QOS: int = 1
MQTT_DEFAULT_TOPIC_PREFIX: str = "edgeveil"


@dataclass(frozen=True)
class MqttConfig:
    """Settings for MQTT communication (Module 9).

    Only metadata is published and received. Raw camera frames are never sent.
    Broker address, port, topics, QoS and TLS are configurable.

    Environment variables:
        EDGEVEIL_MQTT_HOST              Broker address (default: 127.0.0.1).
        EDGEVEIL_MQTT_PORT              Broker port (default: 1883).
        EDGEVEIL_MQTT_CLIENT_ID         Client ID (default: edgeveil-ai-engine).
        EDGEVEIL_MQTT_USERNAME          Optional user name.
        EDGEVEIL_MQTT_PASSWORD          Optional password.
        EDGEVEIL_MQTT_KEEPALIVE         Keepalive in seconds (default: 60).
        EDGEVEIL_MQTT_QOS               QoS 0, 1 or 2 (default: 1).
        EDGEVEIL_MQTT_TOPIC_PREFIX      Topic prefix (default: edgeveil).
        EDGEVEIL_MQTT_TOPIC_EVENTS      Override event topic.
        EDGEVEIL_MQTT_TOPIC_RISK_ALERTS Override risk-alert topic.
        EDGEVEIL_MQTT_TOPIC_SENSOR_PIR  Override PIR sensor topic.
        EDGEVEIL_MQTT_TOPIC_SENSOR_MMWAVE Override mmWave sensor topic.
        EDGEVEIL_MQTT_TOPIC_COMMANDS   Override command topic.
        EDGEVEIL_MQTT_TOPIC_STATUS      Override system status topic.
        EDGEVEIL_MQTT_TOPIC_DEVICE_HEALTH Override device health topic.
        EDGEVEIL_MQTT_RECONNECT_MIN_DELAY  Minimum reconnect delay in seconds (default 1.0).
        EDGEVEIL_MQTT_RECONNECT_MAX_DELAY  Maximum reconnect delay in seconds (default 30.0).
        EDGEVEIL_MQTT_TLS              1 turns on MQTT over TLS (default: 0).
        EDGEVEIL_MQTT_TLS_CA_CERTS     CA certificate file.
        EDGEVEIL_MQTT_TLS_CERTFILE     Client certificate file.
        EDGEVEIL_MQTT_TLS_KEYFILE      Client key file.
        EDGEVEIL_MQTT_TLS_INSECURE     1 skips host name checks (default: 0).
        EDGEVEIL_MQTT_MAX_MESSAGE_BYTES Maximum message size in bytes (default 65536).
    """

    broker_host: str = MQTT_DEFAULT_HOST
    broker_port: int = MQTT_DEFAULT_PORT
    client_id: str = "edgeveil-ai-engine"
    username: str = ""
    password: str = ""
    keepalive_seconds: int = 60
    qos: int = MQTT_DEFAULT_QOS
    topic_prefix: str = MQTT_DEFAULT_TOPIC_PREFIX
    topic_events: str = ""
    topic_risk_alerts: str = ""
    topic_sensor_pir: str = ""
    topic_sensor_mmwave: str = ""
    topic_commands: str = ""
    topic_system_status: str = ""
    topic_device_health: str = ""
    reconnect_min_delay: float = 1.0
    reconnect_max_delay: float = 30.0
    tls_enabled: bool = False
    tls_ca_certs: Optional[Path] = None
    tls_certfile: Optional[Path] = None
    tls_keyfile: Optional[Path] = None
    tls_insecure: bool = False
    max_message_bytes: int = 65536

    def __post_init__(self) -> None:
        host = str(self.broker_host).strip()
        if not host:
            raise ValueError("broker_host must not be empty.")
        object.__setattr__(self, "broker_host", host)
        if isinstance(self.broker_port, bool) or not isinstance(self.broker_port, int):
            raise ValueError(f"broker_port must be an integer, got {self.broker_port!r}.")
        if not 1 <= self.broker_port <= 65535:
            raise ValueError(f"broker_port must be in [1, 65535], got {self.broker_port}.")
        client_id = str(self.client_id).strip()
        if not client_id:
            raise ValueError("client_id must not be empty.")
        object.__setattr__(self, "client_id", client_id)
        if isinstance(self.keepalive_seconds, bool) or not isinstance(
            self.keepalive_seconds, int
        ):
            raise ValueError(
                f"keepalive_seconds must be an integer, got {self.keepalive_seconds!r}."
            )
        if not 1 <= self.keepalive_seconds <= 3600:
            raise ValueError(
                f"keepalive_seconds must be in [1, 3600], got {self.keepalive_seconds}."
            )
        if isinstance(self.qos, bool) or self.qos not in (0, 1, 2):
            raise ValueError(f"qos must be 0, 1 or 2, got {self.qos!r}.")
        prefix = str(self.topic_prefix).strip().strip("/")
        if not prefix or any(char in prefix for char in "+#\x00"):
            raise ValueError(
                f"topic_prefix must be a non-empty topic without wildcards, got {self.topic_prefix!r}."
            )
        object.__setattr__(self, "topic_prefix", prefix)
        for name in (
            "topic_events",
            "topic_risk_alerts",
            "topic_sensor_pir",
            "topic_sensor_mmwave",
            "topic_commands",
            "topic_system_status",
            "topic_device_health",
        ):
            value = getattr(self, name)
            if value:
                text = str(value).strip().strip("/")
                if not text or any(char in text for char in "+#\x00"):
                    raise ValueError(
                        f"{name} must be a topic without wildcards, got {value!r}."
                    )
                object.__setattr__(self, name, text)
        for name in ("reconnect_min_delay", "reconnect_max_delay"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be a positive number, got {getattr(self, name)!r}.")
            object.__setattr__(self, name, value)
        if self.reconnect_max_delay < self.reconnect_min_delay:
            raise ValueError("reconnect_max_delay must not be less than reconnect_min_delay.")
        for name in ("tls_ca_certs", "tls_certfile", "tls_keyfile"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, Path(value).expanduser())
        if isinstance(self.max_message_bytes, bool) or not isinstance(
            self.max_message_bytes, int
        ):
            raise ValueError(
                f"max_message_bytes must be an integer, got {self.max_message_bytes!r}."
            )
        if not 256 <= self.max_message_bytes <= 16 * 1024 * 1024:
            raise ValueError(
                "max_message_bytes must be in [256, 16777216], "
                f"got {self.max_message_bytes}."
            )

    @classmethod
    def from_env(cls) -> "MqttConfig":
        """Build an MQTT config from the environment, then the defaults above."""
        return cls(
            broker_host=os.getenv("EDGEVEIL_MQTT_HOST", MQTT_DEFAULT_HOST).strip()
            or MQTT_DEFAULT_HOST,
            broker_port=_env_int("EDGEVEIL_MQTT_PORT", MQTT_DEFAULT_PORT),
            client_id=os.getenv("EDGEVEIL_MQTT_CLIENT_ID", "edgeveil-ai-engine").strip()
            or "edgeveil-ai-engine",
            username=os.getenv("EDGEVEIL_MQTT_USERNAME", "").strip(),
            password=os.getenv("EDGEVEIL_MQTT_PASSWORD", ""),
            keepalive_seconds=_env_int("EDGEVEIL_MQTT_KEEPALIVE", 60),
            qos=_env_int("EDGEVEIL_MQTT_QOS", MQTT_DEFAULT_QOS),
            topic_prefix=os.getenv("EDGEVEIL_MQTT_TOPIC_PREFIX", MQTT_DEFAULT_TOPIC_PREFIX),
            topic_events=os.getenv("EDGEVEIL_MQTT_TOPIC_EVENTS", "").strip(),
            topic_risk_alerts=os.getenv("EDGEVEIL_MQTT_TOPIC_RISK_ALERTS", "").strip(),
            topic_sensor_pir=os.getenv("EDGEVEIL_MQTT_TOPIC_SENSOR_PIR", "").strip(),
            topic_sensor_mmwave=os.getenv("EDGEVEIL_MQTT_TOPIC_SENSOR_MMWAVE", "").strip(),
            topic_commands=os.getenv("EDGEVEIL_MQTT_TOPIC_COMMANDS", "").strip(),
            topic_system_status=os.getenv("EDGEVEIL_MQTT_TOPIC_STATUS", "").strip(),
            topic_device_health=os.getenv("EDGEVEIL_MQTT_TOPIC_DEVICE_HEALTH", "").strip(),
            reconnect_min_delay=_env_float("EDGEVEIL_MQTT_RECONNECT_MIN_DELAY", 1.0),
            reconnect_max_delay=_env_float("EDGEVEIL_MQTT_RECONNECT_MAX_DELAY", 30.0),
            tls_enabled=_env_flag("EDGEVEIL_MQTT_TLS", False),
            tls_ca_certs=(
                _env_path("EDGEVEIL_MQTT_TLS_CA_CERTS", AI_ENGINE_DIR / "ca.crt")
                if os.getenv("EDGEVEIL_MQTT_TLS_CA_CERTS", "").strip()
                else None
            ),
            tls_certfile=(
                _env_path("EDGEVEIL_MQTT_TLS_CERTFILE", AI_ENGINE_DIR / "client.crt")
                if os.getenv("EDGEVEIL_MQTT_TLS_CERTFILE", "").strip()
                else None
            ),
            tls_keyfile=(
                _env_path("EDGEVEIL_MQTT_TLS_KEYFILE", AI_ENGINE_DIR / "client.key")
                if os.getenv("EDGEVEIL_MQTT_TLS_KEYFILE", "").strip()
                else None
            ),
            tls_insecure=_env_flag("EDGEVEIL_MQTT_TLS_INSECURE", False),
            max_message_bytes=_env_int("EDGEVEIL_MQTT_MAX_MESSAGE_BYTES", 65536),
        )
