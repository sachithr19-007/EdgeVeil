"""Unit tests for the tracking pipeline (EdgeVeil Module 3).

The pipeline tests use a scripted Module 1 backend and a fake Module 2 face
backend, so they need no model download. They write real MP4 files and check the
saved frames, the metadata and the privacy masking.

Real face masks and real YOLO detections are checked by the manual steps in the
README. Do not read tracking accuracy from these synthetic tests.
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

from config import DetectionConfig, PrivacyConfig, TrackingConfig  # noqa: E402
from detection import Detector  # noqa: E402
from detection.detection_utils import InputFileError, UnsupportedInputError  # noqa: E402
from detection.detector import DetectionBackend, RawDetection  # noqa: E402
from privacy.face_detector import FaceDetector, FaceDetectorBackend, RawFace  # noqa: E402
from tracking.tracking_processor import TrackingProcessor  # noqa: E402

FACE_BOX = (30.0, 30.0, 70.0, 80.0)
PERSON_BOX = ("person", 0.9, 20, 20, 70, 110)


class ScriptedDetectionBackend(DetectionBackend):
    """Returns a fixed list of detections per call, then repeats the last list."""

    def __init__(self, script: list[list[tuple[str, float, int, int, int, int]]]) -> None:
        self.script = script
        self.calls = 0

    @property
    def name(self) -> str:
        return "fake/detection-model"

    def predict(self, image: np.ndarray, config: DetectionConfig) -> list[RawDetection]:
        boxes = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        return [RawDetection(cls, conf, x1, y1, x2, y2) for cls, conf, x1, y1, x2, y2 in boxes]

    def warm_up(self, config: DetectionConfig) -> None:
        return None

    def close(self) -> None:
        return None


class FakeFaceBackend(FaceDetectorBackend):
    """Returns one face on detection calls and none on residual checks."""

    def __init__(self, boxes: list[tuple[float, float, float, float]] | None = None) -> None:
        self.boxes = boxes if boxes is not None else [FACE_BOX]
        self.calls = 0

    @property
    def name(self) -> str:
        return "fake/face-model"

    def detect(self, image: np.ndarray, config: PrivacyConfig) -> list[RawFace]:
        self.calls += 1
        if self.calls % 2 == 0:  # residual check on the masked frame
            return []
        return [RawFace(0.9, *box) for box in self.boxes]

    def warm_up(self, config: PrivacyConfig) -> None:
        return None

    def close(self) -> None:
        return None


def make_processor(
    tmp_path: Path,
    script: list[list[tuple[str, float, int, int, int, int]]] | None = None,
    face_boxes: list[tuple[float, float, float, float]] | None = None,
    **tracking_overrides,
) -> TrackingProcessor:
    tracking_config = TrackingConfig(
        output_dir=tmp_path / "tracking",
        min_confirmation_frames=2,
        max_missed_frames=3,
        **tracking_overrides,
    )
    detection_config = DetectionConfig(output_dir=tmp_path / "detection")
    privacy_config = PrivacyConfig(output_dir=tmp_path / "privacy")
    detector = Detector(detection_config, backend=ScriptedDetectionBackend(script or [[PERSON_BOX]]))
    face_detector = FaceDetector(privacy_config, backend=FakeFaceBackend(face_boxes))
    return TrackingProcessor(
        config=tracking_config,
        detection_config=detection_config,
        privacy_config=privacy_config,
        detector=detector,
        face_detector=face_detector,
    )


@pytest.fixture()
def image_path(tmp_path: Path) -> Path:
    path = tmp_path / "porch.png"
    image = np.full((120, 160, 3), 80, dtype=np.uint8)
    image[30:80, 30:70] = (240, 240, 240)
    cv2.imwrite(str(path), image)
    return path


@pytest.fixture()
def video_path(tmp_path: Path) -> Path:
    path = tmp_path / "entry.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    if not writer.isOpened():
        pytest.skip("OpenCV cannot write mp4 in this environment.")
    for index in range(10):
        frame = np.full((120, 160, 3), 60 + index * 3, dtype=np.uint8)
        frame[30:80, 30:70] = (240, 240, 240)
        writer.write(frame)
    writer.release()
    assert path.exists() and path.stat().st_size > 0
    return path


def moving_script(frames: int = 10) -> list[list[tuple[str, float, int, int, int, int]]]:
    return [
        [("person", 0.9, 20 + frame * 2, 20, 70 + frame * 2, 110)] for frame in range(frames)
    ]


def read_frames(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    return frames


# --------------------------------------------------------------------------- #
# Video
# --------------------------------------------------------------------------- #
def test_tracked_video_is_saved_and_plays(tmp_path: Path, video_path: Path) -> None:
    result = make_processor(tmp_path, moving_script()).process_video(video_path)

    assert result.frames_processed == 10
    assert result.frames_tracked == 10
    assert result.total_frames == 10
    assert result.output_video_path is not None and result.output_video_path.exists()
    assert result.output_video_path.name == "entry_tracked.mp4"
    assert result.output_video_path.stat().st_size > 0

    frames = read_frames(result.output_video_path)
    assert len(frames) == 10
    assert frames[0].shape == (120, 160, 3)


def test_ids_persist_across_frames(tmp_path: Path, video_path: Path) -> None:
    result = make_processor(tmp_path, moving_script()).process_video(video_path)

    assert result.unique_tracks == 1
    assert result.confirmed_tracks == 1
    assert len(result.tracks) == 1
    assert result.tracks[0]["track_id"] == 1

    payload = json.loads(result.metadata_path.read_text(encoding="utf-8"))
    observations = payload["observations"]
    assert len(observations) == 10
    assert {row["track_id"] for row in observations} == {1}
    assert {row["track_status"] for row in observations} >= {"confirmed"}
    assert observations[0]["bounding_box"]["x1"] == 20
    assert observations[-1]["bounding_box"]["x1"] == 38
    assert observations[-1]["frame_number"] == 9


def test_multiple_objects_are_tracked(tmp_path: Path, video_path: Path) -> None:
    script = [
        [
            ("person", 0.9, 20, 20, 60, 110),
            ("person", 0.85, 100, 20, 140, 110),
        ]
    ]
    result = make_processor(tmp_path, script).process_video(video_path)

    assert result.unique_tracks == 2
    assert result.confirmed_tracks == 2
    assert result.observations == 20


def test_new_object_gets_a_new_id(tmp_path: Path, video_path: Path) -> None:
    script = []
    for frame in range(10):
        row = [("person", 0.9, 20, 20, 60, 110)]
        if frame >= 5:
            row.append(("person", 0.8, 110, 20, 150, 110))
        script.append(row)

    result = make_processor(tmp_path, script).process_video(video_path)
    assert result.unique_tracks == 2

    payload = json.loads(result.metadata_path.read_text(encoding="utf-8"))
    ids_by_frame: dict[int, set[int]] = {}
    for row in payload["observations"]:
        ids_by_frame.setdefault(row["frame_number"], set()).add(row["track_id"])
    assert ids_by_frame[0] == {1}
    assert ids_by_frame[9] == {1, 2}


def test_temporary_miss_keeps_the_id(tmp_path: Path, video_path: Path) -> None:
    script = []
    for frame in range(10):
        script.append([] if frame == 4 else [("person", 0.9, 20, 20, 60, 110)])

    result = make_processor(tmp_path, script).process_video(video_path)
    assert result.unique_tracks == 1
    assert result.tracks[0]["missed"] == 0


def test_video_with_no_detections(tmp_path: Path, video_path: Path) -> None:
    result = make_processor(tmp_path, [[]]).process_video(video_path)

    assert result.unique_tracks == 0
    assert result.observations == 0
    assert result.output_video_path is not None and result.output_video_path.exists()
    assert len(read_frames(result.output_video_path)) == 10
    assert result.privacy_status == "verified"


def test_frame_stride_and_max_frames(tmp_path: Path, video_path: Path) -> None:
    strided = make_processor(tmp_path, moving_script(), frame_stride=2).process_video(video_path)
    assert strided.frames_tracked == 5
    assert strided.frames_processed == 10
    assert len(read_frames(strided.output_video_path)) == 10

    limited = make_processor(tmp_path, moving_script(), max_frames=3).process_video(video_path)
    assert limited.frames_processed == 3
    assert len(read_frames(limited.output_video_path)) == 3


# --------------------------------------------------------------------------- #
# Privacy
# --------------------------------------------------------------------------- #
def test_faces_are_masked_in_the_saved_video(tmp_path: Path, video_path: Path) -> None:
    result = make_processor(tmp_path, moving_script()).process_video(video_path)

    assert result.privacy_status == "verified"
    assert result.faces_detected == 10
    assert result.verification is not None
    assert result.verification.regions_masked == 10

    frames = read_frames(result.output_video_path)
    for frame in (frames[0], frames[-1]):
        # Centre of the face box, after the 15 % margin, must be solid black.
        assert np.all(frame[55, 50] == 0)


def test_no_raw_video_is_saved(tmp_path: Path, video_path: Path) -> None:
    result = make_processor(tmp_path, moving_script()).process_video(video_path)

    files = [path.name for path in result.output_video_path.parent.iterdir()]
    assert files == ["entry_tracked.mp4"]
    assert not any(name == video_path.name for name in files)

    payload = json.loads(result.metadata_path.read_text(encoding="utf-8"))
    assert payload["raw_video_saved"] is False


def test_blur_masking_in_tracking_output(tmp_path: Path, video_path: Path) -> None:
    processor = make_processor(tmp_path, moving_script(), show_trajectory=False)
    processor.privacy_config = PrivacyConfig(
        output_dir=tmp_path / "privacy", masking_method="blur", blur_strength=31
    )
    from privacy.face_masking import MaskingSettings

    processor.masking_settings = MaskingSettings.from_config(processor.privacy_config)
    result = processor.process_video(video_path)

    assert result.privacy_status == "verified"
    # The blur is not solid, so the face box is changed but not pure black.
    frame = read_frames(result.output_video_path)[0]
    assert not np.all(frame[55, 50] == 0)


# --------------------------------------------------------------------------- #
# Image
# --------------------------------------------------------------------------- #
def test_process_image_saves_masked_tracked_image(tmp_path: Path, image_path: Path) -> None:
    result = make_processor(tmp_path).process_image(image_path)

    assert result.track_count == 1
    assert result.unique_tracks == 1
    assert result.faces_detected == 1
    assert result.privacy_status == "verified"
    assert result.masked_image_path is not None and result.masked_image_path.exists()
    assert result.masked_image_path.name == "porch_tracked.png"
    assert result.metadata_path is not None and result.metadata_path.exists()

    image = cv2.imread(str(result.masked_image_path))
    assert np.all(image[55, 50] == 0)

    payload = json.loads(result.metadata_path.read_text(encoding="utf-8"))
    assert payload["raw_image_saved"] is False
    assert payload["tracks"][0]["track_id"] == 1
    assert payload["observations"][0]["frame_number"] == 0


def test_process_image_without_faces(tmp_path: Path) -> None:
    path = tmp_path / "plain.png"
    cv2.imwrite(str(path), np.full((100, 100, 3), 120, dtype=np.uint8))
    result = make_processor(tmp_path, face_boxes=[]).process_image(path)

    assert result.faces_detected == 0
    assert result.privacy_status == "no_faces_detected"
    assert result.masked_image_path is not None


# --------------------------------------------------------------------------- #
# Integration and errors
# --------------------------------------------------------------------------- #
def test_module_1_and_module_2_integration(tmp_path: Path, video_path: Path) -> None:
    result = make_processor(tmp_path, moving_script()).process_video(video_path)

    assert result.model_name == "fake/detection-model"
    assert result.face_model_name == "fake/face-model"
    assert result.detections_total == 10
    assert result.face_model_name in json.loads(
        result.metadata_path.read_text(encoding="utf-8")
    )["face_model"]


def test_missing_video_file(tmp_path: Path) -> None:
    with pytest.raises(InputFileError, match="not found"):
        make_processor(tmp_path).process_video("input/devices/missing.mp4")


def test_unsupported_video_type(tmp_path: Path) -> None:
    path = tmp_path / "clip.avi"
    path.write_bytes(b"RIFF")
    with pytest.raises(UnsupportedInputError):
        make_processor(tmp_path).process_video(path)


def test_unreadable_video(tmp_path: Path) -> None:
    path = tmp_path / "broken.mp4"
    path.write_bytes(b"not a video")
    with pytest.raises(Exception):
        make_processor(tmp_path).process_video(path)


def test_metadata_can_be_disabled(tmp_path: Path, video_path: Path) -> None:
    processor = make_processor(tmp_path, moving_script(), save_metadata=False)
    result = processor.process_video(video_path)
    assert result.metadata_path is None
    assert not (tmp_path / "tracking" / "json").exists()
