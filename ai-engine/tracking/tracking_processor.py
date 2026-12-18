"""Tracking pipeline for EdgeVeil Module 3.

The pipeline keeps privacy first:

1. Read one frame into memory.
2. Run Module 1 object detection.
3. Match detections to tracks and assign IDs.
4. Find faces with Module 2 and mask them.
5. Verify the mask.
6. Draw boxes, IDs, classes, scores and paths **on the masked frame**.
7. Write the masked annotated frame and one metadata row per track.

No raw frame is written, logged or sent. Only the masked, annotated video and the
metadata file leave this module.

Command line, from ``ai-engine``::

    python -m tracking.tracking_processor input/sample_entry.mp4
    python -m tracking.tracking_processor input/sample_entry.mp4 --iou 0.25 --max-missed 20

Python interface::

    from config import TrackingConfig
    from tracking import TrackingProcessor

    processor = TrackingProcessor(TrackingConfig())
    result = processor.process_video("input/sample_entry.mp4")
    print(result.output_video_path, result.unique_tracks, result.privacy_status)
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

import cv2

from config import (
    SUPPORTED_IMAGE_SUFFIXES,
    SUPPORTED_VIDEO_SUFFIXES,
    DetectionConfig,
    PrivacyConfig,
    TrackingConfig,
)
from detection import Detector
from detection.detection_utils import (
    EdgeVeilError,
    OutputWriteError,
    Timer,
    ensure_directory,
    frame_timestamp,
    load_image,
    resolve_path,
    utc_now,
    validate_input_file,
    write_json,
)
from detection.detector import raw_to_detections
from privacy.face_detector import FaceDetector
from privacy.face_masking import MaskingSettings, mask_faces
from privacy.privacy_verification import (
    PrivacyVerificationResult,
    combine_verifications,
    verify_masked_image,
)
from tracking.object_tracker import ObjectTracker
from tracking.track_manager import TrackingStats
from tracking.tracking_utils import Track, TrackStatus, draw_tracks

LOGGER = logging.getLogger(__name__)

_PROGRESS_STEP = 0.1


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
@dataclass
class TrackingVideoResult:
    """Structured result of one tracked video.

    Attributes:
        video_path: Original input. Do not reopen it for display or upload.
        output_video_path: Masked annotated video. Safe for later modules.
        metadata_path: JSON with tracks, observations and timings.
        frames_processed: Frames read and written.
        frames_tracked: Frames where detection and tracking ran.
        total_frames: Frame count from the file header.
        fps: Source frame rate.
        unique_tracks: Every track created, including short ones.
        confirmed_tracks: Tracks that reached ``confirmed``.
        expired_tracks: Tracks that ended during the run.
        average_track_duration_frames: Mean track length in frames.
        detections_total: Object detections from Module 1.
        observations: Metadata rows written.
        average_frame_time_ms: Wall time per frame.
        average_detection_time_ms, average_tracking_time_ms,
        average_masking_time_ms: Per-frame stage averages.
        processing_time_ms: Wall time of the whole run.
        faces_detected: Faces masked in all frames.
        privacy_status: Combined Module 2 verification status.
        verification: Full privacy verification record.
    """

    video_path: Path
    output_video_path: Optional[Path]
    metadata_path: Optional[Path]
    frames_processed: int
    frames_tracked: int
    total_frames: int
    fps: float
    unique_tracks: int
    confirmed_tracks: int
    expired_tracks: int
    average_track_duration_frames: float
    detections_total: int
    observations: int
    average_frame_time_ms: float
    average_detection_time_ms: float
    average_tracking_time_ms: float
    average_masking_time_ms: float
    processing_time_ms: float
    faces_detected: int
    privacy_status: str
    verification: Optional[PrivacyVerificationResult] = None
    image_width: int = 0
    image_height: int = 0
    model_name: str = ""
    face_model_name: str = ""
    stats: Optional[TrackingStats] = None
    tracks: list[dict[str, object]] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "type": "video",
            "video_path": str(self.video_path),
            "output_video_path": str(self.output_video_path) if self.output_video_path else None,
            "metadata_path": str(self.metadata_path) if self.metadata_path else None,
            "frames_processed": int(self.frames_processed),
            "frames_tracked": int(self.frames_tracked),
            "total_frames": int(self.total_frames),
            "fps": round(self.fps, 3),
            "image_width": int(self.image_width),
            "image_height": int(self.image_height),
            "model": self.model_name,
            "face_model": self.face_model_name,
            "unique_tracks": int(self.unique_tracks),
            "confirmed_tracks": int(self.confirmed_tracks),
            "expired_tracks": int(self.expired_tracks),
            "average_track_duration_frames": round(self.average_track_duration_frames, 2),
            "detections_total": int(self.detections_total),
            "observations": int(self.observations),
            "processing_time_ms": round(self.processing_time_ms, 2),
            "average_frame_time_ms": round(self.average_frame_time_ms, 2),
            "average_detection_time_ms": round(self.average_detection_time_ms, 2),
            "average_tracking_time_ms": round(self.average_tracking_time_ms, 2),
            "average_masking_time_ms": round(self.average_masking_time_ms, 2),
            "faces_detected": int(self.faces_detected),
            "privacy_status": self.privacy_status,
            "verification": self.verification.to_dict() if self.verification else None,
            "raw_video_saved": False,
            "tracks": self.tracks,
        }


@dataclass
class TrackingImageResult:
    """Structured result of one tracked image.

    One image has no motion, so every track is tentative unless
    ``min_confirmation_frames`` is 1.
    """

    image_path: Path
    masked_image_path: Optional[Path]
    metadata_path: Optional[Path]
    track_count: int
    unique_tracks: int
    faces_detected: int
    masking_method: str
    processing_time_ms: float
    tracking_time_ms: float
    privacy_status: str
    image_width: int
    image_height: int
    tracks: list[dict[str, object]] = field(default_factory=list)
    verification: Optional[PrivacyVerificationResult] = None

    def to_dict(self) -> dict[str, object]:
        return {
            "type": "image",
            "image_path": str(self.image_path),
            "masked_image_path": str(self.masked_image_path) if self.masked_image_path else None,
            "metadata_path": str(self.metadata_path) if self.metadata_path else None,
            "track_count": int(self.track_count),
            "unique_tracks": int(self.unique_tracks),
            "faces_detected": int(self.faces_detected),
            "masking_method": self.masking_method,
            "processing_time_ms": round(self.processing_time_ms, 2),
            "tracking_time_ms": round(self.tracking_time_ms, 2),
            "privacy_status": self.privacy_status,
            "image_width": int(self.image_width),
            "image_height": int(self.image_height),
            "raw_image_saved": False,
            "tracks": self.tracks,
            "verification": self.verification.to_dict() if self.verification else None,
        }


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _open_capture(video_path: Path) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise EdgeVeilError(
            f"Could not open video: {video_path}. The file may be corrupt or use an "
            f"unsupported codec."
        )
    return capture


def _open_writer(path: Path, fps: float, width: int, height: int) -> cv2.VideoWriter:
    ensure_directory(path.parent)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        writer.release()
        raise OutputWriteError(
            f"Could not create output video: {path}. Check that the folder is writable "
            f"and that OpenCV supports the mp4v codec."
        )
    return writer


class TrackingProcessor:
    """Track objects in masked video and save masked, annotated output.

    Args:
        config: Tracking settings.
        detection_config: Module 1 settings. The tracking confidence threshold is
            applied on top of the detector threshold.
        privacy_config: Module 2 settings (masking method, margin, face model).
        detector: Optional Module 1 ``Detector``, for example a test backend.
        face_detector: Optional Module 2 ``FaceDetector``, for example a test backend.
    """

    def __init__(
        self,
        config: Optional[TrackingConfig] = None,
        detection_config: Optional[DetectionConfig] = None,
        privacy_config: Optional[PrivacyConfig] = None,
        detector: Optional[Detector] = None,
        face_detector: Optional[FaceDetector] = None,
    ) -> None:
        self.config = config or TrackingConfig.from_env()
        self.detection_config = detection_config or DetectionConfig.from_env()
        self.privacy_config = privacy_config or PrivacyConfig.from_env()
        self.detector = detector or Detector(self.detection_config)
        self.face_detector = face_detector or FaceDetector(self.privacy_config)
        self.masking_settings = MaskingSettings.from_config(self.privacy_config)
        self.tracker = ObjectTracker(self.config)

    @property
    def model_name(self) -> str:
        return self.detector.model_name

    @property
    def face_model_name(self) -> str:
        return self.face_detector.model_name

    def warm_up(self) -> None:
        """Load both models and run one dummy inference each."""
        self.detector.warm_up()
        self.face_detector.warm_up()

    # ------------------------------------------------------------------ #
    # Image
    # ------------------------------------------------------------------ #
    def process_image(
        self,
        image_path: str | Path,
        output_path: Optional[str | Path] = None,
        save: bool = True,
    ) -> TrackingImageResult:
        """Detect, mask, annotate and save one masked image.

        Raises:
            InputFileError: the image is missing or unreadable.
            UnsupportedInputError: the file type is not JPG, JPEG or PNG.
        """
        source = validate_input_file(image_path, SUPPORTED_IMAGE_SUFFIXES, label="image")
        image = load_image(source)
        height, width = image.shape[:2]
        timestamp = utc_now().isoformat(timespec="milliseconds")
        self.tracker.reset()

        with Timer() as total_timer:
            with Timer() as detect_timer:
                detection_result = self.detector.detect_image(source, save=False)
            detections = detection_result.detections

            with Timer() as track_timer:
                tracks = self.tracker.update(
                    detections,
                    frame_number=0,
                    timestamp=timestamp,
                    frame_size=(width, height),
                )

            faces = self.face_detector.detect(image, frame_number=0, timestamp=timestamp)
            masked = mask_faces(image, faces, self.masking_settings)
            verification = verify_masked_image(
                image,
                masked,
                faces,
                self.masking_settings,
                detector=self.face_detector if self.privacy_config.verify_residual_faces else None,
                frame_number=0,
            )
            annotated = draw_tracks(
                masked,
                tracks,
                show_trajectory=self.config.show_trajectory,
                trajectory_length=self.config.trajectory_length,
            )

        masked_output: Optional[Path] = None
        metadata_output: Optional[Path] = None

        if save:
            target = (
                resolve_path(output_path)
                if output_path
                else self.config.image_output_dir / f"{source.stem}_tracked{source.suffix.lower()}"
            )
            ensure_directory(target.parent)
            if not cv2.imwrite(str(target), annotated):
                raise OutputWriteError(f"Could not write annotated image to {target}.")
            masked_output = target
            LOGGER.info("Saved masked tracked image: %s", target)

        result = TrackingImageResult(
            image_path=source,
            masked_image_path=masked_output,
            metadata_path=None,
            track_count=len(tracks),
            unique_tracks=self.tracker.stats().unique_tracks,
            faces_detected=len(faces),
            masking_method=self.masking_settings.method_name,
            processing_time_ms=total_timer.elapsed_ms,
            tracking_time_ms=track_timer.elapsed_ms,
            privacy_status=verification.privacy_status,
            image_width=width,
            image_height=height,
            tracks=[track.to_dict() for track in tracks],
            verification=verification,
        )

        if save and self.config.save_metadata:
            metadata_path = self.config.metadata_output_dir / f"{source.stem}_tracking.json"
            payload = result.to_dict()
            payload["detections"] = [detection.to_dict() for detection in detections]
            payload["observations"] = [
                observation.to_dict() for observation in self.tracker.manager.observations
            ]
            result.metadata_path = write_json(metadata_path, payload)
            LOGGER.info("Saved tracking metadata: %s", result.metadata_path)

        LOGGER.info(
            "Image %s: %d detection(s), %d track(s), %.2f ms, privacy=%s.",
            source.name,
            len(detections),
            len(tracks),
            result.processing_time_ms,
            result.privacy_status,
        )
        return result

    # ------------------------------------------------------------------ #
    # Video
    # ------------------------------------------------------------------ #
    def process_video(
        self,
        video_path: str | Path,
        output_path: Optional[str | Path] = None,
        save: Optional[bool] = None,
    ) -> TrackingVideoResult:
        """Track objects in an MP4 video and save masked, annotated output.

        The output keeps the source size and frame rate. Every frame is masked.
        Detection and tracking run on every ``frame_stride``-th frame.

        Raises:
            InputFileError: the video is missing.
            UnsupportedInputError: the file type is not MP4.
            EdgeVeilError / OutputWriteError: the video cannot be read or written.
        """
        source = validate_input_file(video_path, SUPPORTED_VIDEO_SUFFIXES, label="video")
        should_save = self.config.save_video if save is None else save
        self.tracker.reset()
        start = utc_now()

        capture = _open_capture(source)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0) or 25.0
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if width <= 0 or height <= 0:
            capture.release()
            raise EdgeVeilError(f"Video has an invalid frame size: {width}x{height}.")

        target = (
            resolve_path(output_path)
            if output_path
            else self.config.video_output_dir / f"{source.stem}_tracked.mp4"
        )
        writer: Optional[cv2.VideoWriter] = None
        if should_save:
            writer = _open_writer(target, fps, width, height)

        checks: list[PrivacyVerificationResult] = []
        faces_total = 0
        detections_total = 0
        frames_processed = 0
        frames_tracked = 0
        detection_ms = 0.0
        tracking_ms = 0.0
        masking_ms = 0.0
        frame_number = -1

        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frame_number += 1
                if self.config.max_frames and frames_processed >= self.config.max_frames:
                    break

                timestamp = frame_timestamp(start, frame_number, fps)
                should_track = frame_number % self.config.frame_stride == 0
                annotated = frame
                faces: list = []

                if should_track:
                    with Timer() as detect_timer:
                        raw = self.detector.backend.predict(frame, self.detector.config)
                    detections = raw_to_detections(
                        raw, width, height, timestamp, frame_number=frame_number
                    )
                    detection_ms += detect_timer.elapsed_ms
                    detections_total += len(detections)

                    with Timer() as track_timer:
                        tracks = self.tracker.update(
                            detections,
                            frame_number=frame_number,
                            timestamp=timestamp,
                            frame_size=(width, height),
                        )
                    tracking_ms += track_timer.elapsed_ms
                    frames_tracked += 1

                    with Timer() as mask_timer:
                        faces = self.face_detector.detect(
                            frame, frame_number=frame_number, timestamp=timestamp
                        )
                        masked = mask_faces(frame, faces, self.masking_settings)
                        verification = verify_masked_image(
                            frame,
                            masked,
                            faces,
                            self.masking_settings,
                            detector=(
                                self.face_detector
                                if self.privacy_config.verify_residual_faces
                                else None
                            ),
                            frame_number=frame_number,
                        )
                    masking_ms += mask_timer.elapsed_ms
                    faces_total += len(faces)
                    checks.append(verification)

                    annotated = draw_tracks(
                        masked,
                        tracks,
                        show_trajectory=self.config.show_trajectory,
                        trajectory_length=self.config.trajectory_length,
                    )
                else:
                    # Privacy is not optional: every frame is masked, even when
                    # detection and tracking are skipped.
                    with Timer() as mask_timer:
                        faces = self.face_detector.detect(
                            frame, frame_number=frame_number, timestamp=timestamp
                        )
                        masked = mask_faces(frame, faces, self.masking_settings)
                        verification = verify_masked_image(
                            frame,
                            masked,
                            faces,
                            self.masking_settings,
                            detector=(
                                self.face_detector
                                if self.privacy_config.verify_residual_faces
                                else None
                            ),
                            frame_number=frame_number,
                        )
                    masking_ms += mask_timer.elapsed_ms
                    faces_total += len(faces)
                    checks.append(verification)
                    annotated = masked

                frames_processed += 1
                if writer is not None:
                    writer.write(annotated)

                if total_frames and frames_processed % max(
                    1, int(total_frames * _PROGRESS_STEP)
                ) == 0:
                    LOGGER.info(
                        "Frame %d/%d: %d observation(s).",
                        frame_number,
                        total_frames,
                        len(self.tracker.manager.observations),
                    )
        except KeyboardInterrupt:
            LOGGER.warning("Tracking stopped by the user.")
        finally:
            capture.release()
            if writer is not None:
                writer.release()

        elapsed_ms = (utc_now() - start).total_seconds() * 1000.0
        self.tracker.manager.finalize()
        stats = self.tracker.stats()
        verification = combine_verifications(
            checks, self.masking_settings.method_name, width, height
        )

        result = TrackingVideoResult(
            video_path=source,
            output_video_path=target if should_save else None,
            metadata_path=None,
            frames_processed=frames_processed,
            frames_tracked=frames_tracked,
            total_frames=total_frames if total_frames > 0 else frame_number + 1,
            fps=fps,
            unique_tracks=stats.unique_tracks,
            confirmed_tracks=stats.confirmed_tracks,
            expired_tracks=stats.expired_tracks,
            average_track_duration_frames=stats.average_track_duration_frames,
            detections_total=detections_total,
            observations=stats.total_observations,
            average_frame_time_ms=elapsed_ms / frames_processed if frames_processed else 0.0,
            average_detection_time_ms=detection_ms / frames_tracked if frames_tracked else 0.0,
            average_tracking_time_ms=tracking_ms / frames_tracked if frames_tracked else 0.0,
            average_masking_time_ms=masking_ms / frames_processed if frames_processed else 0.0,
            processing_time_ms=elapsed_ms,
            faces_detected=faces_total,
            privacy_status=verification.privacy_status,
            verification=verification,
            image_width=width,
            image_height=height,
            model_name=self.detector.model_name,
            face_model_name=self.face_detector.model_name,
            stats=stats,
            tracks=self.tracker.manager.tracks_summary(),
        )

        if should_save and self.config.save_metadata:
            payload = result.to_dict()
            payload["observations"] = [
                observation.to_dict() for observation in self.tracker.manager.observations
            ]
            payload["tracking_settings"] = {
                "iou_threshold": self.config.iou_threshold,
                "centroid_distance_ratio": self.config.centroid_distance_ratio,
                "max_missed_frames": self.config.max_missed_frames,
                "min_confirmation_frames": self.config.min_confirmation_frames,
                "max_track_history": self.config.max_track_history,
                "confidence_threshold": self.config.confidence_threshold,
                "tracked_classes": list(self.config.tracked_classes) or ["all"],
                "frame_stride": self.config.frame_stride,
            }
            metadata_path = self.config.metadata_output_dir / f"{source.stem}_tracking.json"
            result.metadata_path = write_json(metadata_path, payload)
            LOGGER.info("Saved tracking metadata: %s", result.metadata_path)

        LOGGER.info(
            "Video %s: %d frame(s), %d track(s) (%d confirmed), %.2f ms/frame, privacy=%s.",
            source.name,
            frames_processed,
            result.unique_tracks,
            result.confirmed_tracks,
            result.average_frame_time_ms,
            result.privacy_status,
        )
        return result

    def close(self) -> None:
        self.detector.close()
        self.face_detector.close()


def create_tracking_processor(
    config: Optional[TrackingConfig] = None,
) -> TrackingProcessor:
    """Build a processor with the default detectors."""
    return TrackingProcessor(config or TrackingConfig.from_env())


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Track objects in a masked video or image with EdgeVeil. "
            "Only masked output is saved."
        )
    )
    parser.add_argument("input", type=Path, help="An .mp4 video or a .jpg/.jpeg/.png image.")
    parser.add_argument("--output", type=Path, default=None, help="Output path.")
    parser.add_argument("--iou", type=float, default=None, help="IoU matching threshold 0-1.")
    parser.add_argument(
        "--centroid-ratio", type=float, default=None, help="Centroid gate as a frame diagonal ratio."
    )
    parser.add_argument("--max-missed", type=int, default=None, help="Missed frames before expiry.")
    parser.add_argument("--min-confirm", type=int, default=None, help="Hits before confirmation.")
    parser.add_argument("--conf", type=float, default=None, help="Detection confidence 0-1.")
    parser.add_argument(
        "--classes",
        default=None,
        help="Comma-separated classes to track, or 'all'. Default person.",
    )
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N frames.")
    parser.add_argument("--stride", type=int, default=None, help="Track every Nth frame.")
    parser.add_argument("--method", choices=("solid", "blur"), default=None, help="Face masking.")
    parser.add_argument("--no-trajectory", action="store_true", help="Do not draw paths.")
    parser.add_argument("--no-metadata", action="store_true", help="Do not write the JSON file.")
    parser.add_argument(
        "--no-residual-check",
        action="store_true",
        help="Skip the second face detection on masked frames (faster).",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    tracking_overrides: dict[str, object] = {
        key: value
        for key, value in {
            "iou_threshold": args.iou,
            "centroid_distance_ratio": args.centroid_ratio,
            "max_missed_frames": args.max_missed,
            "min_confirmation_frames": args.min_confirm,
            "confidence_threshold": args.conf,
            "max_frames": args.max_frames,
            "frame_stride": args.stride,
        }.items()
        if value is not None
    }
    if args.classes:
        text = args.classes.strip().lower()
        tracking_overrides["tracked_classes"] = (
            () if text in {"all", "*"} else tuple(
                part.strip() for part in text.split(",") if part.strip()
            )
        )
    if args.no_trajectory:
        tracking_overrides["show_trajectory"] = False
    if args.no_metadata:
        tracking_overrides["save_metadata"] = False

    privacy_overrides: dict[str, object] = {}
    if args.method:
        privacy_overrides["masking_method"] = args.method
    if args.no_residual_check:
        privacy_overrides["verify_residual_faces"] = False

    config = replace(TrackingConfig.from_env(), **tracking_overrides) if tracking_overrides else (
        TrackingConfig.from_env()
    )
    privacy_config = (
        replace(PrivacyConfig.from_env(), **privacy_overrides)
        if privacy_overrides
        else PrivacyConfig.from_env()
    )

    processor = TrackingProcessor(config=config, privacy_config=privacy_config)
    try:
        processor.warm_up()
        if args.input.suffix.lower() in SUPPORTED_VIDEO_SUFFIXES:
            result = processor.process_video(args.input, output_path=args.output)
            print(
                f"Processed {result.frames_processed} frame(s) in "
                f"{result.processing_time_ms:.0f} ms "
                f"({result.average_frame_time_ms:.2f} ms/frame)."
            )
            print(
                f"Tracks: {result.unique_tracks} unique, {result.confirmed_tracks} confirmed, "
                f"{result.expired_tracks} expired, average length "
                f"{result.average_track_duration_frames:.1f} frame(s)."
            )
            print(
                f"Privacy: {result.privacy_status}, {result.faces_detected} face(s) masked."
            )
            if result.output_video_path:
                print(f"Tracked video:   {result.output_video_path}")
            if result.metadata_path:
                print(f"Tracking JSON:   {result.metadata_path}")
        else:
            result = processor.process_image(args.input, output_path=args.output)
            print(
                f"Detected {result.unique_tracks} track(s) in "
                f"{result.processing_time_ms:.2f} ms, privacy={result.privacy_status}"
            )
            if result.masked_image_path:
                print(f"Tracked image:  {result.masked_image_path}")
            if result.metadata_path:
                print(f"Tracking JSON:  {result.metadata_path}")
    except Exception as exc:
        LOGGER.error("%s", exc)
        return 1
    finally:
        processor.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
