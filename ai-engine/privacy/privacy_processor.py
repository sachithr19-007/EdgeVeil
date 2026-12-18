"""Privacy processing pipeline for EdgeVeil Module 2.

This module reads an image or a video, finds faces, masks them, verifies the
mask, and writes **only masked output**. The raw frame stays in memory.

Command line, from the ``ai-engine`` folder::

    python -m privacy.privacy_processor input/front_door.jpg
    python -m privacy.privacy_processor input/porch.mp4 --method blur --blur 71

Python interface::

    from config import PrivacyConfig
    from privacy import PrivacyProcessor

    processor = PrivacyProcessor(PrivacyConfig())
    result = processor.process_image("input/front_door.jpg")
    print(result.masked_image_path, result.faces_detected, result.privacy_status)

Future modules (events, backend) must consume ``masked_image_path`` or
``masked_video_path`` only. The original file path is recorded for traceability
and must not be reopened for display or upload.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import cv2

from config import SUPPORTED_IMAGE_SUFFIXES, SUPPORTED_VIDEO_SUFFIXES, PrivacyConfig
from detection.detection_utils import (
    EdgeVeilError,
    InputFileError,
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
from privacy.face_detector import FaceDetection, FaceDetector, create_face_detector
from privacy.face_masking import MaskingSettings, describe_settings, mask_faces
from privacy.privacy_verification import (
    PrivacyVerificationResult,
    combine_verifications,
    verify_masked_image,
)

LOGGER = logging.getLogger(__name__)

# How often to print video progress, as a fraction of frames.
_PROGRESS_STEP = 0.1


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
@dataclass
class MaskedImageResult:
    """Result of processing one image.

    Attributes:
        image_path: Original input path. Do not reopen it for display or upload.
        masked_image_path: Output with every detected face masked. This is the
            only image that later modules may read.
        faces_detected: Number of faces the detector found.
        masking_method: ``solid`` or ``blur``.
        processing_time_ms: Wall time for detection, masking and verification.
        privacy_status: Result of ``PrivacyVerificationResult``.
        image_width, image_height: Image size in pixels.
        detection_time_ms, masking_time_ms, verification_time_ms: Stage timings.
        faces: Detected faces (boxes and scores, no identity data).
        verification: Full verification record.
        json_path: Written JSON report, if saving is on.
    """

    image_path: Path
    masked_image_path: Optional[Path]
    faces_detected: int
    masking_method: str
    processing_time_ms: float
    privacy_status: str
    image_width: int
    image_height: int
    detection_time_ms: float = 0.0
    masking_time_ms: float = 0.0
    verification_time_ms: float = 0.0
    faces: list[FaceDetection] = field(default_factory=list)
    verification: Optional[PrivacyVerificationResult] = None
    json_path: Optional[Path] = None

    def to_dict(self) -> dict[str, object]:
        return {
            "type": "image",
            "image_path": str(self.image_path),
            "masked_image_path": str(self.masked_image_path) if self.masked_image_path else None,
            "faces_detected": int(self.faces_detected),
            "masking_method": self.masking_method,
            "processing_time_ms": round(self.processing_time_ms, 2),
            "privacy_status": self.privacy_status,
            "image_width": int(self.image_width),
            "image_height": int(self.image_height),
            "detection_time_ms": round(self.detection_time_ms, 2),
            "masking_time_ms": round(self.masking_time_ms, 2),
            "verification_time_ms": round(self.verification_time_ms, 2),
            "raw_image_saved": False,
            "faces": [face.to_dict() for face in self.faces],
            "verification": self.verification.to_dict() if self.verification else None,
        }


@dataclass
class MaskedVideoResult:
    """Result of processing one video.

    Attributes:
        video_path: Original input path. Do not reopen it for display or upload.
        masked_video_path: Output video with every detected face masked.
        faces_detected: Total faces across all processed frames.
        masking_method: ``solid`` or ``blur``.
        processing_time_ms: Wall time of the whole run.
        privacy_status: Combined verification status.
        frames_processed, total_frames: Frame counts.
        fps: Source frame rate.
        frames_with_faces: Frames that had at least one face.
        average_detection_time_ms, average_masking_time_ms,
        average_frame_time_ms: Per-frame averages.
        verification: Combined verification record.
        json_path: Written JSON report, if saving is on.
    """

    video_path: Path
    masked_video_path: Optional[Path]
    faces_detected: int
    masking_method: str
    processing_time_ms: float
    privacy_status: str
    frames_processed: int
    total_frames: int
    fps: float
    frames_with_faces: int = 0
    average_detection_time_ms: float = 0.0
    average_masking_time_ms: float = 0.0
    average_frame_time_ms: float = 0.0
    image_width: int = 0
    image_height: int = 0
    verification: Optional[PrivacyVerificationResult] = None
    json_path: Optional[Path] = None

    def to_dict(self) -> dict[str, object]:
        return {
            "type": "video",
            "video_path": str(self.video_path),
            "masked_video_path": str(self.masked_video_path) if self.masked_video_path else None,
            "faces_detected": int(self.faces_detected),
            "masking_method": self.masking_method,
            "processing_time_ms": round(self.processing_time_ms, 2),
            "privacy_status": self.privacy_status,
            "frames_processed": int(self.frames_processed),
            "total_frames": int(self.total_frames),
            "fps": round(self.fps, 3),
            "frames_with_faces": int(self.frames_with_faces),
            "image_width": int(self.image_width),
            "image_height": int(self.image_height),
            "average_detection_time_ms": round(self.average_detection_time_ms, 2),
            "average_masking_time_ms": round(self.average_masking_time_ms, 2),
            "average_frame_time_ms": round(self.average_frame_time_ms, 2),
            "raw_video_saved": False,
            "verification": self.verification.to_dict() if self.verification else None,
        }


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def default_image_paths(image_path: Path, config: PrivacyConfig) -> tuple[Path, Path]:
    """Default masked image path and JSON path for an input image."""
    masked = config.image_output_dir / f"{image_path.stem}_masked{image_path.suffix.lower()}"
    report = config.json_output_dir / f"{image_path.stem}_privacy.json"
    return masked, report


def default_video_paths(video_path: Path, config: PrivacyConfig) -> tuple[Path, Path]:
    """Default masked video path and JSON path for an input video."""
    masked = config.video_output_dir / f"{video_path.stem}_masked.mp4"
    report = config.json_output_dir / f"{video_path.stem}_privacy.json"
    return masked, report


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
            f"Could not create masked video: {path}. Check that the folder is "
            f"writable and that OpenCV supports the mp4v codec."
        )
    return writer


# --------------------------------------------------------------------------- #
# Processor
# --------------------------------------------------------------------------- #
class PrivacyProcessor:
    """Detect faces, mask them, verify, and save masked output only."""

    def __init__(
        self,
        config: Optional[PrivacyConfig] = None,
        face_detector: Optional[FaceDetector] = None,
        audit_logger: Optional[Any] = None,
    ) -> None:
        self.config = config or PrivacyConfig.from_env()
        self.settings = MaskingSettings.from_config(self.config)
        self.face_detector = face_detector or create_face_detector(self.config)
        self.audit_logger = audit_logger

    @property
    def model_name(self) -> str:
        return self.face_detector.model_name

    def warm_up(self) -> None:
        """Load the face model and run one dummy inference."""
        self.face_detector.warm_up()

    def _verify(
        self,
        original,
        masked,
        faces: list[FaceDetection],
        frame_number: Optional[int] = None,
    ) -> PrivacyVerificationResult:
        detector = self.face_detector if self.config.verify_residual_faces else None
        return verify_masked_image(
            original,
            masked,
            faces,
            self.settings,
            detector=detector,
            frame_number=frame_number,
        )

    def process_image(
        self,
        image_path: str | Path,
        output_path: Optional[str | Path] = None,
        save: bool = True,
    ) -> MaskedImageResult:
        """Mask every face in one image and save only the masked image.

        Args:
            image_path: JPG, JPEG or PNG file.
            output_path: Optional masked output path.
            save: Write the masked image and JSON report.

        Raises:
            InputFileError: the image is missing or unreadable.
            UnsupportedInputError: the file type is not supported.
            OutputWriteError: the masked image cannot be written.
        """
        source = validate_input_file(image_path, SUPPORTED_IMAGE_SUFFIXES, label="image")
        image = load_image(source)
        height, width = image.shape[:2]

        with Timer() as total_timer:
            with Timer() as detect_timer:
                faces = self.face_detector.detect(image)
            with Timer() as mask_timer:
                masked = mask_faces(image, faces, self.settings)
            with Timer() as verify_timer:
                verification = self._verify(image, masked, faces)

        masked_output: Optional[Path] = None
        json_output: Optional[Path] = None

        if save:
            default_masked, default_report = default_image_paths(source, self.config)
            target = resolve_path(output_path) if output_path else default_masked
            ensure_directory(target.parent)
            if not cv2.imwrite(str(target), masked):
                raise OutputWriteError(f"Could not write masked image to {target}.")
            masked_output = target
            LOGGER.info("Saved masked image: %s", target)

        result = MaskedImageResult(
            image_path=source,
            masked_image_path=masked_output,
            faces_detected=len(faces),
            masking_method=self.settings.method_name,
            processing_time_ms=total_timer.elapsed_ms,
            privacy_status=verification.privacy_status,
            image_width=width,
            image_height=height,
            detection_time_ms=detect_timer.elapsed_ms,
            masking_time_ms=mask_timer.elapsed_ms,
            verification_time_ms=verify_timer.elapsed_ms,
            faces=faces,
            verification=verification,
        )

        if self.audit_logger is not None:
            try:
                self.audit_logger.log_face_masking(
                    masked_image_path=result.masked_image_path,
                    faces_detected=result.faces_detected,
                    privacy_status=result.privacy_status,
                    masking_method=result.masking_method,
                )
                if result.verification is not None:
                    self.audit_logger.log_privacy_verification(
                        result.verification.to_dict()
                    )
            except Exception:
                LOGGER.debug("Audit logging failed", exc_info=True)

        if save and self.config.save_json:
            result.json_path = write_json(default_report, result.to_dict())
            LOGGER.info("Saved privacy report: %s", result.json_path)

        LOGGER.info(
            "Image %s: %d face(s), %s, %.2f ms, status=%s.",
            source.name,
            len(faces),
            describe_settings(self.settings),
            result.processing_time_ms,
            result.privacy_status,
        )
        return result

    def process_video(
        self,
        video_path: str | Path,
        output_path: Optional[str | Path] = None,
        save: bool = True,
    ) -> MaskedVideoResult:
        """Mask faces in every frame of an MP4 video and save a masked video.

        Every frame is detected, masked and written. There is no frame stride,
        because a skipped frame would keep an unmasked face.

        Raises:
            InputFileError: the video is missing.
            UnsupportedInputError: the file type is not MP4.
            EdgeVeilError / OutputWriteError: the video cannot be read or written.
        """
        source = validate_input_file(video_path, SUPPORTED_VIDEO_SUFFIXES, label="video")

        capture = _open_capture(source)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0) or 25.0
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if width <= 0 or height <= 0:
            capture.release()
            raise EdgeVeilError(f"Video has an invalid frame size: {width}x{height}.")

        default_masked, default_report = default_video_paths(source, self.config)
        target = resolve_path(output_path) if output_path else default_masked
        writer: Optional[cv2.VideoWriter] = None
        if save:
            writer = _open_writer(target, fps, width, height)

        checks: list[PrivacyVerificationResult] = []
        faces_total = 0
        frames_processed = 0
        frames_with_faces = 0
        detection_ms = 0.0
        masking_ms = 0.0
        start = utc_now()
        video_start = start
        frame_number = -1

        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frame_number += 1

                with Timer() as detect_timer:
                    faces = self.face_detector.detect(
                        frame,
                        frame_number=frame_number,
                        timestamp=frame_timestamp(video_start, frame_number, fps),
                    )
                with Timer() as mask_timer:
                    masked_frame = mask_faces(frame, faces, self.settings)

                detection_ms += detect_timer.elapsed_ms
                masking_ms += mask_timer.elapsed_ms
                faces_total += len(faces)
                frames_processed += 1
                if faces:
                    frames_with_faces += 1

                checks.append(self._verify(frame, masked_frame, faces, frame_number))

                if writer is not None:
                    writer.write(masked_frame)

                if total_frames and frames_processed % max(
                    1, int(total_frames * _PROGRESS_STEP)
                ) == 0:
                    LOGGER.info(
                        "Frame %d/%d: %d face(s) so far.", frame_number, total_frames, faces_total
                    )
        except KeyboardInterrupt:
            LOGGER.warning("Video processing stopped by the user.")
        finally:
            capture.release()
            if writer is not None:
                writer.release()

        elapsed_ms = (utc_now() - start).total_seconds() * 1000.0
        verification = combine_verifications(
            checks, self.settings.method_name, width, height
        )

        result = MaskedVideoResult(
            video_path=source,
            masked_video_path=target if save else None,
            faces_detected=faces_total,
            masking_method=self.settings.method_name,
            processing_time_ms=elapsed_ms,
            privacy_status=verification.privacy_status,
            frames_processed=frames_processed,
            total_frames=total_frames if total_frames > 0 else frame_number + 1,
            fps=fps,
            frames_with_faces=frames_with_faces,
            average_detection_time_ms=detection_ms / frames_processed if frames_processed else 0.0,
            average_masking_time_ms=masking_ms / frames_processed if frames_processed else 0.0,
            average_frame_time_ms=elapsed_ms / frames_processed if frames_processed else 0.0,
            image_width=width,
            image_height=height,
            verification=verification,
        )

        if self.audit_logger is not None:
            try:
                self.audit_logger.log_face_masking(
                    masked_image_path=result.masked_video_path,
                    faces_detected=result.faces_detected,
                    privacy_status=result.privacy_status,
                    masking_method=result.masking_method,
                )
                if result.verification is not None:
                    self.audit_logger.log_privacy_verification(
                        result.verification.to_dict()
                    )
            except Exception:
                LOGGER.debug("Audit logging failed", exc_info=True)

        if save and self.config.save_json:
            result.json_path = write_json(default_report, result.to_dict())
            LOGGER.info("Saved privacy report: %s", result.json_path)

        LOGGER.info(
            "Video %s: %d frame(s), %d face(s), average %.2f ms/frame, status=%s.",
            source.name,
            frames_processed,
            faces_total,
            result.average_frame_time_ms,
            result.privacy_status,
        )
        return result

    def close(self) -> None:
        self.face_detector.close()


def create_privacy_processor(
    config: Optional[PrivacyConfig] = None,
    audit_logger: Optional[Any] = None,
) -> PrivacyProcessor:
    """Build a privacy processor with the default face detector."""
    return PrivacyProcessor(
        config=config or PrivacyConfig.from_env(),
        audit_logger=audit_logger,
    )


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def _parse_colour(value: str) -> tuple[int, int, int]:
    parts = [int(part.strip()) for part in value.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("Colour must be three numbers, like 0,0,0.")
    return parts[0], parts[1], parts[2]


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Detect and mask faces locally with EdgeVeil. Only masked output is saved."
    )
    parser.add_argument("input", type=Path, help="A .jpg, .jpeg, .png image or an .mp4 video.")
    parser.add_argument("--output", type=Path, default=None, help="Masked output path.")
    parser.add_argument(
        "--method", choices=("solid", "blur"), default=None, help="Masking method (default solid)."
    )
    parser.add_argument("--blur", type=int, default=None, help="Gaussian blur kernel size.")
    parser.add_argument("--colour", type=_parse_colour, default=None, help="Solid mask colour B,G,R.")
    parser.add_argument("--margin", type=float, default=None, help="Grow boxes by this fraction.")
    parser.add_argument("--conf", type=float, default=None, help="Face confidence threshold 0-1.")
    parser.add_argument("--face-model", type=Path, default=None, help="YuNet ONNX model path.")
    parser.add_argument(
        "--no-residual-check",
        action="store_true",
        help="Skip the second detection on the masked frame (faster).",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    from dataclasses import replace

    overrides: dict[str, object] = {
        key: value
        for key, value in {
            "masking_method": args.method,
            "blur_strength": args.blur,
            "mask_colour": args.colour,
            "box_margin": args.margin,
            "confidence_threshold": args.conf,
            "face_model_path": args.face_model,
        }.items()
        if value is not None
    }
    if args.no_residual_check:
        overrides["verify_residual_faces"] = False
    config = replace(PrivacyConfig.from_env(), **overrides) if overrides else PrivacyConfig.from_env()

    is_video = args.input.suffix.lower() in SUPPORTED_VIDEO_SUFFIXES
    processor = PrivacyProcessor(config)
    try:
        processor.warm_up()
        if is_video:
            video_result = processor.process_video(args.input, output_path=args.output)
            print(
                f"Processed {video_result.frames_processed} frame(s), "
                f"{video_result.faces_detected} face(s), "
                f"{video_result.average_frame_time_ms:.2f} ms/frame, "
                f"privacy={video_result.privacy_status}"
            )
            if video_result.masked_video_path:
                print(f"Masked video:  {video_result.masked_video_path}")
            if video_result.json_path:
                print(f"Privacy report: {video_result.json_path}")
        else:
            image_result = processor.process_image(args.input, output_path=args.output)
            print(
                f"Detected and masked {image_result.faces_detected} face(s) "
                f"in {image_result.processing_time_ms:.2f} ms "
                f"({image_result.masking_method}), privacy={image_result.privacy_status}"
            )
            for face in image_result.faces:
                print(
                    f"  face conf={face.confidence:.2f} "
                    f"box=({face.x1}, {face.y1}, {face.x2}, {face.y2})"
                )
            if image_result.masked_image_path:
                print(f"Masked image:  {image_result.masked_image_path}")
            if image_result.json_path:
                print(f"Privacy report: {image_result.json_path}")
    except Exception as exc:
        LOGGER.error("%s", exc)
        return 1
    finally:
        processor.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
