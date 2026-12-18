"""Video detection for EdgeVeil Module 1.

Frames are read and written one at a time with OpenCV. No frame leaves the
machine. Run from the ``ai-engine`` folder::

    python -m detection.video_detection input/porch.mp4 --stride 2
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import cv2

from config import SUPPORTED_VIDEO_SUFFIXES, DetectionConfig
from detection.detection_utils import (
    EdgeVeilError,
    OutputWriteError,
    Timer,
    VideoDetectionResult,
    draw_detections,
    ensure_directory,
    frame_timestamp,
    resolve_path,
    utc_now,
    validate_input_file,
    write_json,
)

if TYPE_CHECKING:  # avoids a circular import at runtime
    from detection.detector import DetectionBackend

LOGGER = logging.getLogger(__name__)

# Send progress messages at most this often (as a fraction of processed frames).
_PROGRESS_STEP = 0.1


def default_output_paths(video_path: Path, config: DetectionConfig) -> tuple[Path, Path]:
    """Default annotated video and JSON paths for an input video."""
    annotated = config.video_output_dir / f"{video_path.stem}_annotated.mp4"
    json_file = config.json_output_dir / f"{video_path.stem}_detections.json"
    return annotated, json_file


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


def run_video_detection(
    backend: "DetectionBackend",
    config: DetectionConfig,
    video_path: str | Path,
    output_path: Optional[str | Path] = None,
    save: Optional[bool] = None,
    frame_stride: Optional[int] = None,
) -> VideoDetectionResult:
    """Detect objects in an MP4 video frame by frame.

    The output video keeps every source frame. Detection runs on every
    ``frame_stride``-th frame; frames without detection are written unchanged.

    Raises:
        InputFileError: the video is missing.
        UnsupportedInputError: the file type is not MP4.
        EdgeVeilError / OutputWriteError: the video cannot be read or written.
    """
    from detection.detector import raw_to_detections

    source = validate_input_file(video_path, SUPPORTED_VIDEO_SUFFIXES, label="video")
    stride = config.video_frame_stride if frame_stride is None else frame_stride
    if stride <= 0:
        raise ValueError(f"frame_stride must be positive, got {stride}.")
    should_save = config.save_annotated if save is None else save

    capture = _open_capture(source)
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0) or 25.0
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if width <= 0 or height <= 0:
        capture.release()
        raise EdgeVeilError(f"Video has an invalid frame size: {width}x{height}.")

    target_json = config.json_output_dir / f"{source.stem}_detections.json"

    writer: Optional[cv2.VideoWriter] = None
    if should_save:
        target = resolve_path(output_path) if output_path else default_output_paths(source, config)[0]
        writer = _open_writer(target, fps, width, height)

    detections = []
    processed_frames = 0
    frames_with_detections = 0
    total_inference_ms = 0.0
    start_time = utc_now()
    frame_number = -1
    video_start = start_time

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_number += 1

            annotated_frame = frame
            if frame_number % stride == 0:
                with Timer() as timer:
                    raw = backend.predict(frame, config)
                total_inference_ms += timer.elapsed_ms
                processed_frames += 1

                frame_detections = raw_to_detections(
                    raw,
                    frame.shape[1],
                    frame.shape[0],
                    frame_timestamp(video_start, frame_number, fps),
                    frame_number=frame_number,
                )
                detections.extend(frame_detections)
                if frame_detections:
                    frames_with_detections += 1
                annotated_frame = draw_detections(frame, frame_detections)

                if total_frames and processed_frames % max(1, int(total_frames / stride * _PROGRESS_STEP)) == 0:
                    LOGGER.info(
                        "Frame %d/%d: %d detection(s) so far.",
                        frame_number,
                        total_frames,
                        len(detections),
                    )
            if writer is not None:
                writer.write(annotated_frame)
    except KeyboardInterrupt:
        LOGGER.warning("Video processing stopped by the user.")
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    elapsed_ms = (utc_now() - start_time).total_seconds() * 1000.0
    average_ms = total_inference_ms / processed_frames if processed_frames else 0.0

    result = VideoDetectionResult(
        video_path=source,
        detections=detections,
        total_frames=start_frame_total(total_frames, frame_number),
        processed_frames=processed_frames,
        average_inference_time_ms=average_ms,
        total_processing_time_ms=elapsed_ms,
        fps=fps,
        model_name=backend.name,
        frame_stride=stride,
        frames_with_detections=frames_with_detections,
        output_path=resolve_path(output_path) if (should_save and output_path) else (
            default_output_paths(source, config)[0] if should_save else None
        ),
    )

    if should_save and config.save_json:
        result.json_path = write_json(target_json, result.to_dict())

    LOGGER.info(
        "Video %s: %d frame(s) processed, %d detection(s), average %.2f ms/frame on %s.",
        source.name,
        processed_frames,
        len(detections),
        average_ms,
        config.device,
    )
    return result


def start_frame_total(header_frames: int, last_frame: int) -> int:
    """Frame count for the result. Falls back to the read count when the header lies."""
    return header_frames if header_frames > 0 else last_frame + 1


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Detect objects in an MP4 video with EdgeVeil.")
    parser.add_argument("video", type=Path, help="Path to an .mp4 video.")
    parser.add_argument("--output", type=Path, default=None, help="Annotated video path.")
    parser.add_argument("--stride", type=int, default=None, help="Detect every Nth frame.")
    parser.add_argument("--model", type=Path, default=None, help="YOLO weights path.")
    parser.add_argument(
        "--backend",
        default=None,
        help="Detection backend: combined (default) or yolo.",
    )
    parser.add_argument("--conf", type=float, default=None, help="Confidence threshold (0-1).")
    parser.add_argument("--iou", type=float, default=None, help="NMS IoU threshold (0-1).")
    parser.add_argument("--imgsz", type=int, default=None, help="Inference image size.")
    parser.add_argument("--device", default=None, help="Inference device, default cpu.")
    parser.add_argument("--no-save", action="store_true", help="Do not write output files.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    from dataclasses import replace

    from detection import Detector

    config = DetectionConfig.from_env()
    overrides = {
        key: value
        for key, value in {
            "model_path": args.model,
            "confidence_threshold": args.conf,
            "iou_threshold": args.iou,
            "image_size": args.imgsz,
            "device": args.device,
            "video_frame_stride": args.stride,
        }.items()
        if value is not None
    }
    if overrides:
        config = replace(config, **overrides)

    try:
        detector = Detector(config, backend_name=args.backend) if args.backend else Detector(config)
        detector.warm_up()
        result = detector.detect_video(
            args.video,
            output_path=args.output,
            save=False if args.no_save else None,
        )
    except Exception as exc:
        LOGGER.error("%s", exc)
        return 1

    counts = {}
    for det in result.detections:
        counts[det.object_class] = counts.get(det.object_class, 0) + 1
    print(
        f"Processed {result.processed_frames} of {result.total_frames} frame(s), "
        f"{result.detection_count} detection(s), {result.average_inference_time_ms:.2f} ms/frame."
    )
    for class_name, count in sorted(counts.items()):
        print(f"  {class_name:<15} {count}")
    if result.output_path:
        print(f"Annotated video: {result.output_path}")
    if result.json_path:
        print(f"Detection JSON:  {result.json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
