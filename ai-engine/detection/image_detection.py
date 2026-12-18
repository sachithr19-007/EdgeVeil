"""Image detection for EdgeVeil Module 1.

Run one image from the command line (from the ``ai-engine`` folder)::

    python -m detection.image_detection input/front_door.jpg --conf 0.4
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from config import SUPPORTED_IMAGE_SUFFIXES, DetectionConfig
from detection.detection_utils import (
    ImageDetectionResult,
    Timer,
    draw_detections,
    ensure_directory,
    iso_timestamp,
    load_image,
    resolve_path,
    validate_input_file,
    write_json,
)

if TYPE_CHECKING:  # avoids a circular import at runtime
    from detection.detector import DetectionBackend

LOGGER = logging.getLogger(__name__)


def default_output_paths(image_path: Path, config: DetectionConfig) -> tuple[Path, Path]:
    """Default annotated image and JSON paths for an input image."""
    annotated = config.image_output_dir / f"{image_path.stem}_annotated{image_path.suffix.lower()}"
    json_file = config.json_output_dir / f"{image_path.stem}_detections.json"
    return annotated, json_file


def run_image_detection(
    backend: "DetectionBackend",
    config: DetectionConfig,
    image_path: str | Path,
    output_path: Optional[str | Path] = None,
    save: Optional[bool] = None,
) -> ImageDetectionResult:
    """Detect objects in one image and optionally save annotated output.

    Raises:
        InputFileError: the image is missing or cannot be read.
        UnsupportedInputError: the file type is not JPG, JPEG or PNG.
        OutputWriteError: the annotated image or JSON cannot be saved.
    """
    from detection.detector import raw_to_detections

    source = validate_input_file(image_path, SUPPORTED_IMAGE_SUFFIXES, label="image")
    image = load_image(source)
    height, width = image.shape[:2]
    should_save = config.save_annotated if save is None else save

    with Timer() as timer:
        raw = backend.predict(image, config)
    detections = raw_to_detections(raw, width, height, iso_timestamp())

    annotated_output: Optional[Path] = None
    json_output: Optional[Path] = None

    if should_save:
        default_annotated, default_json = default_output_paths(source, config)
        target = resolve_path(output_path) if output_path else default_annotated
        ensure_directory(target.parent)
        import cv2  # local import keeps module import light

        if not cv2.imwrite(str(target), draw_detections(image, detections)):
            raise OutputWriteError(f"Could not write annotated image to {target}.")
        annotated_output = target
        LOGGER.info("Saved annotated image: %s", target)

        if config.save_json:
            result_for_json = ImageDetectionResult(
                image_path=source,
                detections=detections,
                inference_time_ms=timer.elapsed_ms,
                image_width=width,
                image_height=height,
                model_name=backend.name,
                output_path=annotated_output,
            )
            json_output = write_json(default_json, result_for_json.to_dict())
            LOGGER.info("Saved detection JSON: %s", json_output)

    LOGGER.info(
        "Image %s: %d detection(s) in %.2f ms on %s.",
        source.name,
        len(detections),
        timer.elapsed_ms,
        config.device,
    )

    return ImageDetectionResult(
        image_path=source,
        detections=detections,
        inference_time_ms=timer.elapsed_ms,
        image_width=width,
        image_height=height,
        model_name=backend.name,
        output_path=annotated_output,
        json_path=json_output,
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Detect objects in one image with EdgeVeil.")
    parser.add_argument("image", type=Path, help="Path to a .jpg, .jpeg or .png image.")
    parser.add_argument("--output", type=Path, default=None, help="Annotated image path.")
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
        }.items()
        if value is not None
    }
    if overrides:
        config = replace(config, **overrides)

    try:
        detector = Detector(config, backend_name=args.backend) if args.backend else Detector(config)
        detector.warm_up()
        result = detector.detect_image(
            args.image,
            output_path=args.output,
            save=False if args.no_save else None,
        )
    except Exception as exc:
        LOGGER.error("%s", exc)
        return 1

    print(f"Detected {result.detection_count} object(s) in {result.inference_time_ms:.2f} ms")
    for det in result.detections:
        print(
            f"  {det.object_class:<15} conf={det.confidence:.2f} "
            f"box=({det.x1}, {det.y1}, {det.x2}, {det.y2})"
        )
    if result.output_path:
        print(f"Annotated image: {result.output_path}")
    if result.json_path:
        print(f"Detection JSON:  {result.json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
