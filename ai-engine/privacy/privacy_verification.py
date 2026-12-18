"""Privacy verification for masked images (Module 2).

The verifier answers two questions for one frame:

1. Did the pixels inside every detected face box change? This compares the
   original frame with the masked frame.
2. Can a face still be detected in the masked frame? This runs the face detector
   again on the masked image when a detector is given.

The result records the number of faces, the masking method, the image size and a
status.

Important: a ``verified`` status means the detected face regions are covered in
this check. It does **not** prove that no face is detectable in every possible
image. Confirm privacy compliance with an independent face detector and with real
entryway footage.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

import cv2
import numpy as np

from privacy.face_detector import FaceDetector
from privacy.face_masking import MaskingSettings, face_boxes

LOGGER = logging.getLogger(__name__)

# Mean absolute pixel difference per channel above this value counts as a change.
DEFAULT_CHANGE_THRESHOLD: float = 2.0

STATUS_VERIFIED = "verified"
STATUS_NO_FACES = "no_faces_detected"
STATUS_NEEDS_REVIEW = "needs_review"
STATUS_FAILED = "failed"


@dataclass
class PrivacyVerificationResult:
    """Outcome of one privacy verification.

    Attributes:
        faces_detected: Faces the detector found in the original frame.
        masking_method: ``solid`` or ``blur``.
        image_width, image_height: Frame size in pixels.
        regions_checked: Face boxes compared between the two frames.
        regions_masked: Boxes whose pixels changed.
        residual_faces: Faces still detected in the masked frame, or None when
            the residual check was not run.
        privacy_status: ``verified``, ``no_faces_detected``, ``needs_review`` or
            ``failed``.
        notes: Human-readable findings.
        frame_number: Video frame index, or None for an image.
        frames_checked, frames_verified: Set on a video aggregate.
    """

    faces_detected: int
    masking_method: str
    image_width: int
    image_height: int
    regions_checked: int
    regions_masked: int
    privacy_status: str
    residual_faces: Optional[int] = None
    change_threshold: float = DEFAULT_CHANGE_THRESHOLD
    notes: list[str] = field(default_factory=list)
    frame_number: Optional[int] = None
    frames_checked: Optional[int] = None
    frames_verified: Optional[int] = None

    @property
    def all_regions_masked(self) -> bool:
        """True when every checked face region changed."""
        return self.regions_checked > 0 and self.regions_masked == self.regions_checked

    @property
    def is_verified(self) -> bool:
        """True when the masking passed this check (no face remains detectable)."""
        return self.privacy_status in {STATUS_VERIFIED, STATUS_NO_FACES}

    def to_dict(self) -> dict[str, object]:
        return {
            "privacy_status": self.privacy_status,
            "faces_detected": int(self.faces_detected),
            "masking_method": self.masking_method,
            "image_width": int(self.image_width),
            "image_height": int(self.image_height),
            "regions_checked": int(self.regions_checked),
            "regions_masked": int(self.regions_masked),
            "residual_faces": self.residual_faces,
            "change_threshold": round(float(self.change_threshold), 3),
            "frame_number": self.frame_number,
            "frames_checked": self.frames_checked,
            "frames_verified": self.frames_verified,
            "notes": list(self.notes),
        }


def _region_changed(original: np.ndarray, masked: np.ndarray, box: tuple[int, int, int, int]) -> float:
    """Mean absolute difference inside one box, averaged over colour channels."""
    x1, y1, x2, y2 = box
    before = original[y1 : y2 + 1, x1 : x2 + 1]
    after = masked[y1 : y2 + 1, x1 : x2 + 1]
    if before.size == 0 or after.size == 0:
        return 0.0
    diff = cv2.absdiff(before, after)
    if diff.ndim == 3:
        return float(diff.mean(axis=2).mean())
    return float(diff.mean())


def verify_masked_image(
    original: np.ndarray,
    masked: np.ndarray,
    faces: Sequence[object],
    settings: MaskingSettings,
    detector: Optional[FaceDetector] = None,
    frame_number: Optional[int] = None,
    change_threshold: float = DEFAULT_CHANGE_THRESHOLD,
) -> PrivacyVerificationResult:
    """Check that the detected face regions of ``original`` are masked in ``masked``.

    Args:
        original: The frame before masking (in memory only).
        masked: The frame after masking.
        faces: ``FaceDetection`` records or ``(x1, y1, x2, y2)`` boxes.
        settings: Masking settings; the same box margin is used here.
        detector: If given, run it on the masked frame to count leftover faces.
        frame_number: Video frame index, or None for an image.
        change_threshold: Mean pixel difference that counts as a change.

    Raises:
        ValueError: the two frames differ in shape, or are empty.

    Returns:
        PrivacyVerificationResult with counts, status and notes.
    """
    if original is None or masked is None or original.size == 0 or masked.size == 0:
        raise ValueError("Cannot verify empty frames.")
    if original.shape[:2] != masked.shape[:2]:
        raise ValueError(
            f"Original and masked frame sizes differ: {original.shape[:2]} "
            f"vs {masked.shape[:2]}."
        )

    height, width = original.shape[:2]
    boxes = face_boxes(faces, settings, width, height)

    masked_regions = 0
    unchanged_regions = 0
    notes: list[str] = []
    for index, box in enumerate(boxes):
        difference = _region_changed(original, masked, box)
        if difference > change_threshold:
            masked_regions += 1
        else:
            unchanged_regions += 1
            notes.append(
                f"Face region {index} at {box} shows almost no change "
                f"(mean difference {difference:.2f})."
            )

    residual_faces: Optional[int] = None
    if detector is not None:
        try:
            residual_faces = len(detector.detect(masked, frame_number=frame_number))
        except Exception as exc:  # do not lose the verification because of this
            notes.append(f"Residual face check failed: {exc}")
            LOGGER.warning("Residual face check failed: %s", exc)

    if not boxes:
        status = STATUS_NO_FACES
        notes.append("No faces were detected, so no face region was masked.")
    elif unchanged_regions:
        status = STATUS_FAILED
        notes.append("At least one detected face region was not masked.")
    elif residual_faces:
        status = STATUS_NEEDS_REVIEW
        notes.append(
            f"{residual_faces} face(s) were still detected in the masked frame. "
            "The mask may be too small, or the detector found another face."
        )
    else:
        status = STATUS_VERIFIED
        notes.append(
            f"All {masked_regions} detected face region(s) differ from the original."
        )
    if residual_faces == 0:
        notes.append("No face was detected again in the masked frame.")

    LOGGER.info(
        "Privacy check: %d face(s), %d/%d region(s) masked, status=%s.",
        len(boxes),
        masked_regions,
        len(boxes),
        status,
    )

    return PrivacyVerificationResult(
        faces_detected=len(boxes),
        masking_method=settings.method_name,
        image_width=width,
        image_height=height,
        regions_checked=len(boxes),
        regions_masked=masked_regions,
        residual_faces=residual_faces,
        privacy_status=status,
        change_threshold=change_threshold,
        notes=notes,
        frame_number=frame_number,
    )


def combine_verifications(
    results: Iterable[PrivacyVerificationResult],
    masking_method: str,
    image_width: int,
    image_height: int,
) -> PrivacyVerificationResult:
    """Combine per-frame video checks into one result.

    The status is the worst status of the frames: ``failed`` beats
    ``needs_review``, which beats ``verified``. A video with no faces in any frame
    gets ``no_faces_detected``.
    """
    checks = list(results)
    faces = sum(check.faces_detected for check in checks)
    regions_checked = sum(check.regions_checked for check in checks)
    regions_masked = sum(check.regions_masked for check in checks)

    residual_values = [check.residual_faces for check in checks]
    residual_faces: Optional[int]
    if any(value is None for value in residual_values):
        residual_faces = None
    else:
        residual_faces = sum(int(value) for value in residual_values if value is not None)

    failed = any(check.privacy_status == STATUS_FAILED for check in checks)
    review = any(check.privacy_status == STATUS_NEEDS_REVIEW for check in checks)

    if not checks or (faces == 0 and regions_checked == 0):
        status = STATUS_NO_FACES
    elif failed:
        status = STATUS_FAILED
    elif review or residual_faces:
        status = STATUS_NEEDS_REVIEW
    else:
        status = STATUS_VERIFIED

    notes = [
        f"{sum(1 for check in checks if check.is_verified)} of {len(checks)} "
        f"frame(s) passed the privacy check."
    ]
    if faces:
        notes.append(f"{regions_masked} of {regions_checked} face region(s) were masked.")
    if residual_faces:
        notes.append(f"{residual_faces} face(s) were still detected in masked frames.")

    return PrivacyVerificationResult(
        faces_detected=faces,
        masking_method=masking_method,
        image_width=image_width,
        image_height=image_height,
        regions_checked=regions_checked,
        regions_masked=regions_masked,
        residual_faces=residual_faces,
        privacy_status=status,
        notes=notes,
        frames_checked=len(checks),
        frames_verified=sum(1 for check in checks if check.is_verified),
    )
