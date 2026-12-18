"""Create the real face fixtures used by the Module 2 tests.

Run once from the ``ai-engine`` folder::

    python tests/create_face_fixtures.py

The script needs one real face photo at ``input/faces/face_single.jpg``. It makes:

    input/faces/faces_pair.jpg     two faces side by side (one mirrored)
    input/faces/faces_none.jpg     a plain image with no face
    input/faces/faces_entry.mp4    a short clip of the single face

The fixture photos are inputs only. The tests never save them as output.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

AI_ENGINE_DIR = Path(__file__).resolve().parents[1]
FIXTURE_DIR = AI_ENGINE_DIR / "input" / "faces"
SOURCE = FIXTURE_DIR / "face_single.jpg"


def _load_source() -> np.ndarray:
    image = cv2.imread(str(SOURCE))
    if image is None:
        raise SystemExit(
            f"Missing {SOURCE}. Download a face photo first, for example:\n"
            '  curl -L "https://raw.githubusercontent.com/opencv/opencv/master/'
            'samples/data/lena.jpg" -o input/faces/face_single.jpg'
        )
    return image


def main() -> int:
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    face = _load_source()

    pair = np.hstack([face, cv2.flip(face, 1)])
    cv2.imwrite(str(FIXTURE_DIR / "faces_pair.jpg"), pair)

    none = np.zeros((480, 640, 3), dtype=np.uint8)
    for x in range(640):
        none[:, x] = (20 + x // 4, 60, 120)
    cv2.rectangle(none, (80, 120), (240, 360), (200, 200, 200), -1)
    cv2.imwrite(str(FIXTURE_DIR / "faces_none.jpg"), none)

    clip = FIXTURE_DIR / "faces_entry.mp4"
    height, width = face.shape[:2]
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (width, height))
    if not writer.isOpened():
        print("WARNING: OpenCV cannot write mp4 here, the clip was skipped.")
    else:
        for index in range(20):
            frame = face.copy()
            cv2.circle(frame, (40 + index * 4, 40), 6, (0, 0, 255), -1)
            writer.write(frame)
        writer.release()

    for path in (FIXTURE_DIR / "faces_pair.jpg", FIXTURE_DIR / "faces_none.jpg", clip):
        if path.exists():
            print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
