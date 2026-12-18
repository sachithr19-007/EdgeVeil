import sys
import time
import json
import threading
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2

from config import PrivacyConfig
from detection import Detector
from privacy.face_detector import create_face_detector
from privacy.face_masking import mask_faces, MaskingSettings
from privacy.privacy_verification import verify_masked_image


# ============================================================
# EDGEVEIL CAMERA CONFIGURATION
# ============================================================

HOST = "127.0.0.1"
PORT = 5001

CAMERA_INDEX = 0
JPEG_QUALITY = 75
FRAME_INTERVAL = 0.15

YOLO_INTERVAL = 5

# ============================================================
# GLOBAL STATE
# ============================================================

camera = None
face_detector = None
object_detector = None

privacy_config = None
mask_settings = None

frame_number = 0
last_yolo_run = 0

latest_detections = []
latest_detection_time = None
latest_detection_error = None

detection_lock = threading.Lock()

BACKEND_EVENTS_URL = "http://127.0.0.1:5000/api/events"
EVENT_COOLDOWN_SECONDS = 30
last_event_sent = {}


def forward_detection_events(detections, current_frame):
    """Forward metadata-only YOLO observations to the backend."""
    now = time.time()

    for detection in detections:
        label = str(detection["label"]).lower()
        confidence = float(detection["confidence"])

        if label not in ("person", "package"):
            continue

        if now - last_event_sent.get(label, 0) < EVENT_COOLDOWN_SECONDS:
            continue

        timestamp = datetime.now(timezone.utc).isoformat(
            timespec="milliseconds"
        )

        payload = {
            "event_id": f"live-{label}-{uuid.uuid4().hex[:16]}",
            "event_type": "UNKNOWN_ACTIVITY",
            "start_timestamp": timestamp,
            "end_timestamp": timestamp,
            "track_ids": [],
            "confidence": confidence,
            "evidence": [
                f"Live YOLO detection: {label}",
                f"Detection confidence: {confidence}"
            ],
            "source_modules": ["detection"],
            "zone_id": "scene",
            "status": "unknown",
            "metadata": {
                "object_class": label,
                "bounding_box": detection["bbox"],
                "frame_number": current_frame,
                "metadata_only": True
            }
        }

        request = urllib.request.Request(
            BACKEND_EVENTS_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST"
        )

        try:
            with urllib.request.urlopen(request, timeout=2) as response:
                if response.status == 200:
                    last_event_sent[label] = now
                    print(
                        f"LIVE_EVENT_STORED: {label} frame={current_frame}",
                        flush=True
                    )
                else:
                    print(
                        f"LIVE_EVENT_REJECTED: HTTP {response.status}",
                        flush=True
                    )
        except Exception as exc:
            print(f"LIVE_EVENT_FORWARD_ERROR: {exc}", flush=True)


# ============================================================
# INITIALIZATION
# ============================================================

def initialize():
    global camera, face_detector, object_detector
    global privacy_config, mask_settings

    privacy_config = PrivacyConfig.from_env()
    mask_settings = MaskingSettings.from_config(privacy_config)

    print("INITIALIZING FACE DETECTOR...", flush=True)

    face_detector = create_face_detector(privacy_config)
    face_detector.warm_up()

    print("FACE DETECTOR READY", flush=True)

    print("INITIALIZING YOLO DETECTOR...", flush=True)

    object_detector = Detector()
    object_detector.warm_up()

    print("YOLO DETECTOR READY", flush=True)

    camera = cv2.VideoCapture(CAMERA_INDEX)

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not camera.isOpened():
        raise RuntimeError("USB webcam could not be opened")

    print("CAMERA_WORKER_READY", flush=True)


# ============================================================
# OBJECT DETECTION
# ============================================================

def run_object_detection(original):
    global latest_detections
    global latest_detection_time
    global latest_detection_error

    results = object_detector.backend.predict(
        original,
        object_detector.config
    )

    detections = []

    for item in results:
        detections.append({
            "label": item.object_class,
            "confidence": round(float(item.confidence), 4),
            "bbox": {
                "x1": round(float(item.x1), 1),
                "y1": round(float(item.y1), 1),
                "x2": round(float(item.x2), 1),
                "y2": round(float(item.y2), 1),
            }
        })

    with detection_lock:
        latest_detections = detections
        latest_detection_time = time.time()
        latest_detection_error = None

    print(
        f"YOLO_DETECTIONS: {len(detections)}",
        flush=True
    )

    forward_detection_events(detections, frame_number)


# ============================================================
# CAMERA FRAME PROCESSING
# ============================================================

def get_verified_frame():
    global frame_number, last_yolo_run

    ok, original = camera.read()

    if not ok or original is None:
        return None

    frame_number += 1

    # --------------------------------------------------------
    # STEP 1: FACE DETECTION
    # --------------------------------------------------------

    faces = face_detector.detect(
        original,
        frame_number=frame_number
    )

    # --------------------------------------------------------
    # STEP 2: FACE MASKING
    # --------------------------------------------------------

    masked = mask_faces(
        original,
        faces,
        mask_settings
    )

    # --------------------------------------------------------
    # STEP 3: PRIVACY VERIFICATION
    # --------------------------------------------------------

    verification = verify_masked_image(
        original,
        masked,
        faces,
        mask_settings,
        detector=(
            face_detector
            if privacy_config.verify_residual_faces
            else None
        ),
        frame_number=frame_number,
    )

    if verification.privacy_status != "verified":
        print("PRIVACY_FRAME_REJECTED", flush=True)
        return None

    # --------------------------------------------------------
    # STEP 4: YOLO OBJECT DETECTION
    # --------------------------------------------------------

    if frame_number - last_yolo_run >= YOLO_INTERVAL:

        try:
            run_object_detection(original)
            last_yolo_run = frame_number

        except Exception as exc:
            with detection_lock:
                latest_detection_error = str(exc)

            print(
                "YOLO_INFERENCE_ERROR:",
                str(exc),
                flush=True
            )

    # --------------------------------------------------------
    # STEP 5: ENCODE ONLY VERIFIED MASKED FRAME
    # --------------------------------------------------------

    encoded, buffer = cv2.imencode(
        ".jpg",
        masked,
        [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
    )

    if not encoded:
        return None

    return buffer.tobytes()


# ============================================================
# HTTP HANDLER
# ============================================================

class Handler(BaseHTTPRequestHandler):

    def do_GET(self):

        # ----------------------------------------------------
        # HEALTH CHECK
        # ----------------------------------------------------

        if self.path == "/health":

            body = json.dumps({
                "status": "ok",
                "camera": camera is not None and camera.isOpened(),
                "privacy": "verified_masked_only",
                "object_detection": object_detector is not None,
                "metadata_only": True
            }).encode()

            self.send_response(200)
            self.send_header(
                "Content-Type",
                "application/json"
            )
            self.send_header(
                "Content-Length",
                str(len(body))
            )
            self.end_headers()

            self.wfile.write(body)
            return

        # ----------------------------------------------------
        # LIVE DETECTION METADATA
        # ----------------------------------------------------

        if self.path == "/detections":

            with detection_lock:

                data = {
                    "count": len(latest_detections),
                    "detections": latest_detections,
                    "timestamp": latest_detection_time,
                    "frame": frame_number,
                    "error": latest_detection_error,
                    "metadata_only": True
                }

            body = json.dumps(data).encode()

            self.send_response(200)

            self.send_header(
                "Content-Type",
                "application/json"
            )

            self.send_header(
                "Content-Length",
                str(len(body))
            )

            self.send_header(
                "Cache-Control",
                "no-store"
            )

            self.end_headers()

            self.wfile.write(body)
            return

        # ----------------------------------------------------
        # LIVE MASKED CAMERA STREAM
        # ----------------------------------------------------

        if self.path != "/stream":
            self.send_error(404)
            return

        self.send_response(200)

        self.send_header(
            "Content-Type",
            "multipart/x-mixed-replace; boundary=edgeveilframe"
        )

        self.send_header(
            "Cache-Control",
            "no-store, no-cache, must-revalidate"
        )

        self.send_header(
            "Pragma",
            "no-cache"
        )

        self.end_headers()

        try:

            while True:

                frame = get_verified_frame()

                # Never transmit original or unverified frames.
                if frame is not None:

                    self.wfile.write(
                        b"--edgeveilframe\r\n"
                    )

                    self.wfile.write(
                        b"Content-Type: image/jpeg\r\n"
                    )

                    self.wfile.write(
                        f"Content-Length: {len(frame)}\r\n\r\n".encode()
                    )

                    self.wfile.write(
                        frame + b"\r\n"
                    )

                    self.wfile.flush()

                time.sleep(FRAME_INTERVAL)

        except (
            BrokenPipeError,
            ConnectionResetError
        ):
            pass

    def log_message(self, format, *args):
        return


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    try:

        initialize()

        print(
            f"CAMERA_STREAM_LISTENING http://{HOST}:{PORT}/stream",
            flush=True
        )

        print(
            f"DETECTIONS_API_LISTENING http://{HOST}:{PORT}/detections",
            flush=True
        )

        ThreadingHTTPServer(
            (HOST, PORT),
            Handler
        ).serve_forever()

    except KeyboardInterrupt:
        print("CAMERA_WORKER_STOPPING", flush=True)

    finally:

        if camera:
            camera.release()

        if face_detector:
            face_detector.close()

        if object_detector:
            object_detector.close()

        print("CAMERA_WORKER_STOPPED", flush=True)
