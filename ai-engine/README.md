# EdgeVeil – AI Engine (Modules 1, 2, 3, 4, 5, 6, 7, 8 and 9)

Local detection for the EdgeVeil entryway security system. Everything runs on the
machine itself. No camera frame leaves the machine, and there is no paid API and
no cloud inference.

| Module | What it does | Folder |
| --- | --- | --- |
| 1 – Object detection | Finds people and objects with YOLO11n and packages with `package_best.pt`, writes annotated files and JSON. | `detection/` |
| 2 – Face privacy | Finds faces with OpenCV YuNet and masks them. Only masked images are saved. | `privacy/` |
| 3 – Object tracking | Gives each object a stable ID and a path, and writes masked annotated video. | `tracking/` |
| 4 – Sensor fusion | PIR + mmWave decide whether the camera wakes, in strict, standard or sensitive mode. | `sensor_fusion/` |
| 5 – Event classification | Rule-based events from detections, tracks, privacy status and sensor decisions. Metadata only. | `event_classification/` |
| 6 – Risk scoring | Explainable risk scores, categories and bounded history for Module 5 events. Deterministic rules. | `risk_scoring/` |
| 7 – Backend API | Flask REST API for health, event records and risk assessments. Metadata only. | `api/` |
| 8 – Database management | SQLite storage for events, risk assessments, system settings and audit metadata. | `database/` |
| 9 – MQTT communication | Eclipse Paho MQTT for sensor updates, event and risk publishing, commands and status. Metadata only. | `mqtt/` |

Module 2 is described in [Module 2 – face detection and privacy masking](#module-2--face-detection-and-privacy-masking).
Module 3 is described in [Module 3 – object tracking](#module-3--object-tracking).
Module 4 is described in [Module 4 – sensor fusion](#module-4--sensor-fusion). The full
guide is in [`sensor_fusion/README.md`](sensor_fusion/README.md).
Module 5 is described in [Module 5 – event classification](#module-5--event-classification).
The full guide is in [`event_classification/README.md`](event_classification/README.md).
Module 6 is described in [Module 6 – risk scoring](#module-6--risk-scoring).
The full guide is in [`risk_scoring/README.md`](risk_scoring/README.md).
Module 7 is described in [Module 7 – backend API](#module-7--backend-api).
Module 8 is described in [Module 8 – database management](#module-8--database-management).
Module 9 is described in [Module 9 – MQTT communication](#module-9--mqtt-communication).

Module 4 sits in front of the AI chain: sensors decide when the camera runs, then
Modules 1–3 process the frames, and Module 5 classifies events from the metadata.
Module 4 shares no code with Modules 1–3. Module 5 uses only adapters for the
other module outputs. Module 6 scores Module 5 `EventRecord`s with deterministic,
explainable rules and keeps a bounded in-memory history.

## Module 1 – What this module does

- Detects objects in `.jpg`, `.jpeg` and `.png` images.
- Detects objects in `.mp4` videos, frame by frame.
- Runs two models on each input: `yolo11n.pt` for COCO objects (including people)
  and `package_best.pt` for packages. The default backend merges both results.
- Draws bounding boxes and confidence scores.
- Saves annotated images, an annotated video and a JSON result file.
- Returns structured Python objects for later modules.
- Measures inference time per image and average time per video frame.
- Supports the `yolo11n` COCO model on a CPU, with a configurable model path.

Module 1 does **not** include face masking (Module 2), tracking (Module 3), risk
scoring, MQTT or a backend server.

## Project structure

```
ai-engine/
    detection/
        __init__.py            public exports
        detector.py            Detector facade, backends, backend registry
        image_detection.py     image pipeline and CLI
        video_detection.py     video pipeline and CLI
        detection_utils.py     Detection record, results, drawing, JSON, errors
    privacy/
        __init__.py            public exports
        face_detector.py       YuNet face detector, model download
        face_masking.py        solid and Gaussian blur masking
        privacy_processor.py   image and video pipeline, CLI
        privacy_verification.py  mask checks and privacy status
    tracking/
        __init__.py            public exports
        object_tracker.py      IoU and centroid matching
        track_manager.py       track lifecycle, stats, metadata rows
        tracking_processor.py  masked tracking pipeline, CLI
        tracking_utils.py      Track record, geometry, drawing
        README.md              Module 3 guide
    sensor_fusion/
        __init__.py            public exports
        sensor_models.py       readings, health, decisions, stats
        sensor_processor.py    validation, stale, timeout, duplicates
        fusion_engine.py       strict / standard / sensitive logic
        fusion_simulator.py    twelve scenarios, virtual clock, CLI
        esp32_adapter.py       serial transport, JSON lines, reconnect
        fusion_utils.py        wire format, JSON, camera hand-off
        camera_controller.py   mock controller, Pi placeholder
        README.md              Module 4 guide
    event_classification/
        __init__.py            public exports (lazy processor imports)
        event_models.py        observations, contexts, EventRecord, results
        event_rules.py         predicates, evidence, rule confidence
        package_state_manager.py  package delivery and removal state
        person_activity_manager.py person presence, loitering, visitor
        event_classifier.py    orchestrator, fallback, deduplication
        event_processor.py     Module 1-4 adapters, report, CLI
        event_utils.py         time, zone geometry, IDs, metadata guard
        README.md              Module 5 guide
    risk_scoring/
        __init__.py            public exports (lazy processor imports)
        risk_models.py         RiskAssessment, RiskAdjustment, RiskCategory
        risk_config.py         re-exports RiskScoringConfig from config.py
        risk_rules.py          normalization, factor rules, risk confidence
        risk_engine.py         deterministic scoring pipeline
        risk_history.py        bounded history, repeat detection, high-risk lookup
        risk_processor.py      Module 5 event loader, report, CLI
        risk_utils.py          time, night window, rounding, IDs, JSON output
        README.md              Module 6 guide
    api/
        __init__.py            public exports
        app.py                 Flask app factory, routes, JSON errors
        api_store.py           storage alias for the Module 8 SQLite store
        api_validation.py      metadata-only and masked-reference checks
        api_server.py          CLI server with host and port
    database/
        __init__.py            public exports
        database.py            SQLite connections, WAL mode and schema setup
        schema.py              tables: events, risk_assessments, system_settings, audit_metadata
        event_store.py         SQLite-backed event and risk store, settings, audit
        validation.py          shared metadata-only and masked-reference checks
        errors.py              DatabaseError, DuplicateEventError, DatabaseCorruptionError
    mqtt/
        __init__.py            public exports
        topics.py              configurable topic layout
        messages.py            JSON message formats, builders and parsers
        dedup.py               bounded duplicate-message filter
        client.py              Eclipse Paho client wrapper with TLS and reconnect
        mock_client.py         mock broker client for tests
        bridge.py              MQTT sensor messages to Module 4 fusion
        publisher.py           Module 5 events and Module 6 risk alerts
        service.py             connect, receive, route and publish service
    models/
        README.md              model download and custom model notes
    input/
        README.md              test file notes
    output/
        README.md              output and JSON format
    tests/
        test_detector.py       Module 1 tests (fake backend, no download)
        test_combined_detector.py  Module 1 dual-model backend tests (fake backends)
        test_face_detector.py  Module 2 face detection tests
        test_face_masking.py   Module 2 masking tests
        test_privacy_processor.py  Module 2 pipeline and verification tests
        test_object_tracker.py     Module 3 tracker tests
        test_track_manager.py      Module 3 track lifecycle tests
        test_tracking_processor.py Module 3 pipeline tests
        test_sensor_models.py      Module 4 sensor records
        test_sensor_processor.py   Module 4 validation and state
        test_fusion_engine.py      Module 4 fusion modes
        test_fusion_simulator.py   Module 4 scenarios and CLI
        test_esp32_adapter.py      Module 4 serial adapter
        test_camera_controller.py  Module 4 camera control
        test_event_models.py       Module 5 event records and metadata guard
        test_event_rules.py        Module 5 rules, confidence and config
        test_package_state_manager.py  Module 5 package lifecycle
        test_person_activity_manager.py Module 5 presence and loitering
        test_event_classifier.py   Module 5 classifier behaviour
        test_event_processor.py    Module 5 adapters, CLI and integration
        test_risk_config.py        Module 6 configuration and categories
        test_risk_models.py        Module 6 models and JSON serialisation
        test_risk_rules.py         Module 6 factor rules and risk confidence
        test_risk_engine.py        Module 6 scoring, bounds, dedup and history
        test_risk_history.py       Module 6 bounded history and repeat matching
        test_risk_processor.py     Module 6 processor, CLI and Module 5 integration
        test_api.py                Module 7 API endpoint, validation and error tests
        test_database.py           Module 8 SQLite CRUD, persistence, API and error tests
        test_mqtt.py               Module 9 MQTT client, messages, bridge, service and API tests
        create_face_fixtures.py    real face fixture helper
    config.py                  paths, thresholds, env overrides
    requirements.txt
    README.md
```

## Requirements

- Windows 10 or 11 (this module also runs on Linux, e.g. a Raspberry Pi 4).
- Python 3.11.
- VS Code (optional).
- About 1 GB of disk space for PyTorch, OpenCV and the model.
- No GPU needed. CPU inference is the default.

## Installation

Open a terminal at the project root (the folder that contains `ai-engine`).

```bat
python -m venv .venv
.venv\Scripts\activate
```

Install CPU-only PyTorch first (smaller than the default wheel):

```bat
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Then install the module dependencies:

```bat
cd ai-engine
pip install -r requirements.txt
```

In VS Code: `Ctrl+Shift+P`, then **Python: Select Interpreter**, and choose
`.venv\Scripts\python.exe`.

If you do not activate the environment, call the interpreter directly:
`..\.venv\Scripts\python.exe` from inside `ai-engine`.

## Model download

The default model is Ultralytics **YOLO11 nano** (`yolo11n.pt`, about 5 MB, 80
COCO classes). It is light enough for CPU use and is a good fit for a
Raspberry Pi 4.

The first run downloads `models/yolo11n.pt` automatically. To download it first:

```bat
python -c "from ultralytics import YOLO; YOLO('models/yolo11n.pt')"
```

To use another model, set `EDGEVEIL_MODEL_PATH`, or pass `--model` on the command
line, or pass `model_path=` to `DetectionConfig`. See `models/README.md`.

The package model is `models/package_best.pt` by default. It has one class,
class ID 0 named `package`. Set `EDGEVEIL_PACKAGE_MODEL_PATH` or pass
`package_model_path=` to change it. The combined backend is the default. Select
the original COCO-only backend with `Detector(..., backend_name="yolo")` or
`--backend yolo`.

## Run image detection

From the `ai-engine` folder:

```bat
python -m detection.image_detection input\sample_people.jpg
```

Options:

| Flag | Meaning |
| --- | --- |
| `--output PATH` | Annotated image path. |
| `--model PATH` | YOLO weights file. |
| `--backend NAME` | `combined` (default) or `yolo` (original model only). |
| `--conf 0.4` | Confidence threshold (default 0.35). |
| `--iou 0.45` | NMS IoU threshold. |
| `--imgsz 640` | Inference image size. |
| `--device cpu` | Inference device. |
| `--no-save` | Do not write output files. |

Example output:

```
INFO: Loaded ultralytics/yolo11n.pt with 80 classes.
INFO: Saved annotated image: C:\...\ai-engine\output\images\sample_people_annotated.jpg
INFO: Saved detection JSON: C:\...\ai-engine\output\json\sample_people_detections.json
INFO: Image sample_people.jpg: 5 detection(s) in 60.97 ms on cpu.
Detected 5 object(s) in 60.97 ms
  bus             conf=0.94 box=(4, 229, 796, 728)
  person          conf=0.89 box=(671, 395, 809, 879)
  ...
```

## Run video detection

```bat
python -m detection.video_detection input\sample_entry.mp4
```

Options are the same as for images, plus:

| Flag | Meaning |
| --- | --- |
| `--output PATH` | Annotated video path. |
| `--stride N` | Run detection on every Nth frame (default 1). All frames are still written. |

Example output:

```
INFO: Video sample_entry.mp4: 30 frame(s) processed, 168 detection(s), average 36.83 ms/frame on cpu.
Processed 30 of 30 frame(s), 168 detection(s), 36.83 ms/frame.
  bus             33
  person          135
Annotated video: C:\...\ai-engine\output\videos\sample_entry_annotated.mp4
```

## Use the Python interface

```python
from config import DetectionConfig
from detection import Detector

detector = Detector(DetectionConfig(confidence_threshold=0.4))
detector.warm_up()  # load the model, so timings exclude startup

image_result = detector.detect_image("input/sample_people.jpg")
video_result = detector.detect_video("input/sample_entry.mp4", frame_stride=2)

for det in image_result.detections:
    print(det.object_class, det.confidence, det.bounding_box)

payload = image_result.to_dict()   # JSON-ready dictionary
detector.close()
```

### Structured detection output

Every detection has these fields:

| Field | Meaning |
| --- | --- |
| `object_class` | Class name from the model, e.g. `person`, `bus`. |
| `confidence` | 0.0 - 1.0. |
| `bounding_box` | `x1, y1, x2, y2` in pixels. |
| `frame_number` | Video frame index (0-based). `None` for images. |
| `timestamp` | ISO 8601 UTC time. For video, start time plus frame offset. |

Results also carry `inference_time_ms` (image), `average_inference_time_ms` and
`processed_frames` (video), `detection_count` and `class_counts`.

## Output locations

| Folder | Content |
| --- | --- |
| `output/images/` | `<name>_annotated.jpg` / `.png` |
| `output/videos/` | `<name>_annotated.mp4` |
| `output/json/` | `<name>_detections.json` |

Change the root with `EDGEVEIL_OUTPUT_DIR`. See `output/README.md` for the full
JSON schema.

## Configuration

`config.py` holds the defaults. Environment variables override them, so no code
change is needed:

| Variable | Default |
| --- | --- |
| `EDGEVEIL_MODEL_PATH` | `models/yolo11n.pt` |
| `EDGEVEIL_CONFIDENCE` | `0.35` |
| `EDGEVEIL_IOU` | `0.45` |
| `EDGEVEIL_IMAGE_SIZE` | `640` |
| `EDGEVEIL_MAX_DETECTIONS` | `100` |
| `EDGEVEIL_DEVICE` | `cpu` |
| `EDGEVEIL_VIDEO_STRIDE` | `1` |
| `EDGEVEIL_OUTPUT_DIR` | `output/` |

All paths are built with `pathlib` from the location of `config.py`. No absolute
path is hardcoded.

## CPU performance on this Windows machine

Measured during this build: Windows 10/11, Python 3.11.4, PyTorch 2.15.0 CPU,
Ultralytics 8.4.239, YOLO11n at 640 px, confidence 0.35.

| Test | Result |
| --- | --- |
| Image `sample_people.jpg` (810x1080) | 61 ms inference, 5 detections (4 person, 1 bus) |
| Video `sample_entry.mp4` (640x480, 30 frames) | 36.8 ms/frame average, 168 detections |
| Model load (first call, warm-up) | about 1 s, excluded from the times above |

`detector.warm_up()` runs one dummy inference, so the first measurement does not
include model loading.

These numbers are from a Windows desktop CPU. They are **not** Raspberry Pi 4
measurements. Do not use them to claim the Pi KPI. Measure again on the Pi 4
before you report any latency target.

### CPU limitations

- Expect slower inference on a Raspberry Pi 4. A rough guide is several times
  slower than a desktop CPU; measure it.
- The model runs on the CPU only. `--device cpu` is the default.
- Larger models (`yolo11s`, `m`, `l`, `x`) are more accurate but much slower.
  Keep `yolo11n` for the Pi.
- Reduce cost with `--imgsz 416` and a larger `--stride`, at the price of smaller
  objects and fewer detected frames.
- An RTSP camera stream is read frame by frame with OpenCV later. A dropped frame
  is better than a growing delay.
- Video encode (`mp4v`) adds time to a video run; the reported per-frame number
  covers inference only.

## Dual-model object detection

The default backend is `combined`. It loads both models lazily and runs them on
the same image:

| Model | File | Purpose | Classes |
| --- | --- | --- | --- |
| Original YOLO11n | `models/yolo11n.pt` | COCO objects, including people | 80 COCO classes |
| Fine-tuned package model | `models/package_best.pt` | Packages only | Class ID 0 = `package` |

Both models use the existing confidence, IoU, image size, max-detection and
device settings. The backend merges both lists into one `RawDetection` result
list, then the existing image and video pipelines convert it to `Detection`
records as before. All COCO detections are kept.

Every detection from the package model is labelled exactly `package`. Its
class ID 0 is never interpreted as `person`. The COCO model still reports
`backpack`, `handbag`, `suitcase` or `bottle` by their own names. These are never
renamed to `package`.

```python
from detection import CombinedDetectionBackend, Detector

# Default: combined models
detector = Detector()
result = detector.detect_image("input/porch.jpg")

# Original COCO model only
yolo_only = Detector(backend_name="yolo")
```

Register the combined backend with `--backend combined` (default) or the
original backend with `--backend yolo`. The existing `yolo` backend is not
removed.

**Package model limitation:** `package_best.pt` must be present at
`models/package_best.pt` or at `EDGEVEIL_PACKAGE_MODEL_PATH`. This build does not
include it. A missing, empty or invalid model file raises `ModelLoadError` with
the path and the environment variable to check. Package detection accuracy is
not verified until the real model is present and tested on doorway images.

## Module 2 – face detection and privacy masking

The module finds faces in images and videos and masks them before anything is
saved. Raw frames stay in memory only.

### What Module 2 does

- Finds every face in a `.jpg`, `.jpeg` or `.png` image with OpenCV **YuNet**.
- Finds faces in every frame of an `.mp4` video and writes a masked video.
- Masks each face with an opaque **solid mask** (default) or a strong
  **Gaussian blur**.
- Grows each face box by 15 % (configurable), so ears and chin are covered.
- Verifies the mask: the face pixels must change, and the detector runs again on
  the masked frame to look for a face that is still visible.
- Saves only masked images, masked videos and a JSON privacy report.
- Records face detection time, masking time, total time and the face count.
- Keeps no face embeddings, names or identity data, and does no face recognition.

### How face detection works

YuNet is a small ONNX face detector (about 230 KB) that OpenCV runs directly, with
no PyTorch. For each frame it returns a box and a score for each face. The module
clips the boxes to the frame and drops empty boxes.

It detects faces from the front and from the side, but a small or heavily
occluded face below the confidence threshold is missed. Raise the confidence to
mask more faces in doubtful cases, but expect fewer detections.

### Gaussian blur vs solid mask

| Method | What it does | When to use it |
| --- | --- | --- |
| `solid` (default) | Fills the whole face box with one opaque colour. Face pixels are gone. | High security. This is the default and the recommendation for entryway footage. |
| `blur` | Applies a strong Gaussian blur to the face box. | Only when the scene must stay readable, for example to see a delivery. Blurred pixels remain and blur can be attacked in some cases. |

A solid mask is irreversible in the output file. A blur is a reduction of detail,
not removal of the face.

The box margin (default 0.15) grows each box, so hair edges, ears and chin are
covered too. A larger margin is safer, but hides more of the scene.

### Process an image

From `ai-engine`:

```bat
python -m privacy.privacy_processor input\faces\face_single.jpg
```

With a blurred face and a custom colour:

```bat
python -m privacy.privacy_processor input\faces\faces_pair.jpg --method blur --blur 71
python -m privacy.privacy_processor input\faces\faces_pair.jpg --method solid --colour 0,0,0
```

| Flag | Meaning |
| --- | --- |
| `--output PATH` | Masked output path. |
| `--method solid\|blur` | Masking method. Default `solid`. |
| `--blur 51` | Gaussian kernel size. Made odd automatically. |
| `--colour B,G,R` | Solid mask colour. Default `0,0,0`. |
| `--margin 0.15` | Grow each box by this fraction. |
| `--conf 0.6` | Face confidence threshold. |
| `--face-model PATH` | YuNet ONNX model path. |
| `--no-residual-check` | Skip the second detection on the masked frame. Faster, less strict. |

Example output:

```
Detected and masked 2 face(s) in 24.95 ms (solid), privacy=verified
  face conf=0.91 box=(208, 183, 353, 390)
  face conf=0.91 box=(665, 189, 813, 389)
Masked image:  C:\...\ai-engine\output\privacy\images\faces_pair_masked.jpg
Privacy report: C:\...\ai-engine\output\privacy\json\faces_pair_privacy.json
```

### Process a video

```bat
python -m privacy.privacy_processor input\faces\faces_entry.mp4
```

Every frame is detected, masked and written. There is no frame stride, because a
skipped frame would keep an unmasked face. The output keeps the source size and
frame rate and uses the `mp4v` codec.

### Output

| Path | Content |
| --- | --- |
| `output/privacy/images/<name>_masked.<ext>` | Masked image. The only image later modules may use. |
| `output/privacy/videos/<name>_masked.mp4` | Masked video. |
| `output/privacy/json/<name>_privacy.json` | Privacy report with verification. |

A raw input image is never copied to `output/`. The report sets
`raw_image_saved: false` (or `raw_video_saved: false`) and contains no pixels.

Each image result has the fields the module must return:

| Field | Meaning |
| --- | --- |
| `image_path` | Original input path, for traceability only. |
| `masked_image_path` | Masked output. |
| `faces_detected` | Number of faces. |
| `masking_method` | `solid` or `blur`. |
| `processing_time_ms` | Detection + masking + verification. |
| `privacy_status` | `verified`, `no_faces_detected`, `needs_review` or `failed`. |

There are also `detection_time_ms`, `masking_time_ms`, `verification_time_ms`,
`image_width`, `image_height`, the face boxes and the full verification record.

A video result adds `frames_processed`, `total_frames`, `fps`,
`frames_with_faces`, `average_detection_time_ms`, `average_masking_time_ms` and
`average_frame_time_ms`.

### Use the Python interface

```python
from config import PrivacyConfig
from privacy import PrivacyProcessor

processor = PrivacyProcessor(PrivacyConfig(masking_method="solid", box_margin=0.2))
processor.warm_up()

image_result = processor.process_image("input/faces/face_single.jpg")
video_result = processor.process_video("input/faces/faces_entry.mp4")

print(image_result.masked_image_path, image_result.privacy_status)
print(video_result.frames_processed, video_result.average_frame_time_ms)
processor.close()
```

### Privacy verification

`verify_masked_image` checks each detected face region:

1. The pixels inside the expanded box must differ from the raw frame. If a region
   does not change, the status is `failed`.
2. The face detector runs again on the masked frame. A face found there gives the
   status `needs_review`.
3. With no face in the frame the status is `no_faces_detected`.

`verified` means every detected region changed and no face was detected again. It
does **not** promise that zero faces are detectable in every image. A face that
was never detected is never masked. Check privacy with an independent face
detector and with real entryway footage before you rely on it.

### Configuration

`PrivacyConfig` in `config.py` holds the face settings. Environment variables
override them:

| Variable | Default |
| --- | --- |
| `EDGEVEIL_FACE_MODEL_PATH` | `models/face_detection_yunet_2023mar.onnx` |
| `EDGEVEIL_FACE_CONFIDENCE` | `0.6` |
| `EDGEVEIL_FACE_NMS` | `0.3` |
| `EDGEVEIL_FACE_MASKING` | `solid` |
| `EDGEVEIL_FACE_BLUR` | `51` |
| `EDGEVEIL_FACE_COLOUR` | `0,0,0` (B,G,R) |
| `EDGEVEIL_FACE_MARGIN` | `0.15` |
| `EDGEVEIL_FACE_OUTPUT_DIR` | `output/privacy` |
| `EDGEVEIL_FACE_VERIFY_RESIDUAL` | `1` |

The YuNet model is downloaded once into `models/` when it is missing. If the
download fails, download the file by hand from
`https://github.com/opencv/opencv_zoo` and save it under `models/`.

### Face model and dependencies

No new package is needed. `opencv-python` already contains `cv2.FaceDetectorYN`,
which loads the ONNX model. PyTorch, Ultralytics and a GPU are not used by Module
2. The module needs Python 3.11 and the same OpenCV build as Module 1.

### CPU performance on this Windows machine

Measured during this build: Windows 10/11, Python 3.11.4, OpenCV 5.1.0, YuNet
2023mar, confidence 0.6, margin 0.15, residual check on.

| Test | Result |
| --- | --- |
| `face_single.jpg` (512x512, 1 face) | 18.2 ms total (blur 71), 1 face |
| `faces_pair.jpg` (1024x512, 2 faces) | 25.0 ms total (solid), 2 faces |
| `faces_none.jpg` (640x480, 0 faces) | 14.1 ms, 0 faces |
| `faces_entry.mp4` (512x512, 20 frames) | 13.6 ms/frame, 20 faces |

These are Windows desktop numbers, **not** Raspberry Pi 4 numbers. Measure again
on the Pi before you report any latency target.

### Privacy limitations

- A face that the detector misses is not masked. Small, side-turned or occluded
  faces are the usual misses.
- `verified` checks the detected regions only. It is not a guarantee of
  anonymity.
- A solid mask is irreversible in the saved file. A blur only reduces detail.
- The raw frame is in memory during processing. It is not saved, logged or sent,
  but it exists in RAM until the process ends.
- The output folder and the JSON reports hold faces boxes and scores. They never
  hold face images, names or embeddings.
- Do not open the original file for display or upload. Use the masked path.

### For future modules (3, 5, 6)

Later modules must read only `masked_image_path`, `masked_video_path` or the
frames of a masked video. Do not reopen the raw path. A clean example:

```python
from detection import Detector
from privacy import PrivacyProcessor

privacy = PrivacyProcessor()
masked = privacy.process_image("input/faces/face_single.jpg")

# Object detection runs on the masked image only.
objects = Detector().detect_image(masked.masked_image_path, save=False)
```

Face detection stays independent of object detection: the two detectors share
configuration, file checks and JSON helpers, not boxes. Run object detection on
the masked output, so a later module never sees a raw face.

## Module 3 – object tracking

The module gives each detected object a stable ID across video frames. It uses
Module 1 for detection and Module 2 for face masking, and saves only a masked,
annotated video plus a JSON report. The full guide is in
[`tracking/README.md`](tracking/README.md).

```bat
python -m tracking.tracking_processor input\sample_entry.mp4
python -m tracking.tracking_processor input\sample_entry.mp4 --max-missed 20 --iou 0.25
python -m tracking.tracking_processor input\sample_entry.mp4 --classes all
```

| Flag | Meaning |
| --- | --- |
| `--iou 0.3` | Minimum box overlap for a match. |
| `--centroid-ratio 0.1` | Centre gate as a fraction of the frame diagonal. |
| `--max-missed 15` | Missed frames before a track expires. |
| `--min-confirm 3` | Hits before a track is confirmed. |
| `--conf 0.35` | Detection confidence to track. |
| `--classes person` | Classes to track, or `all`. Default person. |
| `--max-frames 100` | Stop after N frames. |
| `--stride 1` | Track every Nth frame. |
| `--output PATH` | Output path. |

Output goes to `output/tracking/{videos,images,json}/`. Example:

```
Processed 30 frame(s) in 1709 ms (56.97 ms/frame).
Tracks: 5 unique, 5 confirmed, 5 expired, average length 28.6 frame(s).
Privacy: verified, 60 face(s) masked.
```

IDs start at 1 and are never reused. A track starts `tentative`, becomes
`confirmed` after 3 hits, becomes `lost` when a frame is missed and `expired`
after 15 missed frames. Faces are masked before the boxes and paths are drawn.

The numbers above are from this Windows desktop, **not** a Raspberry Pi 4.

## Tests

From `ai-engine`:

```bat
python -m pytest tests -q
```

885 tests pass: 24 for Module 1, 50 for Module 2, 58 for Module 3, 120 for
Module 4, 179 for Module 5, 289 for Module 6, 40 for Module 7, 38 for Module 8
and 70 for Module 9 (plus dual-model detection tests). They use fake backends, a
virtual clock and synthetic metadata, so they need no model download, no network,
no serial port, no ESP32 and no camera.

Module 1 tests cover: the detection record and JSON fields, box clipping, config
validation and environment overrides, image output and JSON, empty detections,
missing input files, unsupported types, empty files, video processing, frame
stride, unreadable video, and backend registration.

Module 2 tests cover: face records and box clipping, privacy config, both masking
methods, box margin and clipping, images with one face, many faces and no faces,
invalid paths and types, masked output validity, masked video output, and all
verification statuses. Three extra tests use the real YuNet model and real face
photos; they are skipped when the model or photos are missing.

Module 3 tests cover: single and multiple objects, ID persistence, new IDs,
temporary misses, expiry, class-aware matching, box and path updates, empty
frames, invalid video, video output validity, Module 1 and Module 2 integration,
and face masking in the saved frames. They use synthetic detections, so they do
not measure tracking accuracy. Accuracy needs a labelled video.

Module 4 tests cover: reading validation, stale and future timestamps,
duplicates, sensor timeout, disconnect and reconnect, missing sensors, invalid
messages, all three fusion modes, agreement and confirmation windows, fallback on
and off, camera hold and sleep, mock wake and sleep events, all twelve simulated
scenarios, and the serial reconnect limit. They use simulated timestamps, so they
do not measure real sensor accuracy.

Module 5 tests cover: all six event types, package delivery only with explicit
package-class evidence, package removal timeouts, temporary detection failures,
duplicates, night hours crossing midnight, timezone handling, loitering
threshold and early exit, repeated track IDs, lost and expired tracks, missing
tracking information, sensor disconnection and stale readings, conflicting
evidence, unknown activity, event deduplication, invalid timestamps, multiple
people and packages, privacy-safe metadata, adapters, CLI and integration with
synthetic or mock Module 1-4 outputs. Package tests use synthetic package-class
observations; the COCO model has no package class, so these tests do not measure
real package detection.

Module 6 tests cover: every event type and base score, category boundaries,
minimum and maximum clamping, night adjustment rules, loitering dwell bands,
sensor agreement, disconnected and stale sensors, repeated activity, away mode,
package delivery and removal evidence, missing confidence and evidence, invalid
event types, duplicate event IDs, history expiration and maximum size, recent
high-risk lookup, JSON serialisation, configuration validation, the CLI, and
integration with real Module 5 `EventRecord` objects. Risk tests use synthetic
events; they do not calibrate the heuristic scores against real incidents.

### Manual face tests

1. Get one real face photo and save it as `input/faces/face_single.jpg`:
   ```bat
   curl -L "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/lena.jpg" -o input\faces\face_single.jpg
   ```
2. Build the fixtures:
   ```bat
   python tests\create_face_fixtures.py
   ```
   This writes `faces_pair.jpg`, `faces_none.jpg` and `faces_entry.mp4` into
   `input/faces/`.
3. Run both methods and open the masked files:
   ```bat
   python -m privacy.privacy_processor input\faces\face_single.jpg --method solid
   python -m privacy.privacy_processor input\faces\face_single.jpg --method blur
   python -m privacy.privacy_processor input\faces\faces_pair.jpg
   python -m privacy.privacy_processor input\faces\faces_entry.mp4
   ```
4. Check that no face is visible in `output/privacy/images/` and
   `output/privacy/videos/`.
5. Try a bad case: `python -m privacy.privacy_processor input\missing.jpg` must
   print a clear error and exit with code 1.

### Manual tracking test

1. Use a short clip of people walking past a door, for example
   `input\sample_entry.mp4`.
2. Run:
   ```bat
   python -m tracking.tracking_processor input\sample_entry.mp4
   ```
3. Open `output/tracking/videos/sample_entry_tracked.mp4`. Check that each person
   keeps one ID, the paths follow the walk, and no face is visible.
4. Open `output/tracking/json/sample_entry_tracking.json` for the track list and
   the per-frame rows.
5. Compare `unique_tracks` with the number of people in the clip. More tracks than
   people usually means an occlusion split. Try `--max-missed 25`.

### Manual test

1. Put a jpg/png in `input/`, for example:
   ```bat
   curl -L "https://ultralytics.com/images/bus.jpg" -o input\sample_people.jpg
   ```
2. Run `python -m detection.image_detection input\sample_people.jpg`.
3. Check `output/images/` and `output/json/`.
4. Put a short `.mp4` in `input/`, run `python -m detection.video_detection input\your_clip.mp4`, and check `output/videos/`.
5. Try a bad case: `python -m detection.image_detection input\missing.jpg`. It must print a clear `file not found` error and exit with code 1.

## Raspberry Pi 4 notes

- Use 64-bit Raspberry Pi OS, Python 3.11.
- Install `torch` CPU wheels and `opencv-python-headless` on the Pi.
- Keep the model at `models/yolo11n.pt` and the confidence at 0.35 to start.
- The code uses only `pathlib`, OpenCV and Ultralytics, so it runs unchanged.
- No NVIDIA H200 is needed or used by this module.
- Module 2 adds no package. YuNet runs through `cv2.FaceDetectorYN` in the same
  OpenCV build, so the Pi needs nothing more. The face model is small (about 230
  KB) and much lighter than YOLO11n. Measure face latency on the Pi 4 before you
  quote it.
- Module 3 adds no package. The tracker uses only Python, NumPy and OpenCV. Its
  own cost is small; detection and face masking dominate the frame time. Use
  `--no-residual-check` or `--stride 2` on the Pi if the frame rate is too low.
- Module 4 adds `pyserial` (small, no build tools). On the Pi set
  `EDGEVEIL_SERIAL_PORT=/dev/ttyUSB0`. The fusion logic itself costs about 2 µs per
  decision here, but the Pi loop must still be measured. The Pi camera controller
  is not implemented yet.
- Module 5 adds **no package**. It is pure standard-library Python and has no
  OpenCV, NumPy, serial or network code. Its own cost is small, but measure the
  event loop on the Pi 4 before quoting a latency number.
- Module 6 adds **no package**. It is pure standard-library Python and keeps only
  a small bounded history in memory. Measure the scoring loop on the Pi 4 before
  quoting a latency number.

## Future integration

Modules 2, 3, 5 and 6 should import `Detector` and use `detect_image` /
`detect_video`. They should read `Detection` objects or `to_dict()` output, and
should not parse annotated images. Later modules can add tracking IDs or event
labels on top of the same records.

Module 4 in front of the AI chain:

```
ESP32 sensors -> serial -> Sensor Processor -> Fusion Engine -> Camera Controller
    -> Raspberry Pi camera -> Module 1 detection -> Module 2 masking -> Module 3 tracking
    -> Module 5 event classification (metadata only)
    -> Module 6 risk scoring (metadata only, heuristic scores)
```

The fusion decision is a separate process from the AI chain. A slow frame must not
delay a wake decision, and a sensor failure must be visible in `status()`. Module 5
reads Module 1 detections, Module 3 observation rows, Module 2 privacy status and
Module 4 decisions through adapters. It never stores or transmits raw frames.

## Module 4 – sensor fusion

The module decides when the camera runs. A PIR sensor detects motion and an mmWave
sensor detects human presence. The fusion engine combines them with configurable
timing windows and calls `wake_camera()` or `sleep_camera()` on a controller. The
full guide is in [`sensor_fusion/README.md`](sensor_fusion/README.md).

Two environments are supported:

- **Simulation** – runs entirely on this machine with a virtual clock. No hardware.
- **Hardware** – reads JSON lines from an ESP32 over serial with `pyserial`.

```bat
python -m sensor_fusion.fusion_simulator --list
python -m sensor_fusion.fusion_simulator --scenario pir_only --mode strict --verbose
python -m sensor_fusion.fusion_simulator --scenario all --mode all
python -m sensor_fusion.fusion_simulator --scenario stale_data --mode standard --json output\sensor_fusion\reports\fusion.json
```

| Mode | Wake rule |
| --- | --- |
| `strict` | Both sensors active within `agreement_window_seconds` (default 3 s). |
| `standard` | Both sensors agree, or one sensor plus `confirmation_window_seconds` (default 2 s) and the fallback rule (on by default). |
| `sensitive` | Either sensor wakes the camera. |

A wake keeps the camera awake for `camera_hold_seconds` (default 10 s) after the
last trigger. A disconnected, stale, timed-out or missing sensor is `unknown`, never
`inactive`, so a broken cable cannot look like an empty doorway.

Example, `both_together` in strict mode:

```
Scenario: both_together - PIR and mmWave activate together
Mode: strict  duration: 25.0 s  tick: 0.10 s
  messages=4 accepted=4 stale=0 duplicate=0 invalid=0 disconnected=0
  decisions=251 wakes=1 sleeps=1 agreement_rate=1.00 latency=0.0022 ms
  final camera awake=False
```

Measured on this Windows machine (simulated input, 25 s per run): fusion decisions
take about 0.002 ms each. Simulation results show the decision logic only. They are
not real sensor accuracy, false-alarm rate or detection range.

The ESP32 protocol is one JSON line per sample:

```json
{"pir": true, "mmwave": true, "timestamp": "2026-12-14T18:30:00Z"}
```

The serial adapter was tested with a mock transport and a missing port. No ESP32
firmware, PIR sensor or mmWave sensor was available in this build, so hardware
integration is still pending. The Raspberry Pi camera controller is a placeholder
that raises `NotImplementedError`.

`SensorFusionConfig` in `config.py` holds the mode, the windows, the serial port,
the baud rate, the reconnect interval and the simulator settings. Environment
variables such as `EDGEVEIL_FUSION_MODE` and `EDGEVEIL_SERIAL_PORT` override them.

## Module 5 – event classification

The module classifies six event types with deterministic, explainable rules and
no trained model: `PACKAGE_DELIVERED`, `PACKAGE_REMOVED`,
`NIGHT_TIME_PRESENCE`, `DOORSTEP_LOITERING`, `NORMAL_VISITOR` and
`UNKNOWN_ACTIVITY`. The full guide is in
[`event_classification/README.md`](event_classification/README.md).

```bat
python -m event_classification.event_processor --tracking output\tracking\json\sample_entry_tracking.json
python -m event_classification.event_processor --tracking tracking.json --fusion fusion_decision.json --privacy privacy.json
python -m event_classification.event_processor --detections output\json\sample_people_detections.json
```

```python
from config import EventClassificationConfig
from event_classification import EventClassifier, ObjectObservation

classifier = EventClassifier(EventClassificationConfig())
result = classifier.classify(observations, now=stream_end)
for event in result.events:
    print(event.event_type.value, event.confidence, event.evidence)
```

| Check | Rule |
| --- | --- |
| Night presence | Real `person` detection during configured night hours (window may cross midnight). |
| Loitering | Tracked person stays in the doorstep zone for the configured threshold (default 30 s). One alert per presence. |
| Normal visitor | Tracked person enters and leaves below the loitering threshold, without stronger night or loitering evidence. |
| Package delivered | Package-specific class in the zone for the confirmation time and minimum observations. |
| Package removed | Confirmed package missing from the zone for the disappearance timeout. One missing frame is not removal. |
| Unknown activity | Safe low-confidence fallback; sensor data alone never creates an event. |

Every `EventRecord` has `event_id`, `event_type`, start/end timestamps,
`track_ids`, rule-based `confidence`, `evidence`, `source_modules`, `zone_id`,
`status` and JSON-only `metadata`. Raw frame, pixel and raw image/video path keys
are rejected. An optional visual reference is a Module 2 masked output only.

**Package limitation:** the default YOLO11n COCO model has no package class.
Module 5 never renames `suitcase`, `backpack`, `handbag` or `bottle` to package.
Without a configured package-specific detector class, package results are
`unsupported` (no class configured) or `insufficient_evidence` (no package-class
observation). Package tests use synthetic package-class observations and do not
prove real package detection.

`EventClassificationConfig` holds night start/end, timezone, loitering threshold,
visitor dwell threshold, package confirmation time, package disappearance
timeout, doorstep zone, deduplication window and minimum evidence settings.
Environment variables such as `EDGEVEIL_EVENT_NIGHT_START`,
`EDGEVEIL_EVENT_TIMEZONE`, `EDGEVEIL_EVENT_LOITER_SECONDS`,
`EDGEVEIL_EVENT_PACKAGE_TIMEOUT` and `EDGEVEIL_EVENT_DOORSTEP_ZONE` override them.

Module 5 does not calculate risk or severity. That belongs to Module 6.

## Module 6 – risk scoring

The module assigns an explainable risk score from 0 to 100 and a category
(`LOW`, `MODERATE`, `HIGH`, `CRITICAL`) to each Module 5 `EventRecord`. It uses
deterministic Python rules and no trained model, LLM, GPU or database. The full
guide is in [`risk_scoring/README.md`](risk_scoring/README.md).

```bat
python -m risk_scoring.risk_processor --events output\event_classification\reports\sample_events.json
python -m risk_scoring.risk_processor --events sample_events.json --away-mode away
python -m risk_scoring.risk_processor --events sample_events.json --weight NIGHT_TIME_PRESENCE=40
```

```python
from config import RiskScoringConfig
from risk_scoring import RiskEngine

engine = RiskEngine(RiskScoringConfig(away_mode="away"))
assessment = engine.assess(event_record)
print(assessment.risk_score, assessment.risk_category.value, assessment.explanation)
```

| Score | Category |
| --- | --- |
| 0–24 | `LOW` |
| 25–49 | `MODERATE` |
| 50–74 | `HIGH` |
| 75–100 | `CRITICAL` |

Default base scores: `NORMAL_VISITOR` 5, `NIGHT_TIME_PRESENCE` 35,
`DOORSTEP_LOITERING` 40, `PACKAGE_DELIVERED` 10, `PACKAGE_REMOVED` 45,
`UNKNOWN_ACTIVITY` 15. All weights, thresholds, adjustments, night hours, dwell
bands, occupancy mode and history limits are configurable in
`RiskScoringConfig`.

Contextual factors are applied at most once: night time for suspicious event
types only, prolonged loitering dwell bands, fresh sensor confirmation, explicit
Away mode, package removal with explicit package evidence, repeated activity
inside a time window, and an uncertainty policy for missing evidence. Normal
visitors at night get no automatic night adjustment. Stale or disconnected
sensors, unknown occupancy and missing package evidence never add risk.

**Risk score limitation:** scores are configurable heuristic scores, not
statistically calibrated probabilities and not guarantees of real-world danger.
Risk history is in memory only. The engine does not send alerts or control
hardware.

## Module 7 – backend API

A small Flask REST API exposes event records from Module 5 and risk assessments
from Module 6. It keeps the API layer separate from detection, tracking and
risk-scoring logic. Event validation uses `EventRecord.from_dict` and risk
scoring uses `RiskEngine`.

The API accepts **metadata only**. It never accepts, stores or sends raw camera
frames, pixel arrays, binary data, raw image paths or data URIs. The only image
or video references accepted are approved Module 2 masked references, in
`masked_preview_path`, `masked_image_path` or `masked_video_path` under the
privacy output folder or with `masked` in the file name. The API stores its
events and risk assessments in the Module 8 SQLite database. There is no MQTT
yet.

### Run the API

From `ai-engine`:

```bat
python -m api.api_server
python -m api.api_server --host 127.0.0.1 --port 8080
```

The default bind address is `127.0.0.1` and the default port is `5000`. Change
them with `--host` and `--port`, or with environment variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `EDGEVEIL_API_HOST` | `127.0.0.1` | Bind address |
| `EDGEVEIL_API_PORT` | `5000` | Port, 1–65535 |
| `EDGEVEIL_API_MAX_BODY_BYTES` | `65536` | Maximum JSON request body in bytes |

### Endpoints

| Method | Path | Meaning |
| --- | --- | --- |
| `GET` | `/health` | API and service status, module list and record counts |
| `GET` | `/api/events` | List stored event records. Optional `event_type` filter |
| `POST` | `/api/events` | Validate and store event metadata, score it with Module 6 |
| `GET` | `/api/events/<event_id>` | Get one event record |
| `GET` | `/api/risks` | List risk assessments |
| `GET` | `/api/risks/<event_id>` | Get the risk assessment for one event |

Example:

```bat
curl -X POST http://127.0.0.1:5000/api/events -H "Content-Type: application/json" -d @event.json
curl http://127.0.0.1:5000/api/events
curl http://127.0.0.1:5000/api/risks/evt_0123456789abcdef
```

`POST /api/events` accepts a Module 5 `EventRecord` JSON object (the fields from
`EventRecord.to_dict()`). A valid request returns `201` with the stored `event`
and its new `risk_assessment`. A duplicate `event_id` returns `409`.

Error responses are JSON: `{"error": {"code": "...", "message": "..."}}`.
Status codes: `400` for malformed JSON or invalid event metadata, `404` for a
missing event or risk record, `405` for a wrong method, `409` for a duplicate
event, `413` for a body above the size limit, `415` for a non-JSON content type,
and `500` for an unexpected server error.

### Python interface

```python
from api import EventStore, create_app
from config import ApiConfig, RiskScoringConfig

store = EventStore(RiskScoringConfig(away_mode="home"))
app = create_app(ApiConfig(host="127.0.0.1", port=5000), store=store)
```

**API limitations:** the API has no authentication, no TLS and no rate limit.
Keep the default local bind address unless another layer protects the network.
Events and risk assessments persist in SQLite through Module 8. MQTT publishing
is available through Module 9. A database error returns `503` with error code
`database_error`.

## Module 8 – database management

Module 8 stores event metadata from Module 5 and risk assessments from Module 6
in a local SQLite file. SQLite is in the Python standard library, so no extra
package is needed. The database is a single file, runs well on a Raspberry Pi 4B
and uses WAL journal mode with a configurable busy timeout. All SQL queries use
parameter placeholders, never string concatenation.

The API from Module 7 uses this database by default. Endpoints and response
formats do not change. `api.EventStore` is now an alias of
`database.DatabaseEventStore`.

### Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `EDGEVEIL_DATABASE_PATH` | `data/edgeveil.db` | SQLite database file |
| `EDGEVEIL_DATABASE_TIMEOUT_MS` | `5000` | SQLite busy timeout in milliseconds |

```python
from config import DatabaseConfig
from database import DatabaseEventStore

store = DatabaseEventStore(db_path=DatabaseConfig.from_env().database_path)
```

### Tables

| Table | Columns |
| --- | --- |
| `events` | `event_id` (primary key), `event_type`, `start_timestamp`, `end_timestamp`, `track_ids_json`, `confidence`, `evidence_json`, `source_modules_json`, `zone_id`, `status`, `metadata_json`, `created_at` |
| `risk_assessments` | `assessment_id` (primary key), `event_id` (unique, foreign key to `events`), `event_type`, `risk_score`, `risk_category`, `base_score`, `adjustments_json`, `evidence_summary_json`, `explanation`, `assessment_timestamp`, `confidence`, `insufficient_evidence`, `policy_version`, `missing_evidence_json`, `created_at` |
| `system_settings` | `key` (primary key), `value`, `updated_at` |
| `audit_metadata` | `audit_id` (autoincrement primary key), `action`, `entity_type`, `entity_id`, `timestamp`, `details_json` |

The schema has no columns for frames, videos, pixels or binary blobs. Event
metadata still passes the metadata-only and masked-reference checks before it is
stored. Deleting an event also deletes its risk assessment (foreign key cascade)
and writes an audit row.

### Storage methods

`DatabaseEventStore` provides `add_event`, `list_events`, `get_event`,
`event_exists`, `delete_event`, `list_risks`, `get_risk`, `set_setting`,
`get_setting`, `list_settings`, `delete_setting`, `record_audit`, `list_audit`
and `reset`. Duplicate `event_id` values are rejected with `DuplicateEventError`.
The API also supports filters on `GET /api/events?event_type=...` and
`GET /api/risks?event_type=...&risk_category=...`. Database failures return JSON
with status `503` and error code `database_error`.

**Database limitations:** there are no schema migrations yet (schema version is
1), no encryption at rest, no automatic backup and no pruning of old audits.
Repeated-activity risk history in Module 6 stays in memory and is not restored
from SQLite after a restart. All data is local to one SQLite file; concurrent
writers wait for the busy timeout.

## Module 9 – MQTT communication

Module 9 sends and receives EdgeVeil metadata over MQTT using Eclipse Paho.
Only metadata and approved masked-image references are published or received.
Raw camera frames and unmasked images are rejected by the shared metadata
checks.

### Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `EDGEVEIL_MQTT_HOST` | `127.0.0.1` | Broker address |
| `EDGEVEIL_MQTT_PORT` | `1883` | Broker port |
| `EDGEVEIL_MQTT_CLIENT_ID` | `edgeveil-ai-engine` | Client ID |
| `EDGEVEIL_MQTT_USERNAME` | empty | Optional user name |
| `EDGEVEIL_MQTT_PASSWORD` | empty | Optional password |
| `EDGEVEIL_MQTT_KEEPALIVE` | `60` | Keepalive in seconds |
| `EDGEVEIL_MQTT_QOS` | `1` | QoS 0, 1 or 2 |
| `EDGEVEIL_MQTT_TOPIC_PREFIX` | `edgeveil` | Topic prefix |
| `EDGEVEIL_MQTT_TOPIC_EVENTS` | `edgeveil/events` | Override event topic |
| `EDGEVEIL_MQTT_TOPIC_RISK_ALERTS` | `edgeveil/risks/alerts` | Override risk-alert topic |
| `EDGEVEIL_MQTT_TOPIC_SENSOR_PIR` | `edgeveil/sensors/pir` | Override PIR topic |
| `EDGEVEIL_MQTT_TOPIC_SENSOR_MMWAVE` | `edgeveil/sensors/mmwave` | Override mmWave topic |
| `EDGEVEIL_MQTT_TOPIC_COMMANDS` | `edgeveil/commands` | Override command topic |
| `EDGEVEIL_MQTT_TOPIC_STATUS` | `edgeveil/system/status` | Override system status topic |
| `EDGEVEIL_MQTT_TOPIC_DEVICE_HEALTH` | `edgeveil/device/health` | Override device health topic |
| `EDGEVEIL_MQTT_RECONNECT_MIN_DELAY` | `1.0` | Minimum reconnect delay in seconds |
| `EDGEVEIL_MQTT_RECONNECT_MAX_DELAY` | `30.0` | Maximum reconnect delay in seconds |
| `EDGEVEIL_MQTT_TLS` | `0` | Turn on MQTT over TLS |
| `EDGEVEIL_MQTT_TLS_CA_CERTS` | unset | CA certificate file |
| `EDGEVEIL_MQTT_TLS_CERTFILE` | unset | Client certificate file |
| `EDGEVEIL_MQTT_TLS_KEYFILE` | unset | Client key file |
| `EDGEVEIL_MQTT_TLS_INSECURE` | `0` | Skip host name checks |
| `EDGEVEIL_MQTT_MAX_MESSAGE_BYTES` | `65536` | Maximum message size in bytes |

```python
from config import MqttConfig
from mqtt import MqttService

service = MqttService(MqttConfig.from_env())
service.connect()
service.publish_event(event_record, risk_assessment)
service.disconnect()
```

### Topic structure

| Topic | Direction | Purpose |
| --- | --- | --- |
| `edgeveil/sensors/pir` | In | PIR reading from ESP32 |
| `edgeveil/sensors/mmwave` | In | mmWave reading from ESP32 |
| `edgeveil/events` | Out | Module 5 event metadata |
| `edgeveil/risks/alerts` | Out | Module 6 risk alerts for HIGH and CRITICAL risk |
| `edgeveil/commands` | In | Commands for the system |
| `edgeveil/system/status` | In/Out | System status updates |
| `edgeveil/device/health` | Out | Device health |

### Message formats

PIR reading:

```json
{"schema":"edgeveil.sensor.v1","type":"sensor_reading","sensor":"pir","active":true,"timestamp":"2026-01-01T12:00:00Z","confidence":0.9,"device_id":"esp32-01"}
```

mmWave reading uses `"sensor":"mmwave"`. The Module 4 combined format
`{"pir":true,"mmwave":false,"timestamp":"..."}` is also accepted.

Detection event:

```json
{"schema":"edgeveil.event.v1","type":"event","event":{"event_id":"...","event_type":"...","start_timestamp":"...","end_timestamp":"...","track_ids":[],"confidence":0.8,"evidence":[],"source_modules":["detection"],"zone_id":"doorstep","status":"confirmed","metadata":{}}}
```

Risk alert:

```json
{"schema":"edgeveil.risk_alert.v1","type":"risk_alert","risk_assessment":{"assessment_id":"...","event_id":"...","event_type":"...","risk_score":75.0,"risk_category":"HIGH","base_score":40.0,"adjustments":[],"evidence_summary":[],"explanation":"...","assessment_timestamp":"...","confidence":0.8,"insufficient_evidence":false,"policy_version":"1.0","missing_evidence":[]}}
```

Device health:

```json
{"schema":"edgeveil.device_health.v1","type":"device_health","device_id":"esp32-01","status":"online","timestamp":"...","details":{}}
```

Command:

```json
{"schema":"edgeveil.command.v1","type":"command","command":"set_mode","command_id":"cmd-1","parameters":{},"timestamp":"..."}
```

System status:

```json
{"schema":"edgeveil.system_status.v1","type":"system_status","status":"ok","timestamp":"...","details":{}}
```

### Integration

- Incoming PIR and mmWave messages are decoded, validated and passed to
  `SensorProcessor` and `FusionEngine` from Module 4.
- Malformed messages are counted, logged and ignored. Duplicate messages are
  dropped by a bounded deduplication filter.
- `MqttService.handle_message` routes sensor, command, system status and device
  health messages.
- Module 7 `create_app` accepts an optional `publisher`. After an event is
  stored, it calls `publish_event_and_risk`, which sends the event and a risk
  alert for HIGH or CRITICAL risk. A publish failure is logged and does not fail
  the HTTP request.
- `MockMqttClient` lets tests run without a physical broker.

### Module 9 limitations

- No MQTT broker is required for unit tests. The mock client does not test
  network behaviour.
- Automatic reconnection uses Eclipse Paho's built-in loop and configurable
  backoff. Reconnect behaviour depends on the broker and network.
- There are no MQTT authentication certificates bundled. TLS settings are
  configuration only.
- Risk alerts are published only for HIGH and CRITICAL risk categories.
- There is no message persistence or offline queue beyond Paho's in-flight
  handling.
