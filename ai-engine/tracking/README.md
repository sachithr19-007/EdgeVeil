# EdgeVeil – Module 3: Object Tracking

This module gives each detected object a stable ID across the frames of a video.
It uses Module 1 for detection and Module 2 for face masking. It saves only a
masked, annotated video and a JSON metadata file.

No frame is sent anywhere. No raw frame is saved. No new package is needed.

## What this module does

- Reads an MP4 video frame by frame.
- Detects objects with Module 1 (YOLO11n).
- Matches detections to existing tracks with IoU and centroid distance.
- Gives every new object a unique ID that is never reused.
- Keeps the same ID while the object is visible, and across a few missed frames.
- Expires tracks that miss too many frames.
- Stores the box, centre, score, status and path of every track.
- Masks faces with Module 2 before drawing anything.
- Draws boxes, IDs, class names, scores and paths on the masked frame.
- Writes a masked annotated video and a tracking JSON report.
- Handles one image too, for a quick check.

Person tracking is the priority. By default only `person` detections are
tracked. Set `--classes all` (or `EDGEVEIL_TRACK_CLASSES=all`) to track every
class from the model.

## Files

```
tracking/
    __init__.py            public exports
    object_tracker.py      IoU + centroid matching, ID assignment
    track_manager.py       track list, lifecycle, stats, metadata rows
    tracking_processor.py  image and video pipeline, CLI
    tracking_utils.py      geometry, Track record, drawing
```

## Architecture

```
frame (RAM)
   |
   +-- Module 1 Detector ---------> detections (box, class, score)
   |                                    |
   |                             ObjectTracker.update()
   |                                    |
   |                             TrackManager -> tracks (ID, status, history)
   |
   +-- Module 2 FaceDetector -----> faces
   |        mask_faces()           masked frame
   |        verify_masked_image()  privacy status
   |
   +-- draw_tracks(masked, tracks) -> masked + annotated frame -> MP4
```

The detector returns `Detection` records from Module 1. The tracker consumes
them and returns `Track` records. The drawing code runs last, on the masked
frame, so no face pixel is ever drawn back.

## ID assignment

- Each new object that matches no track gets the next ID (1, 2, 3, ...).
- IDs increase by one and are never reused, even after a track expires.
- Confirmed tracks pick a matching detection before tentative tracks. This keeps
  an ID on the object that already held it.
- A detection can join only one track, and a track can take only one detection in
  a frame. This prevents two tracks from copying one box.
- Matching is class aware. A `person` track never takes a `bus` detection, and
  the class of a track does not change.

## IoU and centroid matching

For every pair of one track and one detection of the same class:

1. Compute IoU (box overlap).
2. Compute the distance between the box centres.
3. Accept the pair when IoU is at least `iou_threshold`, **or** the distance is at
   most `centroid_distance_ratio` × the frame diagonal.
4. Score the pair as `IoU + 0.3 × proximity` and take pairs best first.

The centroid gate helps with small, fast objects. A person can move further than
their own box width between frames.

Defaults: IoU 0.3, centroid ratio 0.1 (80 px on a 640x480 frame).

## Track lifecycle

| Status | Meaning |
| --- | --- |
| `tentative` | New track. Fewer than `min_confirmation_frames` hits. Drawn with a solid box. |
| `confirmed` | Enough hits. The normal state. |
| `lost` | Confirmed track without a detection in this frame. Drawn with a thin box. |
| `expired` | Missed more than `max_missed_frames` frames. Removed from the active set. |

A lost track that gets a detection again returns to `confirmed` with the same ID.
At the end of a video, the tracks that are still active are marked `expired` so
the report closes every track.

## Configuration

`TrackingConfig` in `config.py`:

| Setting | Default | Meaning |
| --- | --- | --- |
| `iou_threshold` | `0.3` | Minimum overlap for a match. |
| `centroid_distance_ratio` | `0.1` | Centre gate as a fraction of the frame diagonal. |
| `max_missed_frames` | `15` | Missed frames before a track expires. |
| `min_confirmation_frames` | `3` | Hits before a track is confirmed. |
| `max_track_history` | `50` | Stored path points per track. |
| `confidence_threshold` | `0.35` | Minimum detection score to track. |
| `tracked_classes` | `("person",)` | Classes to track. Empty means all. |
| `frame_stride` | `1` | Track every Nth frame. Keep 1 for stable IDs. |
| `max_frames` | `0` | Stop after N frames. 0 means all. |
| `save_video` | `True` | Write the masked annotated video. |
| `save_metadata` | `True` | Write the tracking JSON. |
| `show_trajectory` | `True` | Draw the path. |
| `trajectory_length` | `30` | Path points drawn. |
| `output_dir` | `output/tracking` | Output root. |

Environment variables:

| Variable | Default |
| --- | --- |
| `EDGEVEIL_TRACK_IOU` | `0.3` |
| `EDGEVEIL_TRACK_CENTROID_RATIO` | `0.1` |
| `EDGEVEIL_TRACK_MAX_MISSED` | `15` |
| `EDGEVEIL_TRACK_MIN_CONFIRM` | `3` |
| `EDGEVEIL_TRACK_HISTORY` | `50` |
| `EDGEVEIL_TRACK_CONFIDENCE` | `0.35` |
| `EDGEVEIL_TRACK_CLASSES` | `person` (`all` for every class) |
| `EDGEVEIL_TRACK_OUTPUT_DIR` | `output/tracking` |

Face masking uses `PrivacyConfig` from Module 2: method, blur strength, colour,
margin and face model.

## CLI

From `ai-engine`:

```bat
python -m tracking.tracking_processor input\sample_entry.mp4
```

Options:

| Flag | Meaning |
| --- | --- |
| `--output PATH` | Output video or image path. |
| `--iou 0.3` | IoU threshold. |
| `--centroid-ratio 0.1` | Centroid gate. |
| `--max-missed 15` | Missed frames before expiry. |
| `--min-confirm 3` | Hits before confirmation. |
| `--conf 0.35` | Detection confidence. |
| `--classes person,car` | Classes to track, or `all`. |
| `--max-frames 100` | Stop after N frames. |
| `--stride 1` | Track every Nth frame. |
| `--method solid\|blur` | Face masking method. |
| `--no-trajectory` | Do not draw paths. |
| `--no-metadata` | Do not write JSON. |
| `--no-residual-check` | Faster face check. |

Example output:

```
Processed 30 frame(s) in 1709 ms (56.97 ms/frame).
Tracks: 5 unique, 5 confirmed, 5 expired, average length 28.6 frame(s).
Privacy: verified, 60 face(s) masked.
Tracked video:   C:\...\ai-engine\output\tracking\videos\sample_entry_tracked.mp4
Tracking JSON:   C:\...\ai-engine\output\tracking\json\sample_entry_tracking.json
```

An image input runs the same detection, masking and drawing once. A single image
gives tentative tracks only, because there is no motion.

## Python API

```python
from config import TrackingConfig
from tracking import TrackingProcessor

processor = TrackingProcessor(TrackingConfig(max_missed_frames=20))
processor.warm_up()
result = processor.process_video("input/sample_entry.mp4")

print(result.output_video_path)
print(result.metadata_path)
print(result.frames_processed, result.unique_tracks, result.confirmed_tracks)
print(result.average_frame_time_ms, result.privacy_status)
processor.close()
```

Tracker only, without the pipeline:

```python
from config import TrackingConfig
from tracking import ObjectTracker

tracker = ObjectTracker(TrackingConfig())
for frame_number, detections in enumerate(detections_per_frame):
    tracks = tracker.update(detections, frame_number)
    for track in tracks:
        print(track.track_id, track.object_class, track.bounding_box, track.status)
```

### Output paths

| Path | Content |
| --- | --- |
| `output/tracking/videos/<name>_tracked.mp4` | Masked annotated video. |
| `output/tracking/images/<name>_tracked.<ext>` | Masked annotated image. |
| `output/tracking/json/<name>_tracking.json` | Tracks, rows and timings. |

Only masked output is written. A raw input is never copied to `output/`.

### Metadata format

```json
{
  "type": "video",
  "frames_processed": 30,
  "unique_tracks": 5,
  "average_frame_time_ms": 56.97,
  "average_detection_time_ms": 24.14,
  "average_tracking_time_ms": 0.09,
  "faces_detected": 60,
  "privacy_status": "verified",
  "raw_video_saved": false,
  "tracks": [
    {
      "track_id": 1,
      "object_class": "person",
      "first_frame": 0,
      "last_frame": 29,
      "duration_frames": 30,
      "hits": 30,
      "status": "expired",
      "trajectory": [[0, 224.5, 280.5], [1, 226.0, 280.0]]
    }
  ],
  "observations": [
    {
      "frame_number": 0,
      "timestamp": "2026-12-14T18:10:21.786+00:00",
      "track_id": 1,
      "object_class": "person",
      "bounding_box": { "x1": 178, "y1": 179, "x2": 271, "y2": 382 },
      "centroid": [224.5, 280.5],
      "confidence": 0.9011,
      "track_status": "tentative"
    }
  ]
}
```

`observations` has one row for each active track in each frame. A later event
module can read this file and does not need the video.

## Tests

```bat
python -m pytest tests\test_object_tracker.py tests\test_track_manager.py tests\test_tracking_processor.py -q
```

58 tests. They use synthetic detections, so they are deterministic. They cover
single and multiple objects, ID persistence, new IDs, missed frames, expiry,
class-aware matching, box and path updates, empty frames, invalid video, video
output validity, Module 1 and Module 2 integration, and face masking in the saved
frames.

These tests check the logic, **not** tracking accuracy. Accuracy needs a labelled
video with ground-truth boxes. Do not claim an accuracy number without that
dataset.

### Real entryway video

1. Put a clip of your entryway in `input/`, for example `input/entryway.mp4`.
   Use 10-30 seconds, daylight, one or two people.
2. Run:
   ```bat
   python -m tracking.tracking_processor input\entryway.mp4 --classes person
   ```
3. Open `output/tracking/videos/entryway_tracked.mp4`. Check:
   - one ID stays on each person,
   - no face is visible,
   - paths follow the walking direction.
4. Open the JSON and compare `unique_tracks` with the number of people in the clip.
   More tracks than people usually means an occlusion split.
5. Repeat with a larger `--max-missed` (for example 25) if people are often hidden
   behind each other.

## Performance on this Windows machine

Measured during this build: `sample_entry.mp4`, 640x480, 30 frames, 10 fps,
YOLO11n, YuNet, solid mask, residual face check on.

| Measure | Result |
| --- | --- |
| Frames processed | 30 |
| Average time per frame | 56.97 ms |
| Average detection time | 24.14 ms |
| Average tracking time | 0.09 ms |
| Average masking and verification time | 29.81 ms |
| Unique tracks | 5 |
| Confirmed tracks | 5 |
| Expired tracks | 5 |
| Average track length | 28.6 frames |

The tracker itself is very cheap (about 0.1 ms per frame). Detection and face
masking dominate the frame time.

These are Windows desktop numbers, **not** Raspberry Pi 4 numbers. Do not use
them for a Pi KPI. Measure on the Pi 4.

## Raspberry Pi 4 considerations

- The tracker is pure Python, NumPy and OpenCV. It adds no new dependency.
- Keep the frame small (640x480) and the model at `yolo11n.pt`.
- `--no-residual-check` removes the second face detection per frame and roughly
  cuts the masking time.
- `--stride 2` halves detection work, but IDs get less stable. Use it only if
  the frame rate is too low.
- `max_track_history` 50 is small. A larger value costs little, but drawing more
  path points costs time.
- Expect laptop-class numbers to be several times faster than the Pi 4. Measure
  again.

## Limitations

- No appearance model and no re-identification. If two people cross, or one
  leaves and another enters at the same place within `max_missed_frames`, an ID
  can move to the wrong person.
- A long occlusion (more than `max_missed_frames`) starts a new ID.
- Crowded scenes with heavy overlap can split one person into two tracks or swap
  IDs. IoU matching has no memory of appearance.
- The tracker follows the detector. A missed detection is a missed update.
- Faces are masked with Module 2 before drawing, but a face the face detector
  misses stays unmasked. See the Module 2 limits.
- The masks and boxes sit on the same frame. A face mask is not extended under a
  box label.
- No event classification, risk score, MQTT or backend is part of this module.
