# EdgeVeil – Module 5: Event Classification

This module turns object detections, track histories, privacy status and sensor
fusion decisions into explainable, metadata-only events. It uses deterministic
Python rules. It does **not** use an LLM and it does **not** train a new model.

It classifies six event types:

| Event | Meaning |
| --- | --- |
| `PACKAGE_DELIVERED` | A package-specific detection stayed in the doorstep zone for the confirmation time. |
| `PACKAGE_REMOVED` | A previously confirmed package was missing from the zone for the disappearance timeout. |
| `NIGHT_TIME_PRESENCE` | A real person detection occurred during configured night hours. |
| `DOORSTEP_LOITERING` | A tracked person stayed in the doorstep zone for the loitering threshold. |
| `NORMAL_VISITOR` | A tracked person entered and left the doorstep zone below the loitering threshold. |
| `UNKNOWN_ACTIVITY` | Evidence exists but no specific event type can be proven safely. |

It does **not** calculate risk or severity (Module 6), send MQTT, call a backend,
or show a dashboard. It never stores, logs or transmits raw camera frames.

## Files

```
event_classification/
    __init__.py                public exports (lazy processor imports)
    event_models.py            ObjectObservation, contexts, EventRecord, results
    event_rules.py             deterministic predicates, rules, evidence, scores
    package_state_manager.py   package arrival, confirmation, removal
    person_activity_manager.py person presence, loitering, visitor, expiration
    event_classifier.py        stateful orchestrator, fallback and deduplication
    event_processor.py         Module 1-4 adapters, report, CLI
    event_utils.py             time, timezone, zone geometry, IDs, metadata guard
    README.md                  this guide
```

## Architecture

```
Module 1 detections ─┐
Module 3 track rows ─┼─> adapters (event_processor.py) ─> ObjectObservation[]
Module 2 privacy  ───┼─> PrivacyContext   (masked path only)        │
Module 4 fusion   ───┴─> SensorContext    (fresh / stale check)     │
                                                                    v
                                                      EventClassifier
                                         ┌──────────────┴──────────────┐
                                         v                             v
                              PersonActivityManager         PackageStateManager
                                         │                             │
                                         └──────────────┬──────────────┘
                                                        v
                                              EventRuleEngine (rules,
                                              evidence, rule confidence)
                                                        │
                                                        v
                                      deduplication -> EventRecord[]
                                                        │
                                                        v
                                             JSON report (metadata only)
```

The rule engine imports nothing from `detection`, `privacy`, `tracking` or
`sensor_fusion`. The package has no OpenCV, NumPy, serial or network code. Only
`event_processor.py` adapters look at the other modules' output shapes.

## Integration rules

- **Detection** provides object class, score, box, frame number and timestamp.
- **Tracking** provides the persistent track ID, status and per-frame rows. Track
  IDs are preserved in `track_ids`. Lost and expired rows are not fresh
  detections.
- **Privacy** provides `privacy_status` and, only when verified, a masked output
  path. Adapters read `masked_image_path` / `masked_video_path` only. Raw
  `image_path` / `video_path` values are never read or copied.
- **Sensor fusion** is supporting context only. Sensor activation never proves a
  person or package exists. A stale, disconnected, timed-out, invalid or old
  decision is marked `fresh=False` and ignored.
- **Package detections** must use explicit package-specific classes. COCO classes
  such as `suitcase`, `backpack` and `handbag` are never renamed or treated as
  packages.
- Missing package detections are not a removal. Removal needs a confirmed package
  history and the full disappearance timeout.

## Input interfaces

The classifier consumes `ObjectObservation` records and optional contexts.

```python
from datetime import datetime, timedelta, timezone
from config import EventClassificationConfig
from event_classification import EventClassifier, ObjectObservation

T = datetime(2026, 12, 14, 23, 30, tzinfo=timezone.utc)
classifier = EventClassifier(EventClassificationConfig())
observations = [
    ObjectObservation(
        object_class="person",
        timestamp=T,
        bounding_box=(280, 200, 360, 300),
        confidence=0.9,
        track_id=12,
        frame_size=(640, 480),
    )
]
result = classifier.classify_frame(observations, T)
print(result.events[0].event_type.value, result.events[0].evidence)
```

Adapters in `event_processor.py`:

| Function | Input |
| --- | --- |
| `observation_from_detection` | One Module 1 `Detection` or dict. |
| `observations_from_detection_result` | Module 1 result object or JSON dict. |
| `observations_from_tracking_payload` | Module 3 tracking JSON dict with `observations`. |
| `observations_from_tracking_result` | Module 3 result object, dict or metadata path. |
| `privacy_context_from_result` | Module 2 masked result or privacy report dict. |
| `sensor_context_from_decision` | Module 4 `FusionDecision` or dict, with freshness check. |

`ObjectObservation` fields:

| Field | Meaning |
| --- | --- |
| `object_class` | Lower-case detector class, for example `person` or `package`. |
| `timestamp` | Timezone-aware time. A naive timestamp is taken as UTC. |
| `bounding_box` | `(x1, y1, x2, y2)` in pixels; `x2 > x1`, `y2 > y1`. |
| `confidence` | 0.0 - 1.0. |
| `track_id` | Module 3 ID, or `None` when tracking information is missing. |
| `frame_number` | Optional frame index. |
| `frame_size` | Optional `(width, height)`, needed for a normalized zone. |
| `status` | `observed`, `tentative`, `confirmed`, `lost` or `expired`. |

## Event rules

### NIGHT_TIME_PRESENCE

- Needs a valid `person` observation (class in `person_class_names`, confidence
  at least `min_detection_confidence`). Sensor activation alone does not count.
- Compares the timestamp in the configured timezone with `night_start` /
  `night_end`. The start is inclusive and the end is exclusive. A window that
  crosses midnight, for example 22:00 to 06:00, is supported.
- Works with or without a track ID. A tracked continuous night streak emits once.
- Evidence lines include person detected, track ID when present, and the night
  window plus local time.

### DOORSTEP_LOITERING

- Needs a tracked person (Module 3 `track_id`).
- The presence starts when the box centre is inside the doorstep zone. Dwell is
  measured from that entry time.
- A presence that reaches `loitering_threshold_seconds` (default 30 s) and
  `min_person_observations` emits one event per continuous presence.
- Missing frames are tolerated up to `person_absence_timeout_seconds`. A longer
  gap closes the old presence and starts a new one when the track returns.
- An expired track closes the presence at its last seen-in-zone time.

### NORMAL_VISITOR

- A tracked person enters and leaves the zone (observed outside the zone, an
  expired row, or a gap longer than the absence timeout).
- Dwell must be at least `visitor_dwell_threshold_seconds` and below the
  loitering threshold.
- If loitering or night presence was already classified for the same presence,
  no NORMAL_VISITOR event is added. Stronger evidence wins.
- A presence shorter than the visitor dwell threshold becomes `UNKNOWN_ACTIVITY`
  with reason `dwell_below_visitor_threshold` (never a fabricated visitor).

### PACKAGE_DELIVERED

- Needs observations whose class is in `package_class_names` and whose centre is
  inside the doorstep zone.
- A package stays `tentative` until it has stayed for
  `package_confirmation_seconds` and has at least `min_package_observations`
  observations in the zone.
- On confirmation one `PACKAGE_DELIVERED` event is emitted with the package key,
  track ID when present and confirmation evidence. Repeated observations do not
  duplicate it.

### PACKAGE_REMOVED

- Only a previously confirmed package can be removed.
- After the last in-zone observation, a missing package is checked against
  `package_disappearance_timeout_seconds` (default 5 s). One missing frame is a
  temporary detection failure and produces nothing.
- If the package returns to the zone before the timeout, the absence timer
  resets.
- When the timeout is reached, one `PACKAGE_REMOVED` event is emitted with the
  last-seen time, absence duration and timeout evidence. Later frames do not
  repeat it.

### UNKNOWN_ACTIVITY

Safe fallback with status `unknown` and low confidence:

- A person in the zone without a track ID during the day
  (`person_without_tracking_id`).
- A tracked presence shorter than the visitor dwell threshold
  (`dwell_below_visitor_threshold`).
- A non-person, non-package object inside the zone when no other event was
  generated (`unclassified_object`).
- Sensor-only evidence returns no event at all; it is `insufficient_evidence`,
  not an unknown event.

## Confidence score

`confidence` is a documented **rule-based score**, not a calibrated probability.
It is stored with `confidence_kind:
"rule_based_score_not_calibrated_probability"` in the JSON output.

| Rule | Base score |
| --- | --- |
| `NIGHT_TIME_PRESENCE` | 0.60 |
| `DOORSTEP_LOITERING` | 0.70 |
| `NORMAL_VISITOR` | 0.55 |
| `PACKAGE_DELIVERED` | 0.65 + 0.15 confirmation bonus |
| `PACKAGE_REMOVED` | 0.65 + 0.15 timeout bonus |
| `UNKNOWN_ACTIVITY` | 0.20 |

Bonuses: +0.10 for a supporting track ID (where used), +0.10 for fresh active
sensor context, +0.05 for verified Module 2 privacy status. The score is capped
at 0.95. UNKNOWN_ACTIVITY takes no context bonuses.

## Output: EventRecord

| Field | Meaning |
| --- | --- |
| `event_id` | Deterministic ID built from type, time span, identity and track IDs. |
| `event_type` | One of the six event types. |
| `start_timestamp`, `end_timestamp` | ISO 8601 UTC strings; end is not before start. |
| `track_ids` | Module 3 track IDs, preserved. Empty for untracked evidence. |
| `confidence` | Rule-based score 0.0 - 1.0. |
| `evidence` | Human-readable lines that explain the classification. |
| `source_modules` | Modules that supplied evidence, for example `detection`, `tracking`, `sensor_fusion`, `privacy`. |
| `zone_id` | Doorstep zone ID, or `scene` for evidence outside the zone. |
| `status` | `confirmed` or `unknown`. |
| `metadata` | Extra JSON-safe metadata only. No raw frames or pixels. |

Example of one synthetic night-presence record:

```json
{
  "event_id": "evt_4f1c...",
  "event_type": "NIGHT_TIME_PRESENCE",
  "start_timestamp": "2026-12-14T23:30:00.000+00:00",
  "end_timestamp": "2026-12-14T23:30:00.000+00:00",
  "track_ids": [12],
  "confidence": 0.8,
  "confidence_kind": "rule_based_score_not_calibrated_probability",
  "evidence": [
    "Person detected (class 'person', confidence 0.90).",
    "Track ID: 12.",
    "Timestamp 2026-12-14T23:30:00.000+00:00 falls within configured night hours (22:00-06:00 UTC); local time 23:30:00.",
    "Supporting sensor context: PIR active, mmWave active (mode strict, reason strict_agreement)."
  ],
  "source_modules": ["detection", "tracking", "sensor_fusion"],
  "zone_id": "doorstep",
  "status": "confirmed",
  "metadata": {
    "event_rule": "night_time_presence",
    "timezone": "UTC",
    "local_time": "23:30:00",
    "night_start": "22:00",
    "night_end": "06:00",
    "in_doorstep_zone": true,
    "person_observations": 1,
    "max_detection_confidence": 0.9,
    "sensor_context_used": true
  }
}
```

The classification report (CLI) has: `type`, `timestamp`, `status`,
`event_count`, `event_counts`, `events`, `reasons`, `evidence`,
`package_detection_status`, `sensor_context`, `privacy_status`, `observations`,
`frames_processed`, `latency_ms`, and compact `frame_results`.

## Configuration

`EventClassificationConfig` in `config.py`:

| Setting | Default | Meaning |
| --- | --- | --- |
| `night_start` | `22:00` | Night start, local time in `timezone`. |
| `night_end` | `06:00` | Night end, exclusive. |
| `timezone` | `UTC` | IANA name, `UTC`, or fixed offset like `+02:00`. |
| `loitering_threshold_seconds` | `30.0` | Continuous dwell that triggers loitering. |
| `visitor_dwell_threshold_seconds` | `1.0` | Minimum dwell for NORMAL_VISITOR. |
| `package_confirmation_seconds` | `2.0` | Time a package must stay in the zone. |
| `package_disappearance_timeout_seconds` | `5.0` | Missing time before removal. |
| `doorstep_zone` | `(0.25, 0.20, 0.75, 0.95)` | Zone rectangle; box centre must be inside. |
| `doorstep_zone_id` | `doorstep` | Zone ID written to events. |
| `doorstep_zone_normalized` | `True` | True: fractions of frame width/height. False: pixels. |
| `event_dedup_window_seconds` | `60.0` | Suppress the same event identity inside this window. 0 disables. |
| `min_detection_confidence` | `0.35` | Minimum object score. |
| `min_person_observations` | `1` | Minimum observations for loitering. |
| `min_package_observations` | `2` | Minimum in-zone observations for confirmation. |
| `person_absence_timeout_seconds` | `3.0` | Gap that ends a person presence. |
| `sensor_max_age_seconds` | `5.0` | Max age of supporting sensor context. |
| `person_class_names` | `("person",)` | Classes treated as people. |
| `package_class_names` | `("package",)` | Explicit package classes. Empty means unsupported. |
| `output_dir` | `output/event_classification` | Report root. |

Environment variables:

| Variable | Default |
| --- | --- |
| `EDGEVEIL_EVENT_NIGHT_START` | `22:00` |
| `EDGEVEIL_EVENT_NIGHT_END` | `06:00` |
| `EDGEVEIL_EVENT_TIMEZONE` | `UTC` |
| `EDGEVEIL_EVENT_LOITER_SECONDS` | `30.0` |
| `EDGEVEIL_EVENT_VISITOR_DWELL` | `1.0` |
| `EDGEVEIL_EVENT_PACKAGE_CONFIRM` | `2.0` |
| `EDGEVEIL_EVENT_PACKAGE_TIMEOUT` | `5.0` |
| `EDGEVEIL_EVENT_DOORSTEP_ZONE` | `0.25,0.20,0.75,0.95` |
| `EDGEVEIL_EVENT_ZONE_ID` | `doorstep` |
| `EDGEVEIL_EVENT_ZONE_NORMALIZED` | `1` |
| `EDGEVEIL_EVENT_DEDUP_WINDOW` | `60.0` |
| `EDGEVEIL_EVENT_MIN_CONF` | `0.35` |
| `EDGEVEIL_EVENT_MIN_PERSON_OBS` | `1` |
| `EDGEVEIL_EVENT_MIN_PACKAGE_OBS` | `2` |
| `EDGEVEIL_EVENT_PERSON_ABSENCE` | `3.0` |
| `EDGEVEIL_EVENT_SENSOR_MAX_AGE` | `5.0` |
| `EDGEVEIL_EVENT_PERSON_CLASSES` | `person` |
| `EDGEVEIL_EVENT_PACKAGE_CLASSES` | `package` (`none` disables packages) |
| `EDGEVEIL_EVENT_OUTPUT_DIR` | `output/event_classification` |

The normalized zone needs the frame size (`image_width`, `image_height` in Module
3 metadata, or `frame_size` on observations). Without a frame size an observation
cannot be placed in a normalized zone, so it produces no zone event.

## Running the module

From `ai-engine`:

```bat
python -m pytest tests\test_event_models.py tests\test_event_rules.py tests\test_package_state_manager.py tests\test_person_activity_manager.py tests\test_event_classifier.py tests\test_event_processor.py -q
```

Full suite:

```bat
python -m pytest tests -q
```

Classify Module 3 tracking metadata (metadata only, no video opened):

```bat
python -m event_classification.event_processor --tracking output\tracking\json\sample_entry_tracking.json
```

With optional Module 4 fusion decision and Module 2 privacy report:

```bat
python -m event_classification.event_processor --tracking output\tracking\json\sample_entry_tracking.json --fusion output\sensor_fusion\reports\fusion.json --privacy output\privacy\json\door_privacy.json
```

Classify Module 1 detections (no track IDs; daytime people become UNKNOWN_ACTIVITY):

```bat
python -m event_classification.event_processor --detections output\json\sample_people_detections.json
```

Useful flags: `--output PATH`, `--now ISO8601`, `--night-start HH:MM`,
`--night-end HH:MM`, `--timezone NAME`, `--loiter SECONDS`,
`--visitor-dwell SECONDS`, `--package-confirm SECONDS`,
`--package-timeout SECONDS`, `--dedup-window SECONDS`, `--zone x1,y1,x2,y2`,
`--zone-id ID`, `--zone-pixel`, `--package-classes none`, `--min-conf 0.35`.

## Tests

Module 5 adds **179 tests** across six files:

- `test_event_models.py` – enums, observation validation, Module 1/3 dict
  conversion, sensor/privacy contexts, event candidate/record validation,
  metadata privacy guard, timestamps, timezones, night window, zone geometry,
  deterministic IDs, JSON output.
- `test_event_rules.py` – config defaults/validation/environment overrides, zone
  containment, night crossing midnight, person/package predicates, COCO class
  non-renaming, supporting context, confidence bonuses and caps, evidence lines.
- `test_package_state_manager.py` – confirmation time and observation minimums,
  valid/invalid package classes, removal timeout, temporary failures, leaving
  the zone, duplicates, untracked box matching, multiple packages, reappearance,
  lost/expired rows, reset.
- `test_person_activity_manager.py` – visitor threshold, loitering once per
  presence, loitering suppresses visitor, missing frames, long gaps, lost and
  expired tracks, night presence once per streak, night suppresses visitor,
  timezone/night transition, multiple people, filtering, reset.
- `test_event_classifier.py` – all twenty required behaviours: package delivery
  with and without evidence, removal, temporary failure, duplicates, night/day
  presence, midnight crossing, loitering, early exit, repeated track detections,
  expiration, missing tracking, sensor disconnection/staleness, conflicting
  evidence, unknown activity, deduplication, invalid timestamps, multiple people
  and packages, privacy preview, batch flushing, reset.
- `test_event_processor.py` – adapters, reports, CLI errors and success, and
  integration with real Module 1 `Detection`, real Module 3 `ObjectTracker`
  rows, mock Module 2 privacy reports and real Module 4 `FusionEngine` decisions.

The complete project suite is **431 passed**.

## Package detection limitations

**Real package detection is not implemented and does not work today.**

- The default YOLO11n COCO model has no `package` class. COCO can report
  `suitcase`, `backpack`, `handbag` or `bottle`. Module 5 never treats those as
  packages and never renames them.
- `package_class_names` defaults to `("package",)`. This is the configurable hook
  for a future package-specific detector. With COCO output, no observation has
  that class, so the result reports `package_detection_status:
  "insufficient_evidence"` and creates no package event.
- With `package_class_names=()` it reports `"unsupported"`.
- `"available"` only means at least one observation uses a configured package
  class. It does not prove that the detector is accurate.
- All package tests in this module use **synthetic package-class observations**.
  They verify the state machine and rules only. They are not evidence of real
  package detection accuracy. That needs a trained, validated package model and
  labelled doorway footage.

## Privacy and safety

- `EventRecord.metadata` is checked for JSON values only. Keys such as
  `raw_frame`, `frame`, `pixels`, `image_path`, `video_path` and any `raw_*` key
  raise `EventValidationError`. Binary values and NumPy-like objects are rejected.
- The only visual reference allowed is `masked_preview_path`, taken from Module 2
  `masked_image_path` or `masked_video_path`.
- Module 5 never opens a video or image. The CLI reads JSON metadata files and
  writes one JSON report.
- Sensor fusion alone cannot create an event. Stale, disconnected, timed-out,
  invalid or old decisions are ignored.
- Invalid timestamps raise `EventValidationError` and create no event. Future
  observations are ignored with reason `future_observation_ignored`.

## Limitations

- **Simulated/synthetic tests only.** No real doorway footage, package model or
  labelled dataset was used. These tests do not measure classification accuracy,
  false-alarm rate or missed-event rate on a real entryway.
- **2D zone only.** Membership uses the box centre in a rectangular zone. Depth,
  identity, face recognition and appearance are not used.
- **No re-identification.** If Module 3 splits or swaps an ID, Module 5 sees two
  tracks. A long occlusion resets presence and night streak state.
- **Clock assumptions.** Timestamps must be roughly correct and timezone-aware.
  Naive timestamps are treated as UTC.
- **Presence gap.** A person who stays in the zone but is not detected for longer
  than `person_absence_timeout_seconds` starts a new presence. A person still in
  the zone at the end of a stream is closed as a visitor only after an exit,
  expiration, absence timeout or explicit `now` flush.
- **Normal visitor dwell.** A very short pass below `visitor_dwell_threshold_seconds`
  is UNKNOWN_ACTIVITY, not NORMAL_VISITOR.
- **Package detector required.** Default COCO detections cannot create package
  events. See the package limitation above.
- **No risk score.** Severity, response priority and notification belong to
  Module 6 and are not implemented here.
- **No Pi measurement yet.** The module is pure standard-library Python and very
  light, but measure latency on the Raspberry Pi 4 before quoting a number. The
  tests ran on Windows.

## Next work

- Train, export and validate a package-specific detector, add its class name to
  `package_class_names`, and test with real doorway footage.
- Calibrate zone coordinates, night hours, loitering threshold and package
  timeouts for the real door.
- Connect Module 6 to `EventRecord.to_dict()` and keep risk scoring separate.
