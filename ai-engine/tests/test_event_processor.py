"""Unit and integration tests for Module 5 adapters, processor and CLI.

Integration inputs are synthetic or mock Module 1-4 records. No camera, video,
serial port or real sensor is used. Package inputs are synthetic package-class
observations, not a working package detector.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

AI_ENGINE_DIR = Path(__file__).resolve().parents[1]
if str(AI_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_ENGINE_DIR))

from config import (  # noqa: E402
    EventClassificationConfig,
    SensorFusionConfig,
    TrackingConfig,
)
from detection import Detection  # noqa: E402
from event_classification.event_classifier import EventClassifier  # noqa: E402
from event_classification.event_models import (  # noqa: E402
    EventType,
    ObjectObservation,
    PrivacyContext,
    SensorContext,
)
from event_classification.event_processor import (  # noqa: E402
    EventProcessingReport,
    EventProcessor,
    main,
    observation_from_detection,
    observations_from_detection_result,
    observations_from_tracking_payload,
    observations_from_tracking_result,
    privacy_context_from_result,
    sensor_context_from_decision,
)
from event_classification.event_utils import EventValidationError  # noqa: E402
from sensor_fusion.fusion_engine import FusionEngine  # noqa: E402
from sensor_fusion.sensor_models import (  # noqa: E402
    SensorHealth,
    SensorSnapshot,
    SensorState,
    SensorStatus,
    SensorType,
)
from tracking import ObjectTracker  # noqa: E402

T = datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)
NIGHT = datetime(2026, 12, 14, 23, 30, 0, tzinfo=timezone.utc)
IN_ZONE = (280.0, 200.0, 360.0, 300.0)
IN_ZONE_2 = (300.0, 200.0, 380.0, 300.0)
OUTSIDE = (500.0, 200.0, 560.0, 300.0)
SUITCASE = (290.0, 230.0, 350.0, 300.0)


def row(
    seconds: float,
    track_id: int | None = 1,
    object_class: str = "person",
    box: tuple[float, float, float, float] = IN_ZONE,
    base: datetime = T,
    status: str = "confirmed",
    confidence: float = 0.9,
) -> dict[str, object]:
    return {
        "frame_number": int(seconds),
        "timestamp": (base + timedelta(seconds=seconds)).isoformat(timespec="milliseconds"),
        "track_id": track_id,
        "object_class": object_class,
        "bounding_box": {"x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3]},
        "confidence": confidence,
        "track_status": status,
    }


def tracking_payload(
    rows: list[dict[str, object]],
    width: int = 640,
    height: int = 480,
) -> dict[str, object]:
    return {
        "type": "video",
        "frames_processed": 10,
        "image_width": width,
        "image_height": height,
        "tracks": [],
        "observations": rows,
    }


def processor(**overrides: object) -> EventProcessor:
    return EventProcessor(EventClassificationConfig(**overrides))  # type: ignore[arg-type]


def fusion_snapshot(pir: SensorState, mmwave: SensorState, moment: datetime) -> SensorSnapshot:
    health = {}
    for sensor, state in ((SensorType.PIR, pir), (SensorType.MMWAVE, mmwave)):
        status = SensorStatus.OK if state is not SensorState.UNKNOWN else SensorStatus.DISCONNECTED
        health[sensor] = SensorHealth(
            sensor=sensor,
            status=status,
            available=state is not SensorState.UNKNOWN,
            state=state,
            age_seconds=0.05,
        )
    return SensorSnapshot(timestamp=moment, health=health)


# --------------------------------------------------------------------------- #
# Adapters
# --------------------------------------------------------------------------- #
def test_observation_from_module1_detection_object() -> None:
    detection = Detection(
        object_class="person",
        confidence=0.91,
        x1=280,
        y1=200,
        x2=360,
        y2=300,
        frame_number=2,
        timestamp=NIGHT.isoformat(),
    )
    observation = observation_from_detection(detection, frame_size=(640, 480))
    assert observation.object_class == "person"
    assert observation.track_id is None
    assert observation.frame_number == 2
    assert observation.confidence == pytest.approx(0.91)
    assert observation.frame_size == (640, 480)
    assert observation.timestamp == NIGHT


def test_observations_from_detection_result_dict_and_object() -> None:
    payload = {
        "image_width": 640,
        "image_height": 480,
        "detections": [
            {
                "object_class": "person",
                "confidence": 0.8,
                "bounding_box": {"x1": 280, "y1": 200, "x2": 360, "y2": 300},
                "frame_number": None,
                "timestamp": T.isoformat(),
            }
        ],
    }
    observations = observations_from_detection_result(payload)
    assert len(observations) == 1
    assert observations[0].frame_size == (640, 480)
    assert observations[0].track_id is None

    fake_result = SimpleNamespace(
        image_width=640,
        image_height=480,
        detections=[
            Detection("person", 0.8, 280, 200, 360, 300, timestamp=T.isoformat())
        ],
    )
    from_object = observations_from_detection_result(fake_result)
    assert len(from_object) == 1
    assert from_object[0].object_class == "person"


def test_observations_from_tracking_payload_keeps_ids_boxes_and_status() -> None:
    payload = tracking_payload(
        [
            row(0, track_id=8, status="confirmed", confidence=0.88),
            row(1, track_id=None, object_class="package", box=SUITCASE, status="observed"),
        ]
    )
    observations = observations_from_tracking_payload(payload)
    assert len(observations) == 2
    assert observations[0].track_id == 8
    assert observations[0].status == "confirmed"
    assert observations[0].frame_size == (640, 480)
    assert observations[1].track_id is None
    assert observations[1].object_class == "package"
    assert observations[1].status == "observed"


def test_observations_from_tracking_payload_requires_observations() -> None:
    with pytest.raises(EventValidationError, match="no 'observations' rows"):
        observations_from_tracking_payload({"tracks": [], "image_width": 640})
    with pytest.raises(EventValidationError, match="must be a list"):
        observations_from_tracking_payload({"observations": "bad"})
    with pytest.raises(EventValidationError, match="timestamp"):
        observations_from_tracking_payload(
            {"observations": [{"object_class": "person", "bounding_box": (1, 1, 5, 5)}]}
        )


def test_observations_from_tracking_result_accepts_path_and_observation_object(
    tmp_path: Path,
) -> None:
    payload = tracking_payload([row(0, track_id=2), row(4, track_id=2, box=OUTSIDE)])
    json_path = tmp_path / "tracking.json"
    json_path.write_text(json.dumps(payload), encoding="utf-8")

    from_path = observations_from_tracking_result(json_path)
    assert len(from_path) == 2
    assert from_path[0].track_id == 2

    fake_result = SimpleNamespace(
        image_width=640,
        image_height=480,
        observations=[from_path[0], from_path[1]],
    )
    from_object = observations_from_tracking_result(fake_result)
    assert len(from_object) == 2

    fake_with_metadata = SimpleNamespace(
        metadata_path=json_path, image_width=640, image_height=480
    )
    from_metadata = observations_from_tracking_result(fake_with_metadata)
    assert len(from_metadata) == 2

    with pytest.raises(EventValidationError, match="Could not find tracking observations"):
        observations_from_tracking_result(SimpleNamespace())


def test_sensor_context_from_fresh_fusion_decision() -> None:
    engine = FusionEngine(SensorFusionConfig(fusion_mode="standard"))
    decision = engine.evaluate(
        fusion_snapshot(SensorState.ACTIVE, SensorState.ACTIVE, NIGHT)
    )
    context = sensor_context_from_decision(decision, now=NIGHT)
    assert context.fresh is True
    assert context.pir_state == "active"
    assert context.mmwave_state == "active"
    assert context.wake_camera is True
    assert context.mode == "standard"
    assert context.reason == "both_sensors_agree"
    assert context.supporting is True


def test_sensor_context_marks_disconnected_and_unknown_decisions_stale() -> None:
    engine = FusionEngine(SensorFusionConfig(fusion_mode="standard"))
    decision = engine.evaluate(
        fusion_snapshot(SensorState.UNKNOWN, SensorState.UNKNOWN, NIGHT)
    )
    context = sensor_context_from_decision(decision, now=NIGHT)
    assert context.fresh is False
    assert context.stale_reason == "sensor_pir_disconnected"
    assert context.usable is False


def test_sensor_context_marks_stale_by_age_or_decision_time() -> None:
    decision = {
        "timestamp": NIGHT.isoformat(),
        "pir_state": "active",
        "mmwave_state": "active",
        "wake_camera": True,
        "mode": "standard",
        "reason": "both_sensors_agree",
        "agreement": True,
        "confidence": 1.0,
        "sensor_health": [{"sensor": "pir", "status": "ok"}, {"sensor": "mmwave", "status": "ok"}],
        "sensor_age_ms": 9000.0,
    }
    by_age = sensor_context_from_decision(decision, now=NIGHT, max_age_seconds=5.0)
    assert by_age.fresh is False
    assert by_age.stale_reason == "sensor_reading_stale"

    fresh_payload = {**decision, "sensor_age_ms": 100.0}
    old = sensor_context_from_decision(
        fresh_payload, now=NIGHT + timedelta(seconds=20), max_age_seconds=5.0
    )
    assert old.fresh is False
    assert old.stale_reason == "sensor_decision_older_than_max_age"

    future = sensor_context_from_decision(
        fresh_payload, now=NIGHT - timedelta(seconds=20), max_age_seconds=5.0
    )
    assert future.fresh is False
    assert future.stale_reason == "sensor_decision_in_future"


def test_sensor_context_from_health_statuses_and_missing_timestamp() -> None:
    for status, expected in (
        ("timeout", "sensor_mmwave_timeout"),
        ("stale", "sensor_mmwave_stale"),
        ("invalid", "sensor_mmwave_invalid"),
    ):
        context = sensor_context_from_decision(
            {
                "timestamp": NIGHT.isoformat(),
                "pir_state": "inactive",
                "mmwave_state": "inactive",
                "sensor_health": [
                    {"sensor": "pir", "status": "ok"},
                    {"sensor": "mmwave", "status": status},
                ],
            },
            now=NIGHT,
        )
        assert context.fresh is False
        assert context.stale_reason == expected

    no_timestamp = sensor_context_from_decision(
        {"pir_state": "active", "mmwave_state": "inactive"}, now=NIGHT
    )
    assert no_timestamp.timestamp == NIGHT
    with pytest.raises(EventValidationError, match="no timestamp"):
        sensor_context_from_decision({"pir_state": "active"})
    with pytest.raises(EventValidationError, match="pir_state"):
        sensor_context_from_decision({"timestamp": NIGHT.isoformat(), "pir_state": "maybe"})


def test_privacy_context_reads_only_masked_path() -> None:
    report = {
        "type": "image",
        "image_path": "C:/secret/raw_face.jpg",
        "masked_image_path": "output/privacy/images/door_masked.jpg",
        "privacy_status": "verified",
        "faces_detected": 2,
    }
    context = privacy_context_from_result(report)
    assert context.verified is True
    assert context.masked_preview_path == "output/privacy/images/door_masked.jpg"
    assert context.faces_detected == 2
    dumped = json.dumps(context.to_dict())
    assert "raw_face" not in dumped
    assert "image_path" not in context.to_dict()

    # Object attributes: raw image_path is present on the object but never read.
    fake_result = SimpleNamespace(
        image_path="C:/secret/raw.png",
        masked_image_path="output/privacy/images/x_masked.png",
        privacy_status="verified",
        faces_detected=1,
    )
    object_context = privacy_context_from_result(fake_result)
    assert object_context.masked_preview_path.endswith("x_masked.png")
    assert "raw.png" not in json.dumps(object_context.to_dict())

    video_report = {
        "video_path": "C:/secret/raw.mp4",
        "masked_video_path": "output/privacy/videos/x_masked.mp4",
        "privacy_status": "no_faces_detected",
        "faces_detected": 0,
    }
    video_context = privacy_context_from_result(video_report)
    assert video_context.masked_preview_path.endswith("x_masked.mp4")
    assert video_context.verified is False


# --------------------------------------------------------------------------- #
# Processor and report
# --------------------------------------------------------------------------- #
def test_process_tracking_payload_generates_events_and_report() -> None:
    event_processor = processor()
    payload = tracking_payload(
        [
            row(0, track_id=3, box=IN_ZONE),
            row(2, track_id=3, box=IN_ZONE_2),
            row(6, track_id=3, box=OUTSIDE),
        ]
    )
    report = event_processor.process_tracking_payload(payload)
    assert isinstance(report, EventProcessingReport)
    assert report.observations == 3
    assert report.frames_processed == 3
    assert report.latency_ms >= 0.0
    assert report.status == "classified"
    assert report.event_counts == {"NORMAL_VISITOR": 1}
    event = report.events[0]
    assert event.event_type is EventType.NORMAL_VISITOR
    assert event.track_ids == (3,)
    assert event.confidence == pytest.approx(0.65)
    data = report.to_dict()
    assert data["type"] == "event_classification"
    assert data["event_count"] == 1
    assert len(data["frame_results"]) == 3
    assert data["package_detection_status"] == "insufficient_evidence"


def test_process_tracking_payload_with_fusion_decision_and_privacy() -> None:
    engine = FusionEngine(SensorFusionConfig(fusion_mode="standard"))
    decision = engine.evaluate(
        fusion_snapshot(SensorState.ACTIVE, SensorState.ACTIVE, NIGHT)
    )
    privacy_report = {
        "image_path": "C:/secret/raw_face.jpg",
        "masked_image_path": "output/privacy/images/night_masked.jpg",
        "privacy_status": "verified",
        "faces_detected": 1,
    }
    night_rows = [
        row(0, track_id=12, box=IN_ZONE, base=NIGHT),
        row(2, track_id=12, box=IN_ZONE_2, base=NIGHT),
    ]
    report = processor().process_tracking_payload(
        tracking_payload(night_rows),
        fusion_decision=decision,
        privacy_result=privacy_report,
        now=NIGHT + timedelta(seconds=2),
    )
    assert len(report.events) == 1
    event = report.events[0]
    assert event.event_type is EventType.NIGHT_TIME_PRESENCE
    assert event.track_ids == (12,)
    # 0.60 base + 0.10 track + 0.10 sensor + 0.05 privacy
    assert event.confidence == pytest.approx(0.85)
    assert "sensor_fusion" in event.source_modules
    assert "privacy" in event.source_modules
    assert event.metadata["sensor_context_used"] is True
    assert event.metadata["masked_preview_path"].endswith("night_masked.jpg")
    assert report.sensor_context == "used"
    assert report.privacy_status == "verified"
    dumped = json.dumps(report.to_dict())
    assert "raw_face" not in dumped
    assert "image_path" not in dumped


def test_process_tracking_payload_ignores_stale_or_disconnected_fusion_decision() -> None:
    stale_decision = {
        "timestamp": (NIGHT - timedelta(seconds=60)).isoformat(),
        "pir_state": "active",
        "mmwave_state": "active",
        "wake_camera": True,
        "mode": "strict",
        "reason": "strict_agreement",
        "sensor_health": [
            {"sensor": "pir", "status": "ok"},
            {"sensor": "mmwave", "status": "ok"},
        ],
        "sensor_age_ms": 100.0,
    }
    night_rows = [row(0, track_id=4, box=IN_ZONE, base=NIGHT)]
    report = processor().process_tracking_payload(
        tracking_payload(night_rows), fusion_decision=stale_decision, now=NIGHT
    )
    event = report.events[0]
    assert event.event_type is EventType.NIGHT_TIME_PRESENCE
    assert event.confidence == pytest.approx(0.70)
    assert "sensor_fusion" not in event.source_modules
    assert report.sensor_context == "ignored_stale"

    disconnected = {
        "timestamp": NIGHT.isoformat(),
        "pir_state": "unknown",
        "mmwave_state": "unknown",
        "wake_camera": False,
        "reason": "no_sensor_data",
        "sensor_health": [{"sensor": "pir", "status": "disconnected"}],
    }
    empty_report = processor().process_tracking_payload(
        tracking_payload([]), fusion_decision=disconnected, now=NIGHT
    )
    assert empty_report.events == ()
    assert empty_report.status == "insufficient_evidence"
    assert any("sensor_context_ignored:sensor_pir_disconnected" in r for r in empty_report.reasons)


def test_process_detection_payload_untracked_day_and_night() -> None:
    day_payload = {
        "image_width": 640,
        "image_height": 480,
        "detections": [
            {
                "object_class": "person",
                "confidence": 0.9,
                "bounding_box": {"x1": 280, "y1": 200, "x2": 360, "y2": 300},
                "frame_number": None,
                "timestamp": T.isoformat(),
            }
        ],
    }
    day_report = processor().process_detection_payload(day_payload)
    assert day_report.event_counts == {"UNKNOWN_ACTIVITY": 1}
    assert day_report.events[0].metadata["reason"] == "person_without_tracking_id"

    night_report = EventProcessor(
        EventClassificationConfig(night_start="22:00", night_end="06:00")
    ).process_detection_payload(
        {
            "image_width": 640,
            "image_height": 480,
            "detections": [
                {
                    "object_class": "person",
                    "confidence": 0.9,
                    "bounding_box": {"x1": 280, "y1": 200, "x2": 360, "y2": 300},
                    "frame_number": None,
                    "timestamp": NIGHT.isoformat(),
                }
            ],
        }
    )
    assert night_report.event_counts == {"NIGHT_TIME_PRESENCE": 1}
    assert night_report.events[0].track_ids == ()


def test_verified_privacy_preview_is_added_to_event_metadata() -> None:
    payload = tracking_payload(
        [row(0, track_id=5, base=NIGHT, box=IN_ZONE)]
    )
    privacy = {
        "masked_image_path": "output/privacy/images/door_masked.jpg",
        "privacy_status": "verified",
        "faces_detected": 1,
    }
    report = processor().process_tracking_payload(
        payload, privacy_result=privacy, now=NIGHT
    )
    event = report.events[0]
    assert event.metadata["masked_preview_path"] == "output/privacy/images/door_masked.jpg"
    assert event.metadata["privacy_status"] == "verified"
    assert "privacy" in event.source_modules


def test_write_report_creates_json_without_raw_frames(tmp_path: Path) -> None:
    event_processor = processor()
    payload = tracking_payload([row(0, track_id=1), row(2, track_id=1, box=OUTSIDE)])
    report = event_processor.process_tracking_payload(payload)
    target = tmp_path / "reports" / "events.json"
    written = event_processor.write_report(report, target)
    data = json.loads(written.read_text(encoding="utf-8"))
    assert data["type"] == "event_classification"
    assert data["event_count"] == 1
    assert data["events"][0]["event_type"] == "NORMAL_VISITOR"
    text = written.read_text(encoding="utf-8")
    for forbidden in ("raw_frame", "image_data", "pixel_data"):
        assert forbidden not in text


# --------------------------------------------------------------------------- #
# Integration with Modules 1-4 (synthetic/mock inputs)
# --------------------------------------------------------------------------- #
def test_module1_detection_integration_night_presence_and_package_limitation() -> None:
    person = Detection("person", 0.9, 280, 200, 360, 300, timestamp=NIGHT.isoformat())
    suitcase = Detection("suitcase", 0.8, 290, 230, 350, 300, timestamp=NIGHT.isoformat())
    result_payload = {
        "image_width": 640,
        "image_height": 480,
        "detections": [person.to_dict(), suitcase.to_dict()],
    }
    report = processor().process_detection_payload(result_payload)
    assert "NIGHT_TIME_PRESENCE" in report.event_counts
    assert "PACKAGE_DELIVERED" not in report.event_counts
    assert report.package_detection_status == "insufficient_evidence"
    # The suitcase is never reported as a package event.
    assert all(event.metadata.get("package_class") != "suitcase" for event in report.events)
    assert any(event.source_modules == ("detection",) for event in report.events)

    suitcase_only = processor().process_detection_payload(
        {
            "image_width": 640,
            "image_height": 480,
            "detections": [suitcase.to_dict()],
        }
    )
    assert "PACKAGE_DELIVERED" not in suitcase_only.event_counts
    assert suitcase_only.event_counts == {"UNKNOWN_ACTIVITY": 1}
    assert suitcase_only.events[0].metadata["object_classes"] == ["suitcase"]


def test_module3_tracker_integration_generates_visitor_event() -> None:
    tracker = ObjectTracker(
        TrackingConfig(
            iou_threshold=0.0,
            centroid_distance_ratio=0.5,
            min_confirmation_frames=1,
            max_missed_frames=2,
            tracked_classes=("person",),
        )
    )
    boxes = [IN_ZONE, IN_ZONE_2, OUTSIDE]
    for frame_number, (seconds, box) in enumerate(
        [(0, IN_ZONE), (2, IN_ZONE_2), (4, OUTSIDE)]
    ):
        moment = T + timedelta(seconds=seconds)
        detection = Detection(
            "person",
            0.9,
            int(box[0]),
            int(box[1]),
            int(box[2]),
            int(box[3]),
            frame_number=frame_number,
            timestamp=moment.isoformat(),
        )
        tracker.update(
            [detection], frame_number=frame_number, timestamp=detection.timestamp, frame_size=(640, 480)
        )
    rows = [observation.to_dict() for observation in tracker.manager.observations]
    assert rows, "Module 3 tracker must produce observation rows"
    payload = tracking_payload(rows)
    report = processor().process_tracking_payload(payload)
    assert report.event_counts == {"NORMAL_VISITOR": 1}
    event = report.events[0]
    assert event.track_ids == (1,)
    assert "tracking" in event.source_modules
    assert event.metadata["dwell_seconds"] == pytest.approx(4.0)
    assert len(boxes) == 3


def test_module4_fusion_integration_supporting_and_stale() -> None:
    engine = FusionEngine(SensorFusionConfig(fusion_mode="strict"))
    decision = engine.evaluate(
        fusion_snapshot(SensorState.ACTIVE, SensorState.ACTIVE, NIGHT)
    )
    context = sensor_context_from_decision(decision, now=NIGHT)
    assert context.reason == "strict_agreement"
    assert context.supporting is True

    night_rows = [row(0, track_id=12, base=NIGHT, box=IN_ZONE)]
    report = processor().process_tracking_payload(
        tracking_payload(night_rows), fusion_decision=decision, now=NIGHT
    )
    event = report.events[0]
    assert event.event_type is EventType.NIGHT_TIME_PRESENCE
    assert event.confidence == pytest.approx(0.80)
    assert "sensor_fusion" in event.source_modules
    assert event.metadata["sensor_context_used"] is True


def test_processor_process_frame_and_observations_without_timestamp() -> None:
    event_processor = processor()
    observation = ObjectObservation(
        object_class="person",
        timestamp=T,
        bounding_box=IN_ZONE,
        confidence=0.9,
        track_id=1,
        frame_size=(640, 480),
    )
    result = event_processor.process_frame([observation])
    assert result.timestamp == "2026-12-14T12:00:00.000+00:00"
    assert result.events == ()
    batch = event_processor.process_observations(
        [observation, ObjectObservation(
            object_class="person",
            timestamp=T + timedelta(seconds=5),
            bounding_box=OUTSIDE,
            confidence=0.9,
            track_id=1,
            frame_size=(640, 480),
        )]
    )
    assert [event.event_type for event in batch.events] == [EventType.NORMAL_VISITOR]


def test_processor_reset_clears_classifier_state() -> None:
    event_processor = processor()
    payload = tracking_payload(
        [row(0, track_id=1, box=IN_ZONE), row(5, track_id=1, box=OUTSIDE)]
    )
    first = event_processor.process_tracking_payload(payload)
    assert first.events
    event_processor.reset()
    second = event_processor.process_tracking_payload(payload)
    assert second.events
    assert event_processor.classifier.processed_frames == 2


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def test_cli_tracking_json_writes_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    payload = tracking_payload(
        [row(0, track_id=1, box=IN_ZONE), row(5, track_id=1, box=OUTSIDE)]
    )
    input_path = tmp_path / "entry_tracking.json"
    input_path.write_text(json.dumps(payload), encoding="utf-8")
    output_path = tmp_path / "entry_events.json"

    code = main(["--tracking", str(input_path), "--output", str(output_path)])
    assert code == 0
    assert output_path.exists()
    data = json.loads(output_path.read_text(encoding="utf-8"))
    assert data["event_counts"] == {"NORMAL_VISITOR": 1}
    out = capsys.readouterr().out
    assert "Events: 1" in out
    assert "NORMAL_VISITOR" in out
    assert "Event report:" in out


def test_cli_detections_json_and_config_overrides(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = {
        "image_width": 640,
        "image_height": 480,
        "detections": [
            {
                "object_class": "person",
                "confidence": 0.9,
                "bounding_box": {"x1": 280, "y1": 200, "x2": 360, "y2": 300},
                "frame_number": None,
                "timestamp": NIGHT.isoformat(),
            }
        ],
    }
    input_path = tmp_path / "night_detections.json"
    input_path.write_text(json.dumps(payload), encoding="utf-8")
    output_path = tmp_path / "night_events.json"

    code = main(
        [
            "--detections",
            str(input_path),
            "--output",
            str(output_path),
            "--night-start",
            "22:00",
            "--night-end",
            "06:00",
            "--timezone",
            "UTC",
            "--package-classes",
            "none",
        ]
    )
    assert code == 0
    data = json.loads(output_path.read_text(encoding="utf-8"))
    assert data["event_counts"] == {"NIGHT_TIME_PRESENCE": 1}
    assert data["package_detection_status"] == "unsupported"
    assert "NIGHT_TIME_PRESENCE" in capsys.readouterr().out


def test_cli_invalid_inputs_return_error(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    assert main(["--tracking", str(missing)]) == 1
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    assert main(["--tracking", str(bad_json)]) == 1
    no_observations = tmp_path / "no_obs.json"
    no_observations.write_text(json.dumps({"tracks": []}), encoding="utf-8")
    assert main(["--tracking", str(no_observations)]) == 1
