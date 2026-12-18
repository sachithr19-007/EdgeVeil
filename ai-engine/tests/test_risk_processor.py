"""Unit and integration tests for Module 6 processor, CLI and Module 5 coupling."""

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

from config import EventClassificationConfig, RiskScoringConfig  # noqa: E402
from event_classification import (  # noqa: E402
    EventClassifier,
    EventRecord,
    EventStatus,
    EventType,
    ObjectObservation,
)
from event_classification.event_processor import EventProcessor  # noqa: E402
from risk_scoring.risk_engine import RiskEngine  # noqa: E402
from risk_scoring.risk_models import RiskAssessment, RiskCategory  # noqa: E402
from risk_scoring.risk_processor import (  # noqa: E402
    RiskProcessingReport,
    RiskProcessor,
    load_events,
    main,
)
from risk_scoring.risk_utils import RiskValidationError  # noqa: E402

T = datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)
NIGHT = datetime(2026, 12, 14, 23, 30, 0, tzinfo=timezone.utc)
IN_ZONE = (280.0, 200.0, 360.0, 300.0)
OUTSIDE = (500.0, 200.0, 560.0, 300.0)


def raw_event(
    event_id: str = "evt_001",
    event_type: str = "NORMAL_VISITOR",
    moment: datetime = T,
    **overrides: object,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "event_id": event_id,
        "event_type": event_type,
        "start_timestamp": moment.isoformat(),
        "end_timestamp": (moment + timedelta(seconds=1)).isoformat(),
        "track_ids": [7],
        "zone_id": "doorstep",
        "status": "confirmed",
        "confidence": 0.8,
        "evidence": ["Module 5 evidence line."],
        "source_modules": ["detection", "tracking"],
        "metadata": {},
    }
    payload.update(overrides)
    return payload


def make_event_record(
    event_id: str = "evt_record_1",
    event_type: str = "PACKAGE_REMOVED",
    moment: datetime = T,
    metadata: dict[str, object] | None = None,
) -> EventRecord:
    return EventRecord(
        event_id=event_id,
        event_type=EventType.from_value(event_type),
        start_timestamp=moment.isoformat(),
        end_timestamp=(moment + timedelta(seconds=1)).isoformat(),
        track_ids=(4,),
        confidence=0.8,
        evidence=("Previously confirmed package was detected in the doorstep zone.",),
        source_modules=("detection", "tracking"),
        zone_id="doorstep",
        status=EventStatus.CONFIRMED,
        metadata=metadata if metadata is not None else {"package_class": "package", "package_key": "pkg1"},
    )


# --------------------------------------------------------------------------- #
# Event loading
# --------------------------------------------------------------------------- #
def test_load_events_accepts_all_supported_sources() -> None:
    payload = raw_event()
    assert load_events(payload) == [payload]
    assert load_events([payload, raw_event("evt_002")]) == [payload, raw_event("evt_002")]
    assert load_events({"events": [payload]}) == [payload]
    assert load_events({"events": []}) == []
    record = make_event_record()
    assert load_events(record) == [record]
    assert load_events(SimpleNamespace(events=(record,))) == [record]
    assert load_events(None) == []


def test_load_events_reads_json_path(tmp_path: Path) -> None:
    payload = raw_event()
    path = tmp_path / "events.json"
    path.write_text(json.dumps({"events": [payload]}), encoding="utf-8")
    assert load_events(path) == [payload]
    single = tmp_path / "single.json"
    single.write_text(json.dumps(payload), encoding="utf-8")
    assert load_events(single) == [payload]
    items = tmp_path / "list.json"
    items.write_text(json.dumps([payload]), encoding="utf-8")
    assert load_events(items) == [payload]


def test_load_events_rejects_bad_sources_and_files(tmp_path: Path) -> None:
    with pytest.raises(RiskValidationError, match="Could not read"):
        load_events(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(RiskValidationError, match="not valid JSON"):
        load_events(bad)
    with pytest.raises(RiskValidationError, match="not recognized"):
        load_events({"hello": "world"})
    with pytest.raises(RiskValidationError, match="must be a list"):
        load_events({"events": "not-a-list"})
    with pytest.raises(RiskValidationError, match="Unsupported"):
        load_events(12345)


# --------------------------------------------------------------------------- #
# Processor and report
# --------------------------------------------------------------------------- #
def test_process_events_builds_report_and_serialises() -> None:
    processor = RiskProcessor(RiskScoringConfig())
    events = [
        raw_event("evt_low", "NORMAL_VISITOR", T, track_ids=[1]),
        raw_event("evt_mod", "NIGHT_TIME_PRESENCE", NIGHT, track_ids=[2]),
        raw_event(
            "evt_high",
            "PACKAGE_REMOVED",
            NIGHT,
            track_ids=[3],
            metadata={"package_class": "package", "package_key": "pkg1"},
        ),
    ]
    report = processor.process_events(events)
    assert isinstance(report, RiskProcessingReport)
    assert report.status == "assessed"
    assert report.event_count == 3
    assert report.assessment_count == 3
    assert report.duplicate_count == 0
    assert report.insufficient_evidence_count == 0
    assert report.category_counts["LOW"] >= 1
    assert report.score_statistics["max"] <= 100
    assert report.latency_ms >= 0

    payload = report.to_dict()
    assert payload["type"] == "risk_assessment_report"
    assert payload["assessment_count"] == 3
    assert len(payload["assessments"]) == 3
    assert payload["category_counts"] == report.category_counts
    assert payload["score_statistics"] == report.score_statistics
    text = json.dumps(payload, allow_nan=False)
    assert "risk_assessment_report" in text
    for forbidden in ("raw_frame", "raw_image", "pixel_data", "image_data"):
        assert forbidden not in text


def test_process_events_does_not_double_count_duplicate_event_ids() -> None:
    processor = RiskProcessor(RiskScoringConfig())
    first = raw_event("evt_dup", "NORMAL_VISITOR", T)
    duplicate = dict(first)
    # Even with later timestamps, the same event ID must not add repeated risk.
    duplicate["start_timestamp"] = (T + timedelta(seconds=30)).isoformat()
    duplicate["end_timestamp"] = (T + timedelta(seconds=31)).isoformat()
    report = processor.process_events([first, duplicate])
    assert report.event_count == 2
    assert report.assessment_count == 1
    assert report.duplicate_count == 1
    assert report.assessments[0].risk_score == 5
    assert len(processor.history) == 1
    assert "duplicate_event_ids_not_re_adjusted" in report.reasons


def test_process_events_empty_and_duplicate_across_calls() -> None:
    processor = RiskProcessor(RiskScoringConfig())
    empty = processor.process_events([])
    assert empty.status == "no_events"
    assert empty.assessment_count == 0
    assert empty.category_counts == {}
    assert empty.score_statistics == {"min": 0.0, "max": 0.0, "average": 0.0}
    assert "no_events_supplied" in empty.reasons

    event = raw_event("evt_once")
    first = processor.process_events([event])
    second = processor.process_events([event])
    assert first.duplicate_count == 0
    assert second.duplicate_count == 1
    assert second.assessments[0].risk_score == first.assessments[0].risk_score


def test_process_payload_and_event_report_route_to_same_logic(tmp_path: Path) -> None:
    processor = RiskProcessor(RiskScoringConfig())
    payload = {"events": [raw_event("evt_payload")]}
    from_payload = processor.process_payload(payload)
    assert from_payload.assessment_count == 1

    fresh = RiskProcessor(RiskScoringConfig())
    path = tmp_path / "module5_events.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    from_path = fresh.process_event_report(path)
    from_alias = fresh.process_events_from_source(path)
    assert from_path.assessment_count == 1
    assert from_alias.assessment_count == 1
    assert from_alias.duplicate_count == 1


def test_processor_assess_reset_and_write_report(tmp_path: Path) -> None:
    processor = RiskProcessor(RiskScoringConfig())
    item = processor.assess(raw_event("evt_single"))
    assert isinstance(item, RiskAssessment)
    assert len(processor.history) == 1
    processor.reset()
    assert len(processor.history) == 0
    again = processor.assess(raw_event("evt_single"))
    assert again.risk_score == 5

    report = processor.process_events([raw_event("evt_report", "DOORSTEP_LOITERING", metadata={"dwell_seconds": 70.0})])
    target = tmp_path / "reports" / "risk.json"
    written = processor.write_report(report, target)
    assert written.exists()
    data = json.loads(written.read_text(encoding="utf-8"))
    assert data["type"] == "risk_assessment_report"
    assert data["assessments"][0]["event_type"] == "DOORSTEP_LOITERING"
    assert data["assessments"][0]["base_score"] == 40


def test_processor_ignores_raw_keys_in_input_metadata(tmp_path: Path) -> None:
    processor = RiskProcessor(RiskScoringConfig())
    event = raw_event(
        "evt_private",
        metadata={
            "raw_frame": "should-not-copy",
            "image_data": "should-not-copy",
            "raw_image_path": "input/raw.jpg",
            "note": "metadata is not copied wholesale",
        },
    )
    report = processor.process_events([event])
    text = json.dumps(report.to_dict(), allow_nan=False)
    for forbidden in ("raw_frame", "image_data", "raw_image_path", "should-not-copy"):
        assert forbidden not in text
    written = processor.write_report(report, tmp_path / "private_risk.json")
    assert "raw_frame" not in written.read_text(encoding="utf-8")


# --------------------------------------------------------------------------- #
# Module 5 integration
# --------------------------------------------------------------------------- #
def test_integration_module5_night_event_record() -> None:
    classifier = EventClassifier(EventClassificationConfig())
    observation = ObjectObservation(
        object_class="person",
        timestamp=NIGHT,
        bounding_box=IN_ZONE,
        confidence=0.9,
        track_id=12,
        frame_size=(640, 480),
    )
    result = classifier.classify([observation], now=NIGHT)
    assert len(result.events) == 1
    event = result.events[0]
    assert isinstance(event, EventRecord)
    assert event.event_type is EventType.NIGHT_TIME_PRESENCE

    processor = RiskProcessor(RiskScoringConfig())
    report = processor.process_event_report(result)
    assert report.assessment_count == 1
    assessment = report.assessments[0]
    assert assessment.event_id == event.event_id
    assert assessment.event_type == "NIGHT_TIME_PRESENCE"
    assert assessment.base_score == 35
    assert assessment.risk_score == 35
    assert assessment.risk_category is RiskCategory.MODERATE
    # Risk confidence reflects supporting evidence and is not copied from Module 5.
    assert assessment.confidence == pytest.approx(0.64)
    assert assessment.confidence != event.confidence == pytest.approx(0.70)
    assert assessment.insufficient_evidence is False
    assert any(event.event_id in line for line in assessment.evidence_summary)


def test_integration_module5_normal_visitor_event_record() -> None:
    classifier = EventClassifier(EventClassificationConfig())
    entry = ObjectObservation(
        object_class="person",
        timestamp=T,
        bounding_box=IN_ZONE,
        confidence=0.9,
        track_id=1,
        frame_size=(640, 480),
    )
    exit_row = ObjectObservation(
        object_class="person",
        timestamp=T + timedelta(seconds=5),
        bounding_box=OUTSIDE,
        confidence=0.9,
        track_id=1,
        frame_size=(640, 480),
    )
    result = classifier.classify([entry, exit_row], now=T + timedelta(seconds=5))
    assert [event.event_type for event in result.events] == [EventType.NORMAL_VISITOR]
    event = result.events[0]

    assessment = RiskEngine(RiskScoringConfig()).assess(event)
    assert assessment.event_id == event.event_id
    assert assessment.event_type == "NORMAL_VISITOR"
    assert assessment.risk_score == 5
    assert assessment.risk_category is RiskCategory.LOW
    assert assessment.base_score == 5
    assert assessment.adjustments == ()
    assert assessment.confidence != event.confidence


def test_integration_module5_event_processor_report_and_package_record(tmp_path: Path) -> None:
    event_processor = EventProcessor(EventClassificationConfig())
    payload = {
        "image_width": 640,
        "image_height": 480,
        "observations": [
            {
                "timestamp": T.isoformat(),
                "track_id": 2,
                "object_class": "person",
                "bounding_box": {"x1": 280, "y1": 200, "x2": 360, "y2": 300},
                "confidence": 0.9,
                "track_status": "confirmed",
            },
            {
                "timestamp": (T + timedelta(seconds=5)).isoformat(),
                "track_id": 2,
                "object_class": "person",
                "bounding_box": {"x1": 500, "y1": 200, "x2": 560, "y2": 300},
                "confidence": 0.9,
                "track_status": "confirmed",
            },
        ],
    }
    processing_report = event_processor.process_tracking_payload(payload)
    assert processing_report.events

    risk_processor = RiskProcessor(RiskScoringConfig())
    risk_report = risk_processor.process_payload(processing_report)
    assert risk_report.assessment_count == 1
    assert risk_report.assessments[0].event_id == processing_report.events[0].event_id
    assert risk_report.assessments[0].risk_score == 5

    # A real EventRecord with explicit package evidence is accepted and scored.
    package_record = make_event_record()
    package_assessment = risk_processor.assess(package_record)
    assert package_assessment.event_id == package_record.event_id
    assert package_assessment.event_type == "PACKAGE_REMOVED"
    assert package_assessment.base_score == 45
    assert package_assessment.risk_score == 50
    assert package_assessment.risk_category is RiskCategory.HIGH
    assert risk_processor.history.get(package_record.event_id) == package_assessment

    # EventRecord JSON roundtrip through Module 5 and Module 6 processors.
    event_path = tmp_path / "package_event.json"
    event_path.write_text(json.dumps(package_record.to_dict()), encoding="utf-8")
    loaded = EventRecord.from_dict(json.loads(event_path.read_text(encoding="utf-8")))
    assert loaded == package_record
    fresh = RiskProcessor(RiskScoringConfig())
    from_json = fresh.process_event_report(event_path)
    assert from_json.assessments[0].risk_score == 50
    assert from_json.assessments[0].event_id == package_record.event_id


def test_integration_module5_privacy_status_increases_assessment_confidence_only() -> None:
    record = EventRecord(
        event_id="evt_privacy",
        event_type="NIGHT_TIME_PRESENCE",
        start_timestamp=NIGHT.isoformat(),
        end_timestamp=NIGHT.isoformat(),
        track_ids=(5,),
        confidence=0.75,
        evidence=("Person detected.",),
        source_modules=("detection", "tracking", "privacy"),
        zone_id="doorstep",
        status=EventStatus.CONFIRMED,
        metadata={
            "privacy_status": "verified",
            "masked_preview_path": "output/privacy/images/door_masked.jpg",
        },
    )
    item = RiskEngine(RiskScoringConfig()).assess(record)
    assert item.risk_score == 35
    assert item.confidence == pytest.approx(0.70)
    assert item.confidence != record.confidence


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def test_cli_writes_risk_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = tmp_path / "events.json"
    source.write_text(
        json.dumps({"events": [raw_event("evt_cli", "NIGHT_TIME_PRESENCE", NIGHT)]}),
        encoding="utf-8",
    )
    target = tmp_path / "risk.json"
    code = main(["--events", str(source), "--output", str(target)])
    assert code == 0
    assert target.exists()
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["type"] == "risk_assessment_report"
    assert data["assessment_count"] == 1
    assert data["assessments"][0]["risk_score"] == 35
    assert data["assessments"][0]["risk_category"] == "MODERATE"
    out = capsys.readouterr().out
    assert "Assessed: 1 unique" in out
    assert "NIGHT_TIME_PRESENCE" in out
    assert "Risk report:" in out


def test_cli_config_overrides_away_mode_and_weight(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "night_events.json"
    source.write_text(
        json.dumps(
            {
                "events": [
                    raw_event(
                        "evt_cli_night",
                        "NIGHT_TIME_PRESENCE",
                        NIGHT,
                        metadata={"package_class": "package", "package_key": "p1"},
                    )
                ]
            }
        ),
        encoding="utf-8",
    )
    target = tmp_path / "risk_away.json"
    code = main(
        [
            "--events",
            str(source),
            "--output",
            str(target),
            "--away-mode",
            "away",
            "--weight",
            "NIGHT_TIME_PRESENCE=40",
            "--uncertainty-policy",
            "flag_only",
        ]
    )
    assert code == 0
    data = json.loads(target.read_text(encoding="utf-8"))
    assessment = data["assessments"][0]
    # 40 overridden base + 15 away mode = 55 HIGH.
    assert assessment["base_score"] == 40
    assert assessment["risk_score"] == 55
    assert assessment["risk_category"] == "HIGH"
    factors = {item["factor_name"] for item in assessment["adjustments"]}
    assert factors == {"away_mode"}
    assert "NIGHT_TIME_PRESENCE" in capsys.readouterr().out


def test_cli_default_output_path_uses_risk_report_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EDGEVEIL_RISK_OUTPUT_DIR", str(tmp_path / "risk_out"))
    source = tmp_path / "sample_events.json"
    source.write_text(json.dumps(raw_event("evt_default")), encoding="utf-8")
    code = main(["--events", str(source)])
    assert code == 0
    target = tmp_path / "risk_out" / "reports" / "sample_events_risk.json"
    assert target.exists()


def test_cli_invalid_inputs_return_error(tmp_path: Path) -> None:
    assert main(["--events", str(tmp_path / "missing.json")]) == 1
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert main(["--events", str(bad)]) == 1
    good = tmp_path / "good.json"
    good.write_text(json.dumps(raw_event()), encoding="utf-8")
    assert main(["--events", str(good), "--weight", "NORMAL_VISITOR"]) == 1
    assert main(["--events", str(good), "--weight", "NORMAL_VISITOR=abc"]) == 1
    assert main(["--events", str(good), "--away-mode", "holiday"]) == 1
    assert main(["--events", str(good), "--max-score", "25"]) == 1
    invalid_event = tmp_path / "invalid_event.json"
    invalid_event.write_text(json.dumps(raw_event("evt_bad", "LOITERING")), encoding="utf-8")
    assert main(["--events", str(invalid_event)]) == 1
