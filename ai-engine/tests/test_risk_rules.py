"""Unit tests for Module 6 normalization, factor rules and explanations."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

AI_ENGINE_DIR = Path(__file__).resolve().parents[1]
if str(AI_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_ENGINE_DIR))

from config import RiskScoringConfig  # noqa: E402
from event_classification.event_models import EventType  # noqa: E402
from risk_scoring.risk_history import RiskHistoryMatch  # noqa: E402
from risk_scoring.risk_models import RiskAdjustment  # noqa: E402
from risk_scoring.risk_rules import (  # noqa: E402
    FACTOR_AWAY_MODE,
    FACTOR_LOITERING_DURATION,
    FACTOR_NIGHT_TIME,
    FACTOR_PACKAGE_EVENT,
    FACTOR_REPEATED_ACTIVITY,
    FACTOR_SCORE_BOUNDS,
    FACTOR_SENSOR_CONFIRMATION,
    FACTOR_UNCERTAINTY_POLICY,
    RiskRuleEngine,
    normalize_event_input,
)
from risk_scoring.risk_utils import RiskValidationError  # noqa: E402

T = datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)
NIGHT = datetime(2026, 12, 14, 23, 30, 0, tzinfo=timezone.utc)
NEXT_MORNING = datetime(2026, 12, 15, 6, 0, 0, tzinfo=timezone.utc)


def raw_event(
    event_type: str = "NORMAL_VISITOR",
    moment: datetime = T,
    **overrides: object,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "event_id": "evt_001",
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


def event(
    event_type: str = "NORMAL_VISITOR",
    moment: datetime = T,
    **overrides: object,
):
    return normalize_event_input(raw_event(event_type, moment, **overrides))


def rules(**kwargs: object) -> RiskRuleEngine:
    return RiskRuleEngine(RiskScoringConfig(**kwargs))  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Normalization
# --------------------------------------------------------------------------- #
def test_normalize_mapping_loads_fields_and_known_metadata() -> None:
    payload = raw_event(
        "PACKAGE_REMOVED",
        track_ids=[3, 1, 3],
        metadata={
            "package_class": "package",
            "package_key": "pkg1",
            "raw_frame": "must not be copied",
            "dwell_seconds": 45,
        },
    )
    item = normalize_event_input(payload)
    assert item.event_id == "evt_001"
    assert item.event_type == "PACKAGE_REMOVED"
    assert item.track_ids == (1, 3)
    assert item.zone_id == "doorstep"
    assert item.status == "confirmed"
    assert item.confidence == 0.8
    assert item.evidence == ("Module 5 evidence line.",)
    assert item.metadata["package_class"] == "package"
    assert item.metadata["dwell_seconds"] == 45
    assert "raw_frame" not in item.metadata
    assert item.duration_seconds == 1.0


def test_normalize_accepts_module5_enum_values_and_naive_timestamps() -> None:
    payload = raw_event(
        EventType.NIGHT_TIME_PRESENCE,  # type: ignore[arg-type]
        start_timestamp="2026-12-14T23:30:00",
        end_timestamp="2026-12-14T23:30:00",
    )
    payload["status"] = "CONFIRMED"
    item = normalize_event_input(payload)
    assert item.event_type == "NIGHT_TIME_PRESENCE"
    assert item.start_timestamp.tzinfo is timezone.utc
    assert item.status == "confirmed"


def test_normalize_accepts_enum_with_value_attribute() -> None:
    from enum import Enum

    class FakeEnum(Enum):
        NIGHT = "NIGHT_TIME_PRESENCE"

    item = normalize_event_input(raw_event(event_type=FakeEnum.NIGHT))  # type: ignore[arg-type]
    assert item.event_type == "NIGHT_TIME_PRESENCE"


def test_normalize_allows_missing_optional_confidence_evidence_and_metadata() -> None:
    payload = raw_event()
    payload.pop("confidence")
    payload.pop("evidence")
    payload.pop("source_modules")
    payload.pop("metadata")
    item = normalize_event_input(payload)
    assert item.confidence is None
    assert item.evidence == ()
    assert item.source_modules == ()
    assert item.metadata == {}


@pytest.mark.parametrize(
    "overrides",
    [
        {"event_id": ""},
        {"event_type": "LOITERING"},
        {"event_type": ""},
        {"start_timestamp": None},
        {"end_timestamp": None},
        {"start_timestamp": "2026-12-14T12:00:05+00:00", "end_timestamp": "2026-12-14T12:00:00+00:00"},
        {"confidence": 1.2},
        {"confidence": -0.1},
        {"confidence": float("nan")},
        {"confidence": True},
        {"track_ids": [0]},
        {"track_ids": [-1]},
        {"track_ids": [True]},
        {"track_ids": "one"},
        {"metadata": ["not", "a", "mapping"]},
        {"evidence": 5},
        {"source_modules": 5},
    ],
)
def test_normalize_rejects_invalid_inputs(overrides: dict[str, object]) -> None:
    payload = raw_event()
    payload.update(overrides)
    with pytest.raises(RiskValidationError):
        normalize_event_input(payload)


def test_normalize_rejects_none() -> None:
    with pytest.raises(RiskValidationError, match="None"):
        normalize_event_input(None)


# --------------------------------------------------------------------------- #
# Base score and missing evidence
# --------------------------------------------------------------------------- #
def test_base_score_reads_config_for_every_event_type() -> None:
    engine = rules()
    assert engine.base_score("NORMAL_VISITOR") == 5
    assert engine.base_score("NIGHT_TIME_PRESENCE") == 35
    assert engine.base_score("DOORSTEP_LOITERING") == 40
    assert engine.base_score("PACKAGE_DELIVERED") == 10
    assert engine.base_score("PACKAGE_REMOVED") == 45
    assert engine.base_score("UNKNOWN_ACTIVITY") == 15
    with pytest.raises(RiskValidationError, match="Unknown event type"):
        engine.base_score("LOITERING")


def test_missing_evidence_is_empty_for_valid_confirmed_event() -> None:
    assert rules().missing_evidence(event()) == ()


def test_missing_evidence_flags_missing_and_low_confidence() -> None:
    engine = rules()
    payload = raw_event()
    payload.pop("confidence")
    assert engine.missing_evidence(normalize_event_input(payload)) == ("confidence_missing",)
    low = event("NORMAL_VISITOR", confidence=0.2)
    missing = engine.missing_evidence(low)
    assert missing == ("confidence_below_threshold:0.2<0.35",)


def test_low_confidence_threshold_zero_disables_low_confidence_flag() -> None:
    engine = rules(low_confidence_threshold=0.0)
    assert engine.missing_evidence(event("UNKNOWN_ACTIVITY", confidence=0.1)) == ()


def test_missing_evidence_flags_empty_evidence_status_and_sources() -> None:
    engine = rules()
    payload = raw_event()
    payload["evidence"] = []
    payload["source_modules"] = []
    payload["status"] = "insufficient_evidence"
    missing = engine.missing_evidence(normalize_event_input(payload))
    assert "event_evidence_missing" in missing
    assert "event_status:insufficient_evidence" in missing
    assert "source_modules_missing" in missing
    assert "event_status:unsupported" in engine.missing_evidence(
        event("NORMAL_VISITOR", status="unsupported")
    )


def test_missing_evidence_flags_package_event_without_package_specific_fields() -> None:
    engine = rules()
    missing = engine.missing_evidence(event("PACKAGE_REMOVED"))
    assert "package_specific_evidence_missing" in missing
    assert "package_tracking_key_missing" in missing
    complete = event(
        "PACKAGE_REMOVED",
        metadata={"package_class": "package", "package_key": "pkg1"},
    )
    assert engine.missing_evidence(complete) == ()


# --------------------------------------------------------------------------- #
# Night-time factor
# --------------------------------------------------------------------------- #
def test_night_adjustment_applies_to_non_night_event_at_night() -> None:
    item = rules().night_time_adjustment(event("DOORSTEP_LOITERING", NIGHT))
    assert item is not None
    assert item.factor_name == FACTOR_NIGHT_TIME
    assert item.adjustment_value == 10.0
    assert "night hours" in item.reason
    assert item.evidence_source == "event_metadata"


def test_night_adjustment_does_not_apply_during_day() -> None:
    assert rules().night_time_adjustment(event("DOORSTEP_LOITERING", T)) is None


def test_night_adjustment_skips_night_presence_to_avoid_double_counting() -> None:
    engine = rules()
    assert engine.night_time_adjustment(event("NIGHT_TIME_PRESENCE", NIGHT)) is None
    assert engine.night_time_adjustment(event("NIGHT_TIME_PRESENCE", T)) is None


def test_night_adjustment_window_boundaries_and_timezone() -> None:
    engine = rules()
    at_start = datetime(2026, 12, 14, 22, 0, tzinfo=timezone.utc)
    assert engine.night_time_adjustment(event("DOORSTEP_LOITERING", at_start)) is not None
    assert engine.night_time_adjustment(event("DOORSTEP_LOITERING", NEXT_MORNING)) is None
    # 22:30 UTC is 00:30 at +02:00, inside the night window.
    late = datetime(2026, 12, 14, 22, 30, tzinfo=timezone.utc)
    assert rules(timezone="+02:00").night_time_adjustment(
        event("DOORSTEP_LOITERING", late)
    ) is not None
    # A disabled adjustment produces no factor.
    assert rules(night_adjustment=0).night_time_adjustment(
        event("DOORSTEP_LOITERING", NIGHT)
    ) is None


def test_night_adjustment_does_not_raise_normal_visitor_or_delivery_alone() -> None:
    engine = rules()
    assert engine.night_time_adjustment(event("NORMAL_VISITOR", NIGHT)) is None
    assert engine.night_time_adjustment(event("PACKAGE_DELIVERED", NIGHT)) is None
    assert engine.night_time_adjustment(event("PACKAGE_REMOVED", NIGHT)) is not None
    assert engine.night_time_adjustment(event("UNKNOWN_ACTIVITY", NIGHT)) is not None


# --------------------------------------------------------------------------- #
# Loitering factor
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("dwell", "expected"),
    [(30.0, 5.0), (59.9, 5.0), (60.0, 10.0), (119.0, 10.0), (120.0, 20.0), (500.0, 20.0)],
)
def test_loitering_uses_only_highest_qualifying_band(dwell: float, expected: float) -> None:
    item = rules().loitering_adjustment(
        event("DOORSTEP_LOITERING", metadata={"dwell_seconds": dwell})
    )
    assert item is not None
    assert item.factor_name == FACTOR_LOITERING_DURATION
    assert item.adjustment_value == expected
    assert "base weight already covers" in item.reason
    assert "prolonged-dwell" in item.reason


def test_loitering_requires_a_matching_band_dwell_and_event_type() -> None:
    engine = rules()
    assert engine.loitering_adjustment(
        event("DOORSTEP_LOITERING", metadata={"dwell_seconds": 29.9})
    ) is None
    assert engine.loitering_adjustment(event("DOORSTEP_LOITERING")) is None
    assert engine.loitering_adjustment(
        event("DOORSTEP_LOITERING", metadata={"dwell_seconds": "long"})
    ) is None
    assert engine.loitering_adjustment(
        event("DOORSTEP_LOITERING", metadata={"dwell_seconds": -1})
    ) is None
    assert engine.loitering_adjustment(
        event("DOORSTEP_LOITERING", metadata={"dwell_seconds": True})
    ) is None
    assert engine.loitering_adjustment(
        event("NORMAL_VISITOR", metadata={"dwell_seconds": 300})
    ) is None


def test_loitering_can_be_disabled_or_customized() -> None:
    assert rules(loitering_duration_bands=()).loitering_adjustment(
        event("DOORSTEP_LOITERING", metadata={"dwell_seconds": 300})
    ) is None
    engine = rules(loitering_duration_bands=((10, 2), (20, 7)))
    item = engine.loitering_adjustment(
        event("DOORSTEP_LOITERING", metadata={"dwell_seconds": 25})
    )
    assert item is not None
    assert item.adjustment_value == 7.0


# --------------------------------------------------------------------------- #
# Sensor confirmation factor
# --------------------------------------------------------------------------- #
def sensor_event(metadata: dict[str, object] | None = None, sources: tuple[str, ...] | None = None):
    payload = raw_event(
        "NIGHT_TIME_PRESENCE",
        NIGHT,
        metadata={"sensor_context_used": True, **(metadata or {})},
    )
    payload["source_modules"] = list(
        sources if sources is not None else ("detection", "tracking", "sensor_fusion")
    )
    return normalize_event_input(payload)


def test_sensor_confirmation_applies_for_fresh_supporting_context() -> None:
    item = rules().sensor_confirmation_adjustment(sensor_event())
    assert item is not None
    assert item.factor_name == FACTOR_SENSOR_CONFIRMATION
    assert item.adjustment_value == 5.0
    assert "does not prove suspicious activity" in item.reason
    assert item.evidence_source == "event_metadata"


def test_sensor_confirmation_mentions_agreement_when_both_states_active() -> None:
    item = rules().sensor_confirmation_adjustment(
        sensor_event({"pir_state": "active", "mmwave_state": "active"})
    )
    assert item is not None
    assert "agreement" in item.reason


def test_sensor_confirmation_accepts_explicit_agreement() -> None:
    item = rules().sensor_confirmation_adjustment(sensor_event({"sensor_agreement": True}))
    assert item is not None
    assert "agreement" in item.reason


@pytest.mark.parametrize(
    "item",
    [
        sensor_event(sources=("detection", "tracking")),
        sensor_event({"sensor_context_used": False}),
        sensor_event({"sensor_fresh": False}),
        sensor_event({"sensor_stale": True}),
        sensor_event({"sensor_status": "disconnected"}),
        sensor_event({"sensor_status": "stale"}),
        sensor_event({"sensor_status": "timed_out"}),
        sensor_event({"sensor_health": [{"sensor": "pir", "status": "disconnected"}]}),
        sensor_event({"sensor_health": {"mmwave": "stale"}}),
        sensor_event({"pir_state": "active", "mmwave_state": "unknown"}),
        sensor_event({"pir_state": "active", "mmwave_state": "inactive"}),
        sensor_event({"pir_state": "unknown", "mmwave_state": "unknown"}),
        sensor_event({"sensor_agreement": False}),
    ],
)
def test_disconnected_stale_or_incomplete_sensor_context_is_not_confirmation(item) -> None:
    assert rules().sensor_confirmation_adjustment(item) is None


def test_sensor_confirmation_missing_flag_and_disabled_adjustment_are_ignored() -> None:
    payload = raw_event("NIGHT_TIME_PRESENCE", NIGHT)
    payload["source_modules"] = ["detection", "sensor_fusion"]
    assert rules().sensor_confirmation_adjustment(normalize_event_input(payload)) is None
    assert rules(sensor_confirmation_adjustment=0).sensor_confirmation_adjustment(
        sensor_event()
    ) is None


# --------------------------------------------------------------------------- #
# Away mode factor
# --------------------------------------------------------------------------- #
def test_away_mode_only_applies_when_explicitly_away() -> None:
    item = rules(away_mode="away").away_mode_adjustment(event())
    assert item is not None
    assert item.factor_name == FACTOR_AWAY_MODE
    assert item.adjustment_value == 15.0
    assert "AWAY" in item.reason
    assert item.evidence_source == "system_configuration"
    assert rules(away_mode="home").away_mode_adjustment(event()) is None
    assert rules().away_mode_adjustment(event()) is None
    assert rules(away_mode="away", away_mode_adjustment=0).away_mode_adjustment(event()) is None


# --------------------------------------------------------------------------- #
# Package factor
# --------------------------------------------------------------------------- #
def test_package_adjustments_are_configurable_and_never_infer_theft() -> None:
    engine = rules()
    metadata = {"package_class": "package", "package_key": "pkg1"}
    assert engine.package_event_adjustment(event("PACKAGE_DELIVERED", metadata=metadata)) is None
    assert engine.package_event_adjustment(event("NORMAL_VISITOR", metadata=metadata)) is None

    removed = engine.package_event_adjustment(event("PACKAGE_REMOVED", metadata=metadata))
    assert removed is not None
    assert removed.factor_name == FACTOR_PACKAGE_EVENT
    assert removed.adjustment_value == 5.0
    assert "theft is not inferred" in removed.reason.lower()
    assert "explicit package-specific evidence" in removed.reason.lower()

    delivered = rules(package_delivered_adjustment=3).package_event_adjustment(
        event("PACKAGE_DELIVERED", metadata=metadata)
    )
    assert delivered is not None
    assert delivered.adjustment_value == 3.0
    assert "low-risk" in delivered.reason

    assert rules(package_removed_adjustment=0).package_event_adjustment(
        event("PACKAGE_REMOVED", metadata=metadata)
    ) is None
    assert rules(package_delivered_adjustment=0).package_event_adjustment(
        event("PACKAGE_DELIVERED", metadata=metadata)
    ) is None


def test_package_adjustment_requires_explicit_package_evidence() -> None:
    engine = rules()
    assert engine.package_event_adjustment(event("PACKAGE_REMOVED")) is None
    assert engine.package_event_adjustment(
        event("PACKAGE_REMOVED", metadata={"package_class": "package"})
    ) is None
    assert engine.package_event_adjustment(
        event("PACKAGE_REMOVED", metadata={"package_class": "  ", "package_key": "p1"})
    ) is None
    assert engine.package_event_adjustment(
        event("PACKAGE_REMOVED", metadata={"package_class": "suitcase", "package_key": "p1"})
    ) is not None


# --------------------------------------------------------------------------- #
# Repeated activity factor
# --------------------------------------------------------------------------- #
def match(basis: str = "track_id", matched: str = "7") -> RiskHistoryMatch:
    return RiskHistoryMatch(
        prior_event_id="evt_prev",
        prior_event_type="NORMAL_VISITOR",
        match_basis=basis,
        matched_value=matched,
        age_seconds=45.0,
        prior_risk_score=5.0,
        prior_risk_category="LOW",
    )


def test_repeated_activity_builds_fixed_adjustment_from_match() -> None:
    engine = rules()
    item = engine.repeated_activity_adjustment(match())
    assert item is not None
    assert item.factor_name == FACTOR_REPEATED_ACTIVITY
    assert item.adjustment_value == 5.0
    assert "same track ID" in item.reason
    assert "cannot grow the score without bound" in item.reason
    assert item.evidence_source == "risk_history"
    zone_item = engine.repeated_activity_adjustment(match("zone_id", "doorstep"))
    assert zone_item is not None
    assert "same zone" in zone_item.reason


def test_repeated_activity_without_match_or_disabled_is_none() -> None:
    assert rules().repeated_activity_adjustment(None) is None
    assert rules(repeated_activity_adjustment=0).repeated_activity_adjustment(match()) is None


# --------------------------------------------------------------------------- #
# Policy adjustments and explanation text
# --------------------------------------------------------------------------- #
def test_uncertainty_policy_flag_only_cap_and_reduce() -> None:
    missing = ("confidence_missing",)
    assert rules(uncertainty_policy="flag_only").uncertainty_adjustment(60, missing) is None
    assert rules(uncertainty_policy="cap_score").uncertainty_adjustment(40, missing) is None
    capped = rules(uncertainty_policy="cap_score").uncertainty_adjustment(60, missing)
    assert capped is not None
    assert capped.factor_name == FACTOR_UNCERTAINTY_POLICY
    assert capped.adjustment_value == -20.0
    assert "cap_score" in capped.reason
    reduced = rules(uncertainty_policy="reduce").uncertainty_adjustment(60, missing)
    assert reduced is not None
    assert reduced.adjustment_value == -10.0
    assert "reduce" in reduced.reason
    assert rules(uncertainty_policy="reduce", uncertainty_reduction=0).uncertainty_adjustment(
        60, missing
    ) is None
    # No missing evidence means no uncertainty adjustment under any policy.
    assert rules().uncertainty_adjustment(60, ()) is None


def test_bounds_adjustment_only_when_clamped() -> None:
    engine = rules(max_score=100)
    assert engine.bounds_adjustment(50, 50) is None
    high = engine.bounds_adjustment(150, 100)
    assert high is not None
    assert high.factor_name == FACTOR_SCORE_BOUNDS
    assert high.adjustment_value == -50.0
    low = engine.bounds_adjustment(-20, 0)
    assert low is not None
    assert low.adjustment_value == 20.0


def test_evidence_summary_lists_confidence_module_evidence_and_missing() -> None:
    engine = rules()
    item = event()
    summary = engine.build_evidence_summary(item, ())
    assert any("event_id=evt_001" in line for line in summary)
    assert any("confidence=0.8000" in line for line in summary)
    assert "module_5_evidence: Module 5 evidence line." in summary
    missing_summary = engine.build_evidence_summary(item, ("confidence_missing",))
    assert any("missing_or_weak_evidence: confidence_missing" in line for line in missing_summary)
    no_evidence = event(evidence=[])
    lines = engine.build_evidence_summary(no_evidence, ("event_evidence_missing",))
    assert "module_5_evidence: missing" in lines


def test_explanation_names_base_factors_missing_evidence_and_disclaimer() -> None:
    engine = rules(away_mode="away", uncertainty_policy="reduce")
    factor = RiskAdjustment("away_mode", 15, "Home mode is configured as AWAY.", "system_configuration")
    text = engine.build_explanation(
        event(), 5, (factor,), ("confidence_missing",), 10, "LOW"
    )
    assert "NORMAL_VISITOR has base risk 5" in text
    assert "away_mode +15" in text
    assert "Insufficient evidence flagged: confidence_missing" in text
    assert "Uncertainty policy 'reduce'" in text
    assert "Final heuristic risk score is 10 (LOW)" in text
    assert "not a calibrated probability" in text

    no_adjustments = engine.build_explanation(event(), 5, (), (), 5, "LOW")
    assert "No contextual adjustments applied." in no_adjustments
    assert "Core event evidence is sufficient" in no_adjustments


def test_risk_confidence_is_evidence_based_not_copied_event_confidence() -> None:
    engine = rules()
    plain = event("NORMAL_VISITOR", confidence=0.8)
    confidence = engine.risk_confidence(plain, engine.missing_evidence(plain), ())
    # .15 evidence + .10 sources + .15 status + .20 * .8 + .10 track = .66
    assert confidence == pytest.approx(0.66)
    assert confidence != plain.confidence

    weak = raw_event("NORMAL_VISITOR", confidence=0.8)
    weak["evidence"] = []
    weak["source_modules"] = []
    weak_item = normalize_event_input(weak)
    missing = engine.missing_evidence(weak_item)
    weak_confidence = engine.risk_confidence(weak_item, missing, ())
    assert weak_confidence < confidence
    assert weak_confidence == pytest.approx(0.31)

    no_confidence_payload = raw_event()
    no_confidence_payload.pop("confidence")
    no_confidence = normalize_event_input(no_confidence_payload)
    missing_confidence = engine.missing_evidence(no_confidence)
    # Missing confidence lowers confidence and is explicitly flagged.
    assert "confidence_missing" in missing_confidence
    assert engine.risk_confidence(no_confidence, missing_confidence, ()) < confidence

    sensor_metadata = {
        "sensor_context_used": True,
        "pir_state": "active",
        "mmwave_state": "active",
    }
    sensor_payload = raw_event(
        "NIGHT_TIME_PRESENCE",
        NIGHT,
        source_modules=["detection", "tracking", "sensor_fusion"],
        metadata=sensor_metadata,
    )
    sensor_item = normalize_event_input(sensor_payload)
    sensor_factor = engine.sensor_confirmation_adjustment(sensor_item)
    assert sensor_factor is not None
    sensor_confidence = engine.risk_confidence(sensor_item, (), (sensor_factor,))
    assert sensor_confidence == pytest.approx(0.81)
    assert sensor_confidence != sensor_item.confidence
