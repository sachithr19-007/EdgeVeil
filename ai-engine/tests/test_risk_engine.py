"""Unit tests for the Module 6 risk scoring engine."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

AI_ENGINE_DIR = Path(__file__).resolve().parents[1]
if str(AI_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_ENGINE_DIR))

from config import RiskScoringConfig  # noqa: E402
from risk_scoring.risk_engine import RiskEngine  # noqa: E402
from risk_scoring.risk_models import RiskAssessment, RiskCategory  # noqa: E402
from risk_scoring.risk_utils import (  # noqa: E402
    RiskValidationError,
    format_risk_timestamp,
)

T = datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)
NIGHT = datetime(2026, 12, 14, 23, 30, 0, tzinfo=timezone.utc)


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


def engine(**config_overrides: object) -> RiskEngine:
    return RiskEngine(RiskScoringConfig(**config_overrides))  # type: ignore[arg-type]


def factor_names(assessment: RiskAssessment) -> list[str]:
    return [item.factor_name for item in assessment.adjustments]


def assert_formula(assessment: RiskAssessment) -> None:
    total = float(assessment.base_score) + sum(
        float(item.adjustment_value) for item in assessment.adjustments
    )
    assert round(total + 1e-9) == assessment.risk_score
    assert 0 <= assessment.risk_score <= 100
    assert len(factor_names(assessment)) == len(set(factor_names(assessment)))


# --------------------------------------------------------------------------- #
# Required risk cases 1-14
# --------------------------------------------------------------------------- #
def test_low_risk_normal_visitor() -> None:
    item = engine().assess(raw_event())
    assert item.risk_score == 5
    assert item.risk_category is RiskCategory.LOW
    assert item.base_score == 5
    assert item.adjustments == ()
    assert item.insufficient_evidence is False
    assert "No contextual adjustments applied" in item.explanation
    assert_formula(item)


def test_moderate_risk_night_time_presence() -> None:
    item = engine().assess(raw_event("evt_night", "NIGHT_TIME_PRESENCE", NIGHT))
    assert item.risk_score == 35
    assert item.risk_category is RiskCategory.MODERATE
    assert item.base_score == 35
    # NIGHT_TIME_PRESENCE base already covers night; no night factor is added.
    assert factor_names(item) == []
    assert_formula(item)


def test_high_risk_night_time_presence_in_away_mode() -> None:
    item = engine(away_mode="away").assess(
        raw_event("evt_night", "NIGHT_TIME_PRESENCE", NIGHT)
    )
    assert item.risk_score == 50
    assert item.risk_category is RiskCategory.HIGH
    assert factor_names(item) == ["away_mode"]
    assert item.adjustments[0].adjustment_value == 15
    assert "AWAY" in item.explanation
    assert_formula(item)


def test_critical_risk_combination_of_factors() -> None:
    scorer = engine(away_mode="away")
    prior_moment = NIGHT - timedelta(seconds=60)
    prior = raw_event("evt_prev", "NORMAL_VISITOR", prior_moment, track_ids=[12])
    first = scorer.assess(prior)
    # 5 base + 15 away = 20. This prior event is only for repeat history.
    assert first.risk_score == 20

    package_removed = raw_event(
        "evt_remove",
        "PACKAGE_REMOVED",
        NIGHT,
        track_ids=[12],
        source_modules=["detection", "tracking", "sensor_fusion"],
        metadata={
            "package_class": "package",
            "package_key": "pkg_1",
            "sensor_context_used": True,
            "pir_state": "active",
            "mmwave_state": "active",
        },
    )
    item = scorer.assess(package_removed)
    # 45 base + 10 night + 5 sensor + 15 away + 5 package + 5 repeated = 85.
    assert item.risk_score == 85
    assert item.risk_category is RiskCategory.CRITICAL
    assert set(factor_names(item)) == {
        "night_time",
        "sensor_confirmation",
        "away_mode",
        "package_event",
        "repeated_activity",
    }
    assert_formula(item)


def test_package_delivery_remains_low_risk() -> None:
    delivered = raw_event(
        "evt_deliver",
        "PACKAGE_DELIVERED",
        metadata={"package_class": "package", "package_key": "pkg_1"},
    )
    item = engine().assess(delivered)
    assert item.risk_score == 10
    assert item.risk_category is RiskCategory.LOW
    assert "package_event" not in factor_names(item)
    assert item.insufficient_evidence is False
    assert_formula(item)

    adjusted = engine(package_delivered_adjustment=4).assess(delivered)
    assert adjusted.risk_score == 14
    assert adjusted.risk_category is RiskCategory.LOW
    assert "package_event" in factor_names(adjusted)


def test_package_removal_gets_configured_adjustment_without_theft_claim() -> None:
    removed = raw_event(
        "evt_remove",
        "PACKAGE_REMOVED",
        metadata={"package_class": "package", "package_key": "pkg_1"},
    )
    item = engine().assess(removed)
    assert item.risk_score == 50
    assert item.risk_category is RiskCategory.HIGH
    factor = next(adj for adj in item.adjustments if adj.factor_name == "package_event")
    assert factor.adjustment_value == 5
    assert "theft is not inferred" in factor.reason.lower()
    assert "theft is not inferred" in item.explanation.lower()
    assert_formula(item)

    no_adjustment = engine(package_removed_adjustment=0).assess(removed)
    assert no_adjustment.risk_score == 45
    assert "package_event" not in factor_names(no_adjustment)


def test_loitering_adjustment_by_duration_band() -> None:
    loiter = raw_event(
        "evt_loiter",
        "DOORSTEP_LOITERING",
        metadata={"dwell_seconds": 65.0, "threshold_seconds": 30.0},
    )
    item = engine().assess(loiter)
    assert item.risk_score == 50
    assert item.risk_category is RiskCategory.HIGH
    loiter_factor = next(
        adj for adj in item.adjustments if adj.factor_name == "loitering_duration"
    )
    assert loiter_factor.adjustment_value == 10
    assert factor_names(item) == ["loitering_duration"]
    assert_formula(item)


def test_night_time_adjustment_applies_once_to_other_events() -> None:
    loiter_at_night = raw_event(
        "evt_loiter_night",
        "DOORSTEP_LOITERING",
        NIGHT,
        metadata={"dwell_seconds": 30.0},
    )
    item = engine().assess(loiter_at_night)
    # 40 base + 10 night + 5 loitering band = 55.
    assert item.risk_score == 55
    assert factor_names(item) == ["night_time", "loitering_duration"]
    assert_formula(item)


def test_away_mode_adjustment_and_missing_away_is_not_away() -> None:
    away = engine(away_mode="away").assess(raw_event("evt_away"))
    assert away.risk_score == 20
    assert away.risk_category is RiskCategory.LOW
    assert factor_names(away) == ["away_mode"]
    assert_formula(away)

    unknown = engine(away_mode="unknown").assess(raw_event("evt_unknown"))
    assert unknown.risk_score == 5
    assert factor_names(unknown) == []
    home = engine(away_mode="home").assess(raw_event("evt_home"))
    assert home.risk_score == 5
    assert factor_names(home) == []


def test_sensor_confirmation_increases_confidence_not_independent_proof() -> None:
    event = raw_event(
        "evt_sensor",
        "NIGHT_TIME_PRESENCE",
        NIGHT,
        source_modules=["detection", "tracking", "sensor_fusion"],
        metadata={"sensor_context_used": True, "pir_state": "active", "mmwave_state": "active"},
    )
    item = engine().assess(event)
    assert item.risk_score == 40
    assert item.risk_category is RiskCategory.MODERATE
    assert factor_names(item) == ["sensor_confirmation"]
    reason = item.adjustments[0].reason
    assert "does not prove suspicious activity" in reason
    assert_formula(item)


def test_disconnected_sensor_does_not_add_confirmation() -> None:
    event = raw_event(
        "evt_disc",
        "NIGHT_TIME_PRESENCE",
        NIGHT,
        source_modules=["detection", "tracking", "sensor_fusion"],
        metadata={
            "sensor_context_used": True,
            "sensor_health": [{"sensor": "pir", "status": "disconnected"}],
        },
    )
    item = engine().assess(event)
    assert item.risk_score == 35
    assert "sensor_confirmation" not in factor_names(item)
    assert_formula(item)


def test_stale_sensor_does_not_add_confirmation() -> None:
    event = raw_event(
        "evt_stale",
        "NIGHT_TIME_PRESENCE",
        NIGHT,
        source_modules=["detection", "tracking", "sensor_fusion"],
        metadata={"sensor_context_used": True, "sensor_stale": True},
    )
    item = engine().assess(event)
    assert item.risk_score == 35
    assert "sensor_confirmation" not in factor_names(item)

    no_context = raw_event("evt_no_sensor", "NIGHT_TIME_PRESENCE", NIGHT)
    assert "sensor_confirmation" not in factor_names(engine().assess(no_context))


def test_repeated_activity_for_same_track_and_zone_is_fixed() -> None:
    scorer = engine(repeated_activity_adjustment=5)
    first = scorer.assess(raw_event("evt_1", "NORMAL_VISITOR", T, track_ids=[8]))
    assert first.risk_score == 5
    second = scorer.assess(
        raw_event(
            "evt_2",
            "NORMAL_VISITOR",
            T + timedelta(seconds=60),
            track_ids=[8],
        )
    )
    assert second.risk_score == 10
    assert "repeated_activity" in factor_names(second)
    match_reason = next(
        adj.reason for adj in second.adjustments if adj.factor_name == "repeated_activity"
    )
    assert "same track ID '8'" in match_reason

    third = scorer.assess(
        raw_event(
            "evt_3",
            "NORMAL_VISITOR",
            T + timedelta(seconds=120),
            track_ids=[8],
        )
    )
    # Still one fixed adjustment; it does not accumulate with each repeat.
    assert third.risk_score == 10
    assert sum(
        adj.adjustment_value
        for adj in third.adjustments
        if adj.factor_name == "repeated_activity"
    ) == 5
    assert_formula(second)
    assert_formula(third)


def test_repeated_activity_for_different_track_same_zone() -> None:
    scorer = engine()
    scorer.assess(raw_event("evt_1", "NORMAL_VISITOR", T, track_ids=[1]))
    item = scorer.assess(raw_event("evt_2", "NORMAL_VISITOR", T + timedelta(seconds=20), track_ids=[2]))
    assert item.risk_score == 10
    reason = next(
        adj.reason for adj in item.adjustments if adj.factor_name == "repeated_activity"
    )
    assert "same zone 'doorstep'" in reason


def test_duplicate_event_id_does_not_inflate_risk() -> None:
    scorer = engine()
    event = raw_event("evt_dup", "NORMAL_VISITOR", T, track_ids=[4])
    first = scorer.assess(event)
    second = scorer.assess(event)
    assert second == first
    assert second.risk_score == first.risk_score == 5
    assert scorer.duplicate_events == 1
    assert len(scorer.history) == 1
    # assessments_count tracks new stored assessments; duplicates are counted separately.
    assert scorer.assessments_count == 1
    assert_formula(second)


def test_duplicate_policy_reassess_without_repeat_cannot_earn_repeat_again() -> None:
    scorer = engine(duplicate_event_policy="reassess_without_repeat")
    first_event = raw_event("evt_first", "NORMAL_VISITOR", T, track_ids=[4])
    scorer.assess(first_event)
    duplicate_event = raw_event("evt_first", "NORMAL_VISITOR", T + timedelta(seconds=10), track_ids=[4])
    reassessed = scorer.assess(duplicate_event)
    assert reassessed.risk_score == 5
    assert "repeated_activity" not in factor_names(reassessed)
    assert len(scorer.history) == 1
    assert scorer.duplicate_events == 1


# --------------------------------------------------------------------------- #
# Required risk cases 15-21
# --------------------------------------------------------------------------- #
def test_missing_confidence_is_flagged_and_uncertainty_policy_applies() -> None:
    payload = raw_event(
        "evt_noconf",
        "PACKAGE_REMOVED",
        metadata={"package_class": "package", "package_key": "pkg1"},
    )
    payload.pop("confidence")
    item = engine().assess(payload)
    assert item.insufficient_evidence is True
    assert "confidence_missing" in item.missing_evidence
    # Base 45 + package 5 = 50, capped to 40 by default uncertainty policy.
    assert item.risk_score == 40
    assert item.risk_category is RiskCategory.MODERATE
    assert "uncertainty_policy" in factor_names(item)
    assert "confidence_missing" in item.explanation
    # Assessment confidence is derived from evidence and is never fabricated.
    assert item.confidence == pytest.approx(0.45)
    assert_formula(item)


def test_insufficient_evidence_policies_flag_only_reduce_cap() -> None:
    payload = raw_event(
        "evt_weak",
        "NIGHT_TIME_PRESENCE",
        NIGHT,
        confidence=0.1,
    )
    flag_only = engine(uncertainty_policy="flag_only").assess(payload)
    assert flag_only.insufficient_evidence is True
    assert flag_only.risk_score == 35
    assert "uncertainty_policy" not in factor_names(flag_only)

    reduced = engine(uncertainty_policy="reduce").assess(payload)
    assert reduced.risk_score == 25
    assert "uncertainty_policy" in factor_names(reduced)
    assert_formula(reduced)

    high_risk = raw_event(
        "evt_weak_high",
        "PACKAGE_REMOVED",
        NIGHT,
        confidence=0.1,
        metadata={"package_class": "package", "package_key": "pkg1"},
    )
    capped = engine(uncertainty_policy="cap_score").assess(high_risk)
    # 45 + 10 night + 5 package = 60, capped to 40.
    assert capped.risk_score == 40
    assert capped.risk_category is RiskCategory.MODERATE
    assert "uncertainty_policy" in factor_names(capped)
    assert_formula(capped)


def test_package_removal_without_package_specific_evidence_is_not_adjusted() -> None:
    removed = raw_event("evt_remove_no_meta", "PACKAGE_REMOVED")
    item = engine().assess(removed)
    assert "package_specific_evidence_missing" in item.missing_evidence
    assert "package_tracking_key_missing" in item.missing_evidence
    assert item.insufficient_evidence is True
    assert item.base_score == 45
    # No package removal adjustment and no theft claim without package evidence.
    assert "package_event" not in factor_names(item)
    assert "theft is not inferred" not in item.explanation.lower()
    # Uncertainty policy caps the unsupported high base at 40.
    assert item.risk_score == 40
    assert "uncertainty_policy" in factor_names(item)
    assert_formula(item)


def test_every_supported_event_type_has_expected_base_score() -> None:
    cases = [
        ("NORMAL_VISITOR", 5, {}),
        ("NIGHT_TIME_PRESENCE", 35, {"moment": NIGHT}),
        ("DOORSTEP_LOITERING", 40, {}),
        ("PACKAGE_DELIVERED", 10, {"metadata": {"package_class": "package", "package_key": "p1"}}),
        ("PACKAGE_REMOVED", 45, {"metadata": {"package_class": "package", "package_key": "p1"}}),
        ("UNKNOWN_ACTIVITY", 15, {"status": "unknown"}),
    ]
    for event_type, expected_base, extra in cases:
        kwargs = dict(extra)
        moment = kwargs.pop("moment", T)
        item = engine().assess(
            raw_event(f"evt_{event_type.lower()}", event_type, moment, **kwargs)
        )
        assert item.event_type == event_type
        assert item.base_score == expected_base
        assert 0 <= item.risk_score <= 100
        assert item.risk_category.value in {"LOW", "MODERATE", "HIGH", "CRITICAL"}
        assert item.confidence is not None
        assert_formula(item)


def test_unknown_activity_is_low_risk_and_flagged_when_confidence_is_low() -> None:
    unknown = raw_event(
        "evt_unknown",
        "UNKNOWN_ACTIVITY",
        status="unknown",
        confidence=0.2,
        metadata={"reason": "unclassified_object"},
    )
    item = engine().assess(unknown)
    assert item.base_score == 15
    assert item.risk_score == 15
    assert item.risk_category is RiskCategory.LOW
    assert item.insufficient_evidence is True
    assert any(reason.startswith("confidence_below_threshold") for reason in item.missing_evidence)
    assert item.confidence is not None
    assert item.confidence != 0.2


def test_normal_visitor_at_night_gets_no_automatic_night_adjustment() -> None:
    scorer = engine()
    visitor = scorer.assess(raw_event("evt_visitor_night", "NORMAL_VISITOR", NIGHT))
    assert visitor.risk_score == 5
    assert visitor.risk_category is RiskCategory.LOW
    assert "night_time" not in factor_names(visitor)
    assert visitor.confidence is not None

    delivery_scorer = engine()
    delivery = delivery_scorer.assess(
        raw_event(
            "evt_delivery_night",
            "PACKAGE_DELIVERED",
            NIGHT,
            metadata={"package_class": "package", "package_key": "p2"},
        )
    )
    assert delivery.risk_score == 10
    assert "night_time" not in factor_names(delivery)


def test_empty_evidence_and_unsupported_status_are_flagged() -> None:
    payload = raw_event("evt_noev", "NORMAL_VISITOR")
    payload["evidence"] = []
    payload["status"] = "insufficient_evidence"
    item = engine().assess(payload)
    assert item.insufficient_evidence is True
    assert "event_evidence_missing" in item.missing_evidence
    assert "event_status:insufficient_evidence" in item.missing_evidence
    # Risk confidence drops and is not a copy of Module 5 confidence.
    assert item.confidence == pytest.approx(0.26)
    assert item.confidence != 0.8
    assert "Core event evidence is sufficient" not in item.explanation


def test_high_confidence_normal_visitor_stays_low_and_confidence_is_not_multiplier() -> None:
    low_conf = raw_event("evt_a", "NORMAL_VISITOR", confidence=0.36)
    high_conf = raw_event("evt_b", "NORMAL_VISITOR", confidence=0.99)
    first = engine().assess(low_conf)
    second = engine().assess(high_conf)
    assert first.risk_score == 5
    assert second.risk_score == 5
    assert first.risk_category is RiskCategory.LOW
    assert second.risk_category is RiskCategory.LOW
    # Assessment confidence is evidence-based, not a copy of event confidence.
    assert first.confidence == pytest.approx(0.572)
    assert second.confidence == pytest.approx(0.698)
    assert first.confidence != 0.36
    assert second.confidence != 0.99
    assert second.confidence is not None and first.confidence is not None
    assert abs(second.confidence - 0.99) > 0.2


def test_invalid_event_type_is_rejected_and_engine_creates_no_new_types() -> None:
    scorer = engine()
    bad = raw_event("evt_bad", "LOITERING")
    with pytest.raises(RiskValidationError, match="Invalid event type"):
        scorer.assess(bad)
    assert len(scorer.history) == 0
    assert scorer.assessments_count == 0
    assert sorted(item.value for item in RiskCategory) == [
        "CRITICAL",
        "HIGH",
        "LOW",
        "MODERATE",
    ]


@pytest.mark.parametrize(
    ("overrides", "expected_score"),
    [
        ({"base": 0}, 0),
        ({"base": 24}, 24),
        ({"base": 25}, 25),
        ({"base": 49}, 49),
        ({"base": 50}, 50),
        ({"base": 74}, 74),
        ({"base": 75}, 75),
        ({"base": 100}, 100),
    ],
)
def test_score_boundaries_and_category_threshold_boundaries(
    overrides: dict[str, int], expected_score: int
) -> None:
    score = overrides["base"]
    scorer = engine(
        event_base_weights={
            "NORMAL_VISITOR": score,
            "NIGHT_TIME_PRESENCE": 35,
            "DOORSTEP_LOITERING": 40,
            "PACKAGE_DELIVERED": 10,
            "PACKAGE_REMOVED": 45,
            "UNKNOWN_ACTIVITY": 15,
        }
    )
    item = scorer.assess(raw_event("evt_boundary"))
    assert item.risk_score == expected_score
    expected_category = (
        "LOW"
        if score <= 24
        else "MODERATE"
        if score <= 49
        else "HIGH"
        if score <= 74
        else "CRITICAL"
    )
    assert item.risk_category.value == expected_category
    assert_formula(item)


def test_lower_score_boundary_is_clamped_to_zero() -> None:
    scorer = engine(away_mode="away", away_mode_adjustment=-100)
    item = scorer.assess(raw_event("evt_low"))
    assert item.risk_score == 0
    assert item.risk_category is RiskCategory.LOW
    assert "score_bounds" in factor_names(item)
    assert any("clamped" in adj.reason for adj in item.adjustments)
    assert item.explanation.endswith(
        "This is a configurable heuristic score, not a calibrated probability or "
        "a guarantee of real-world danger."
    )
    assert_formula(item)


def test_upper_score_boundary_is_clamped_to_maximum() -> None:
    scorer = engine(away_mode="away", away_mode_adjustment=100)
    item = scorer.assess(raw_event("evt_high", "NORMAL_VISITOR"))
    # 5 base + 100 away = 105, clamped to 100.
    assert item.risk_score == 100
    assert item.risk_category is RiskCategory.CRITICAL
    assert "score_bounds" in factor_names(item)
    assert_formula(item)

    custom_max = engine(max_score=80, low_max_score=20, moderate_max_score=40, high_max_score=60)
    capped = custom_max.assess(raw_event("evt_max80", "NORMAL_VISITOR"))
    assert capped.risk_score == 5
    high = engine(
        max_score=80,
        low_max_score=20,
        moderate_max_score=40,
        high_max_score=60,
        event_base_weights={
            "NORMAL_VISITOR": 100,
            "NIGHT_TIME_PRESENCE": 35,
            "DOORSTEP_LOITERING": 40,
            "PACKAGE_DELIVERED": 10,
            "PACKAGE_REMOVED": 45,
            "UNKNOWN_ACTIVITY": 15,
        },
    ).assess(raw_event("evt_max80b"))
    assert high.risk_score == 80
    assert high.risk_category is RiskCategory.CRITICAL
    assert_formula(high)


def test_multiple_adjustments_are_each_counted_once_and_stay_bounded() -> None:
    scorer = engine(away_mode="away")
    event = raw_event(
        "evt_combo",
        "DOORSTEP_LOITERING",
        NIGHT,
        source_modules=["detection", "tracking", "sensor_fusion"],
        metadata={
            "dwell_seconds": 130.0,
            "sensor_context_used": True,
            "sensor_agreement": True,
        },
    )
    item = scorer.assess(event)
    # 40 + night 10 + loiter 20 + sensor 5 + away 15 = 90.
    assert item.risk_score == 90
    assert item.risk_category is RiskCategory.CRITICAL
    assert factor_names(item) == [
        "night_time",
        "loitering_duration",
        "sensor_confirmation",
        "away_mode",
    ]
    assert_formula(item)
    assert 0 <= item.risk_score <= 100


def test_repeated_events_do_not_accumulate_without_bound() -> None:
    scorer = engine(away_mode="away", repeated_activity_adjustment=4)
    scores: list[int] = []
    for index in range(12):
        moment = T + timedelta(seconds=index * 20)
        event = raw_event(f"evt_{index}", "NORMAL_VISITOR", moment, track_ids=[3])
        scores.append(scorer.assess(event).risk_score)
    assert scores[0] == 20
    assert all(score == 24 for score in scores[1:])
    assert max(scores) <= 100
    assert len(scorer.history) == 12


def test_history_window_expiration_prevents_old_repeat_adjustment() -> None:
    scorer = engine(repeated_activity_window_seconds=60)
    scorer.assess(raw_event("evt_old", "NORMAL_VISITOR", T, track_ids=[3]))
    later = scorer.assess(
        raw_event("evt_later", "NORMAL_VISITOR", T + timedelta(seconds=61), track_ids=[3])
    )
    assert later.risk_score == 5
    assert "repeated_activity" not in factor_names(later)
    assert len(scorer.history) == 1


def test_history_reset_clears_state_counters_and_repeat_detection() -> None:
    scorer = engine()
    event = raw_event("evt_reset", "NORMAL_VISITOR", T, track_ids=[3])
    first = scorer.assess(event)
    scorer.assess(raw_event("evt_next", "NORMAL_VISITOR", T + timedelta(seconds=30), track_ids=[3]))
    assert scorer.assessments_count == 2
    assert len(scorer.history) == 2
    scorer.reset()
    assert len(scorer.history) == 0
    assert scorer.assessments_count == 0
    assert scorer.duplicate_events == 0
    assert scorer.insufficient_events == 0
    again = scorer.assess(event)
    assert again == first
    assert again.risk_score == 5
    assert scorer.duplicate_events == 0


def test_assessment_timestamp_defaults_to_event_time_and_now_overrides_it() -> None:
    scorer = engine()
    event = raw_event("evt_time", "NORMAL_VISITOR", T)
    default_item = scorer.assess(event)
    assert default_item.assessment_timestamp == format_risk_timestamp(T + timedelta(seconds=1))
    override = T + timedelta(hours=2)
    overridden = scorer.assess(raw_event("evt_time2", "NORMAL_VISITOR", T), now=override)
    assert overridden.assessment_timestamp == format_risk_timestamp(override)


def test_assessment_json_serialisation_for_engine_output() -> None:
    item = engine(away_mode="away").assess(
        raw_event("evt_json", "NIGHT_TIME_PRESENCE", NIGHT)
    )
    payload = item.to_dict()
    text = json.dumps(payload, allow_nan=False)
    restored = RiskAssessment.from_dict(json.loads(text))
    assert restored == item
    assert payload["risk_score"] == 50
    assert payload["risk_category"] == "HIGH"
    assert payload["base_score"] == 35
    assert payload["insufficient_evidence"] is False
    assert payload["policy_version"] == "1.0"
    assert isinstance(payload["adjustments"], list)
    assert set(payload["adjustments"][0]) == {
        "factor_name",
        "adjustment_value",
        "reason",
        "evidence_source",
    }


def test_invalid_configuration_is_rejected_before_scoring() -> None:
    with pytest.raises(ValueError):
        RiskEngine(RiskScoringConfig(low_max_score=30, moderate_max_score=25))
    with pytest.raises(ValueError):
        RiskEngine(RiskScoringConfig(uncertainty_policy="bad"))
    with pytest.raises(RiskValidationError, match="history"):
        RiskEngine(history=[])  # type: ignore[arg-type]


def test_assess_many_preserves_order_and_ids() -> None:
    scorer = engine()
    events = [
        raw_event("evt_a", "NORMAL_VISITOR", T),
        raw_event(
            "evt_b",
            "PACKAGE_DELIVERED",
            T + timedelta(seconds=5),
            track_ids=[8],
            zone_id="driveway",
            metadata={"package_class": "package", "package_key": "p1"},
        ),
    ]
    results = scorer.assess_many(events)
    assert [item.event_id for item in results] == ["evt_a", "evt_b"]
    assert [item.risk_score for item in results] == [5, 10]
    assert scorer.assessments_count == 2
