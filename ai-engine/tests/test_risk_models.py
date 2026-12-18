"""Unit tests for Module 6 risk records, validation and JSON serialisation."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

AI_ENGINE_DIR = Path(__file__).resolve().parents[1]
if str(AI_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_ENGINE_DIR))

from risk_scoring.risk_models import (  # noqa: E402
    RiskAdjustment,
    RiskAssessment,
    RiskCategory,
)
from risk_scoring.risk_utils import (  # noqa: E402
    RiskValidationError,
    clean_number,
    format_risk_timestamp,
    make_assessment_id,
    round_half_up,
)

T = datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)


def adjustment(
    name: str = "away_mode",
    value: float = 15.0,
    reason: str = "Home mode is configured as AWAY.",
    source: str = "system_configuration",
) -> RiskAdjustment:
    return RiskAdjustment(name, value, reason, source)


def assessment(**overrides: object) -> RiskAssessment:
    values: dict[str, object] = {
        "assessment_id": "risk_abc123",
        "event_id": "evt_001",
        "event_type": "NIGHT_TIME_PRESENCE",
        "risk_score": 50,
        "risk_category": RiskCategory.HIGH,
        "base_score": 35,
        "adjustments": (adjustment(),),
        "evidence_summary": ("event_id=evt_001; event_type=NIGHT_TIME_PRESENCE",),
        "explanation": "Night presence during Away mode.",
        "assessment_timestamp": format_risk_timestamp(T),
        "confidence": 0.8,
        "insufficient_evidence": False,
        "policy_version": "1.0",
        "missing_evidence": (),
    }
    values.update(overrides)
    return RiskAssessment(**values)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Enum and helpers
# --------------------------------------------------------------------------- #
def test_risk_category_from_value_and_score() -> None:
    assert RiskCategory.from_value("high") is RiskCategory.HIGH
    assert RiskCategory.from_value(RiskCategory.LOW) is RiskCategory.LOW
    with pytest.raises(RiskValidationError, match="Unknown risk category"):
        RiskCategory.from_value("SEVERE")
    assert RiskCategory.from_score(24) is RiskCategory.LOW
    assert RiskCategory.from_score(25) is RiskCategory.MODERATE
    assert RiskCategory.from_score(49) is RiskCategory.MODERATE
    assert RiskCategory.from_score(50) is RiskCategory.HIGH
    assert RiskCategory.from_score(74) is RiskCategory.HIGH
    assert RiskCategory.from_score(75) is RiskCategory.CRITICAL
    with pytest.raises(RiskValidationError):
        RiskCategory.from_score(101)


def test_rounding_and_clean_number_are_deterministic() -> None:
    assert round_half_up(24.5) == 25
    assert round_half_up(24.4) == 24
    assert round_half_up(-0.5) == -1
    assert clean_number(15.0) == 15
    assert clean_number(15.25) == 15.25
    assert make_assessment_id("evt_1", "1.0", "2026-01-01T00:00:00.000+00:00") == make_assessment_id(
        "evt_1", "1.0", "2026-01-01T00:00:00.000+00:00"
    )
    assert make_assessment_id("evt_1", "1.0", "x") != make_assessment_id("evt_2", "1.0", "x")


# --------------------------------------------------------------------------- #
# RiskAdjustment
# --------------------------------------------------------------------------- #
def test_adjustment_to_dict_and_roundtrip() -> None:
    item = adjustment()
    payload = item.to_dict()
    assert payload == {
        "factor_name": "away_mode",
        "adjustment_value": 15,
        "reason": "Home mode is configured as AWAY.",
        "evidence_source": "system_configuration",
    }
    assert RiskAdjustment.from_dict(payload) == item
    json.dumps(payload)


def test_negative_adjustment_is_allowed_and_normalized() -> None:
    item = adjustment(name="uncertainty_policy", value=-10, reason="Cap applied.")
    assert item.factor_name == "uncertainty_policy"
    assert item.adjustment_value == -10.0
    assert item.to_dict()["adjustment_value"] == -10


@pytest.mark.parametrize(
    "kwargs",
    [
        {"factor_name": ""},
        {"factor_name": " "},
        {"factor_name": "bad name!"},
        {"adjustment_value": float("nan")},
        {"adjustment_value": float("inf")},
        {"adjustment_value": 1001},
        {"adjustment_value": -1001},
        {"adjustment_value": True},
        {"reason": ""},
        {"evidence_source": ""},
    ],
)
def test_adjustment_rejects_invalid_fields(kwargs: dict[str, object]) -> None:
    base: dict[str, object] = {
        "factor_name": "away_mode",
        "adjustment_value": 10,
        "reason": "Reason.",
        "evidence_source": "system_configuration",
    }
    base.update(kwargs)
    with pytest.raises(RiskValidationError):
        RiskAdjustment(**base)  # type: ignore[arg-type]


def test_adjustment_from_dict_rejects_missing_fields() -> None:
    with pytest.raises(RiskValidationError, match="missing field"):
        RiskAdjustment.from_dict({"factor_name": "away_mode"})
    with pytest.raises(RiskValidationError, match="mapping"):
        RiskAdjustment.from_dict(["away_mode"])  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# RiskAssessment
# --------------------------------------------------------------------------- #
def test_assessment_fields_and_dict_shape() -> None:
    item = assessment()
    payload = item.to_dict()
    assert set(payload) == {
        "assessment_id",
        "event_id",
        "event_type",
        "risk_score",
        "risk_category",
        "base_score",
        "adjustments",
        "evidence_summary",
        "explanation",
        "assessment_timestamp",
        "confidence",
        "insufficient_evidence",
        "policy_version",
        "missing_evidence",
    }
    assert payload["event_id"] == "evt_001"
    assert payload["risk_score"] == 50
    assert payload["risk_category"] == "HIGH"
    assert payload["base_score"] == 35
    assert payload["adjustments"] == [
        {
            "factor_name": "away_mode",
            "adjustment_value": 15,
            "reason": "Home mode is configured as AWAY.",
            "evidence_source": "system_configuration",
        }
    ]
    assert payload["confidence"] == 0.8
    assert payload["insufficient_evidence"] is False
    assert payload["policy_version"] == "1.0"
    assert payload["missing_evidence"] == []
    # Sum of base and adjustments matches the example score.
    assert payload["base_score"] + sum(
        entry["adjustment_value"] for entry in payload["adjustments"]
    ) == payload["risk_score"]


def test_assessment_json_serialisable_and_roundtrip() -> None:
    item = assessment()
    payload = item.to_dict()
    text = json.dumps(payload, allow_nan=False)
    loaded = json.loads(text)
    restored = RiskAssessment.from_dict(loaded)
    assert restored == item
    for forbidden in ("raw_frame", "image_data", "pixel_data", "raw_image_path"):
        assert forbidden not in text


def test_assessment_supports_missing_confidence_and_missing_evidence() -> None:
    item = assessment(
        event_type="PACKAGE_REMOVED",
        risk_score=40,
        risk_category=RiskCategory.MODERATE,
        base_score=45,
        adjustments=(),
        confidence=None,
        insufficient_evidence=True,
        missing_evidence=("confidence_missing",),
    )
    payload = item.to_dict()
    assert payload["confidence"] is None
    assert payload["insufficient_evidence"] is True
    assert payload["missing_evidence"] == ["confidence_missing"]


def test_assessment_accepts_zero_and_one_hundred_boundaries() -> None:
    assert assessment(risk_score=0, risk_category=RiskCategory.LOW).risk_score == 0
    assert assessment(risk_score=100, risk_category=RiskCategory.CRITICAL).risk_score == 100


@pytest.mark.parametrize(
    "overrides",
    [
        {"assessment_id": ""},
        {"event_id": " "},
        {"event_type": "LOITERING"},
        {"event_type": 123},
        {"risk_score": -1},
        {"risk_score": 101},
        {"risk_score": float("nan")},
        {"risk_score": True},
        {"base_score": -1},
        {"base_score": 101},
        {"risk_category": "SEVERE"},
        {"adjustments": (adjustment(), adjustment())},
        {"adjustments": ({"factor_name": "away_mode"},)},
        {"evidence_summary": ()},
        {"evidence_summary": ("",)},
        {"explanation": " "},
        {"assessment_timestamp": "yesterday"},
        {"confidence": 1.2},
        {"confidence": -0.1},
        {"confidence": float("nan")},
        {"policy_version": ""},
    ],
)
def test_assessment_rejects_invalid_fields(overrides: dict[str, object]) -> None:
    with pytest.raises(RiskValidationError):
        assessment(**overrides)


def test_assessment_normalizes_event_type_and_naive_timestamp() -> None:
    item = assessment(
        event_type="night_time_presence",
        assessment_timestamp="2026-12-14T12:00:00",
        risk_score=50.0,
        base_score=35.0,
    )
    assert item.event_type == "NIGHT_TIME_PRESENCE"
    assert item.assessment_timestamp.endswith("+00:00")
    assert item.risk_score == 50
    assert item.base_score == 35


def test_assessment_from_dict_rejects_missing_fields_and_bad_input() -> None:
    payload = assessment().to_dict()
    with pytest.raises(RiskValidationError, match="missing field"):
        RiskAssessment.from_dict({"assessment_id": "risk_1"})
    with pytest.raises(RiskValidationError, match="mapping"):
        RiskAssessment.from_dict([payload])  # type: ignore[arg-type]
    with pytest.raises(RiskValidationError):
        RiskAssessment.from_dict({**payload, "adjustments": [{"factor_name": "x"}]})
