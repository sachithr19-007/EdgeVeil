"""Unit tests for Module 6 RiskScoringConfig validation and categories."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

AI_ENGINE_DIR = Path(__file__).resolve().parents[1]
if str(AI_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_ENGINE_DIR))

from config import RiskScoringConfig  # noqa: E402
from risk_scoring import risk_config as risk_config_module  # noqa: E402
from risk_scoring.risk_config import RiskScoringConfig as ReexportedConfig  # noqa: E402

DEFAULT_WEIGHTS = {
    "NORMAL_VISITOR": 5.0,
    "NIGHT_TIME_PRESENCE": 35.0,
    "DOORSTEP_LOITERING": 40.0,
    "PACKAGE_DELIVERED": 10.0,
    "PACKAGE_REMOVED": 45.0,
    "UNKNOWN_ACTIVITY": 15.0,
}


def test_config_reexport_uses_the_single_config_class() -> None:
    assert ReexportedConfig is RiskScoringConfig
    assert risk_config_module.RiskScoringConfig is RiskScoringConfig


def test_default_weights_and_adjustments() -> None:
    config = RiskScoringConfig()
    assert config.event_base_weights == DEFAULT_WEIGHTS
    assert config.low_max_score == 24
    assert config.moderate_max_score == 49
    assert config.high_max_score == 74
    assert config.max_score == 100
    assert config.night_adjustment == 10.0
    assert config.night_start == "22:00"
    assert config.night_end == "06:00"
    assert config.timezone == "UTC"
    assert config.loitering_duration_bands == ((30.0, 5.0), (60.0, 10.0), (120.0, 20.0))
    assert config.sensor_confirmation_adjustment == 5.0
    assert config.repeated_activity_adjustment == 5.0
    assert config.repeated_activity_window_seconds == 300.0
    assert config.history_max_entries == 500
    assert config.away_mode == "unknown"
    assert config.away_mode_adjustment == 15.0
    assert config.package_delivered_adjustment == 0.0
    assert config.package_removed_adjustment == 5.0
    assert config.duplicate_event_policy == "return_existing"
    assert config.uncertainty_policy == "cap_score"
    assert config.uncertainty_score_cap == 40.0
    assert config.uncertainty_reduction == 10.0
    assert config.low_confidence_threshold == 0.35
    assert config.policy_version == "1.0"
    assert config.report_output_dir.name == "reports"


def test_event_weight_reads_defaults_and_rejects_unknown() -> None:
    config = RiskScoringConfig()
    assert config.event_weight("NORMAL_VISITOR") == 5.0
    assert config.event_weight("night_time_presence") == 35.0
    with pytest.raises(ValueError, match="Unknown event type"):
        config.event_weight("LOITERING")


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0, "LOW"),
        (24, "LOW"),
        (25, "MODERATE"),
        (49, "MODERATE"),
        (50, "HIGH"),
        (74, "HIGH"),
        (75, "CRITICAL"),
        (100, "CRITICAL"),
    ],
)
def test_category_default_boundaries(score: int, expected: str) -> None:
    assert RiskScoringConfig().category_for_score(score) == expected


@pytest.mark.parametrize("score", [-1, 101, float("nan"), float("inf")])
def test_category_rejects_out_of_range_scores(score: float) -> None:
    with pytest.raises(ValueError):
        RiskScoringConfig().category_for_score(score)


def test_custom_thresholds_cover_every_score_without_overlap_or_gap() -> None:
    config = RiskScoringConfig(
        low_max_score=10,
        moderate_max_score=20,
        high_max_score=30,
        max_score=40,
    )
    categories = [config.category_for_score(score) for score in range(0, 41)]
    assert categories[0:11] == ["LOW"] * 11
    assert categories[11:21] == ["MODERATE"] * 10
    assert categories[21:31] == ["HIGH"] * 10
    assert categories[31:41] == ["CRITICAL"] * 10
    with pytest.raises(ValueError):
        config.category_for_score(41)


def test_custom_weights_are_normalized_to_event_type_names() -> None:
    weights = dict(DEFAULT_WEIGHTS)
    weights["normal_visitor"] = 12
    config = RiskScoringConfig(event_base_weights=weights)
    assert config.event_base_weights["NORMAL_VISITOR"] == 12.0
    assert list(config.event_base_weights) == list(DEFAULT_WEIGHTS)


@pytest.mark.parametrize(
    "weights",
    [
        {k: v for k, v in DEFAULT_WEIGHTS.items() if k != "UNKNOWN_ACTIVITY"},
        {**DEFAULT_WEIGHTS, "LOITERING": 10},
        {**DEFAULT_WEIGHTS, "NORMAL_VISITOR": -1},
        {**DEFAULT_WEIGHTS, "NORMAL_VISITOR": 101},
        {**DEFAULT_WEIGHTS, "NORMAL_VISITOR": float("nan")},
        {**DEFAULT_WEIGHTS, "NORMAL_VISITOR": float("inf")},
        {**DEFAULT_WEIGHTS, "NORMAL_VISITOR": True},
        {**DEFAULT_WEIGHTS, "NORMAL_VISITOR": "high"},
    ],
)
def test_invalid_base_weights_are_rejected(weights: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="weight|Base weight|missing|Unknown event"):
        RiskScoringConfig(event_base_weights=weights)  # type: ignore[arg-type]


def test_non_mapping_base_weights_is_rejected() -> None:
    with pytest.raises(ValueError, match="mapping"):
        RiskScoringConfig(event_base_weights=[])  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"low_max_score": -1},
        {"low_max_score": 49, "moderate_max_score": 49},
        {"low_max_score": 50, "moderate_max_score": 49},
        {"moderate_max_score": 74, "high_max_score": 74},
        {"high_max_score": 100},
        {"max_score": 101},
        {"max_score": 0, "low_max_score": 0, "moderate_max_score": 1, "high_max_score": 2},
        {"low_max_score": 24.5},
        {"max_score": True},
    ],
)
def test_invalid_category_thresholds_are_rejected(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        RiskScoringConfig(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"night_start": "25:00"},
        {"night_end": "noon"},
        {"night_start": "22:00", "night_end": "22:00"},
        {"timezone": "Mars/Olympus"},
        {"timezone": ""},
    ],
)
def test_invalid_night_window_is_rejected(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        RiskScoringConfig(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "field",
    [
        "night_adjustment",
        "sensor_confirmation_adjustment",
        "repeated_activity_adjustment",
        "away_mode_adjustment",
        "package_delivered_adjustment",
        "package_removed_adjustment",
    ],
)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -101, 101, True, "ten"])
def test_invalid_adjustment_values_are_rejected(field: str, value: object) -> None:
    with pytest.raises(ValueError):
        RiskScoringConfig(**{field: value})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bands",
    [
        ((60, 10), (30, 5)),
        ((30, 5), (30, 10)),
        ((-1, 5),),
        ((30, 101),),
        ((30,),),
        ("30:5",),
        ((30, float("nan")),),
        ((True, 5),),
    ],
)
def test_invalid_loitering_bands_are_rejected(bands: object) -> None:
    with pytest.raises(ValueError):
        RiskScoringConfig(loitering_duration_bands=bands)  # type: ignore[arg-type]


def test_loitering_bands_may_be_empty_to_disable_adjustment() -> None:
    assert RiskScoringConfig(loitering_duration_bands=()).loitering_duration_bands == ()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"repeated_activity_window_seconds": 0},
        {"repeated_activity_window_seconds": -5},
        {"history_max_entries": 0},
        {"history_max_entries": True},
        {"away_mode": "vacation"},
        {"duplicate_event_policy": "ignore"},
        {"uncertainty_policy": "multiply"},
        {"uncertainty_score_cap": 101},
        {"uncertainty_score_cap": -1},
        {"uncertainty_reduction": -1},
        {"uncertainty_reduction": 101},
        {"low_confidence_threshold": -0.1},
        {"low_confidence_threshold": 1.1},
        {"low_confidence_threshold": float("nan")},
        {"policy_version": "  "},
    ],
)
def test_invalid_policy_and_history_settings_are_rejected(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        RiskScoringConfig(**kwargs)  # type: ignore[arg-type]


def test_config_normalizes_choices_and_accepts_negative_adjustments() -> None:
    config = RiskScoringConfig(
        away_mode=" AWAY ",
        duplicate_event_policy="REASSESS_WITHOUT_REPEAT",
        uncertainty_policy="Reduce",
        away_mode_adjustment=-100,
        night_adjustment=0,
    )
    assert config.away_mode == "away"
    assert config.duplicate_event_policy == "reassess_without_repeat"
    assert config.uncertainty_policy == "reduce"
    assert config.away_mode_adjustment == -100.0
    assert config.night_adjustment == 0.0


def test_from_env_reads_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("EDGEVEIL_RISK_WEIGHT_NIGHT_TIME_PRESENCE", "42")
    monkeypatch.setenv("EDGEVEIL_RISK_LOW_MAX", "10")
    monkeypatch.setenv("EDGEVEIL_RISK_MODERATE_MAX", "20")
    monkeypatch.setenv("EDGEVEIL_RISK_HIGH_MAX", "30")
    monkeypatch.setenv("EDGEVEIL_RISK_MAX_SCORE", "40")
    monkeypatch.setenv("EDGEVEIL_RISK_NIGHT_START", "21:00")
    monkeypatch.setenv("EDGEVEIL_RISK_NIGHT_END", "05:30")
    monkeypatch.setenv("EDGEVEIL_RISK_TIMEZONE", "+02:00")
    monkeypatch.setenv("EDGEVEIL_RISK_NIGHT_ADJ", "7.5")
    monkeypatch.setenv("EDGEVEIL_RISK_LOITER_BANDS", "10:2,20:4")
    monkeypatch.setenv("EDGEVEIL_RISK_SENSOR_ADJ", "3")
    monkeypatch.setenv("EDGEVEIL_RISK_REPEAT_ADJ", "4")
    monkeypatch.setenv("EDGEVEIL_RISK_REPEAT_WINDOW", "90")
    monkeypatch.setenv("EDGEVEIL_RISK_HISTORY_MAX", "25")
    monkeypatch.setenv("EDGEVEIL_RISK_AWAY_MODE", "away")
    monkeypatch.setenv("EDGEVEIL_RISK_AWAY_ADJ", "15")
    monkeypatch.setenv("EDGEVEIL_RISK_PACKAGE_DELIVERED_ADJ", "1")
    monkeypatch.setenv("EDGEVEIL_RISK_PACKAGE_REMOVED_ADJ", "6")
    monkeypatch.setenv("EDGEVEIL_RISK_DUPLICATE_POLICY", "reassess_without_repeat")
    monkeypatch.setenv("EDGEVEIL_RISK_UNCERTAINTY_POLICY", "reduce")
    monkeypatch.setenv("EDGEVEIL_RISK_UNCERTAINTY_CAP", "35")
    monkeypatch.setenv("EDGEVEIL_RISK_UNCERTAINTY_REDUCTION", "7")
    monkeypatch.setenv("EDGEVEIL_RISK_MIN_CONFIDENCE", "0.5")
    monkeypatch.setenv("EDGEVEIL_RISK_POLICY_VERSION", "2.1")
    monkeypatch.setenv("EDGEVEIL_RISK_OUTPUT_DIR", str(tmp_path / "risk"))

    config = RiskScoringConfig.from_env()

    assert config.event_base_weights["NIGHT_TIME_PRESENCE"] == 42.0
    assert config.low_max_score == 10
    assert config.moderate_max_score == 20
    assert config.high_max_score == 30
    assert config.max_score == 40
    assert config.night_start == "21:00"
    assert config.night_end == "05:30"
    assert config.timezone == "+02:00"
    assert config.night_adjustment == 7.5
    assert config.loitering_duration_bands == ((10.0, 2.0), (20.0, 4.0))
    assert config.sensor_confirmation_adjustment == 3.0
    assert config.repeated_activity_adjustment == 4.0
    assert config.repeated_activity_window_seconds == 90.0
    assert config.history_max_entries == 25
    assert config.away_mode == "away"
    assert config.away_mode_adjustment == 15.0
    assert config.package_delivered_adjustment == 1.0
    assert config.package_removed_adjustment == 6.0
    assert config.duplicate_event_policy == "reassess_without_repeat"
    assert config.uncertainty_policy == "reduce"
    assert config.uncertainty_score_cap == 35.0
    assert config.uncertainty_reduction == 7.0
    assert config.low_confidence_threshold == 0.5
    assert config.policy_version == "2.1"
    assert config.output_dir == tmp_path / "risk"


def test_from_env_accepts_disabled_bands_and_validates_choices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EDGEVEIL_RISK_LOITER_BANDS", "none")
    assert RiskScoringConfig.from_env().loitering_duration_bands == ()
    monkeypatch.setenv("EDGEVEIL_RISK_LOITER_BANDS", "30-5")
    with pytest.raises(ValueError, match="EDGEVEIL_RISK_LOITER_BANDS"):
        RiskScoringConfig.from_env()
    monkeypatch.delenv("EDGEVEIL_RISK_LOITER_BANDS")
    monkeypatch.setenv("EDGEVEIL_RISK_AWAY_MODE", "holiday")
    with pytest.raises(ValueError, match="EDGEVEIL_RISK_AWAY_MODE"):
        RiskScoringConfig.from_env()
    monkeypatch.setenv("EDGEVEIL_RISK_AWAY_MODE", "unknown")
    monkeypatch.setenv("EDGEVEIL_RISK_UNCERTAINTY_POLICY", "maybe")
    with pytest.raises(ValueError, match="EDGEVEIL_RISK_UNCERTAINTY_POLICY"):
        RiskScoringConfig.from_env()
    monkeypatch.setenv("EDGEVEIL_RISK_UNCERTAINTY_POLICY", "flag_only")
    monkeypatch.setenv("EDGEVEIL_RISK_MAX_SCORE", "not-a-number")
    with pytest.raises(ValueError, match="EDGEVEIL_RISK_MAX_SCORE"):
        RiskScoringConfig.from_env()


def test_config_does_not_depend_on_math_outside_standard_library() -> None:
    # Simple guard that the module imports safely and no GPU/model dependency is needed.
    assert math.isfinite(RiskScoringConfig().night_adjustment)
