"""EdgeVeil Module 6: explainable risk scoring.

The module scores Module 5 ``EventRecord`` objects with deterministic,
configurable rules. It does not classify events again, does not create event
types, and does not use an LLM, a trained model or random values.

Public interface::

    from config import RiskScoringConfig
    from event_classification import EventRecord
    from risk_scoring import RiskEngine

    engine = RiskEngine(RiskScoringConfig(away_mode="away"))
    assessment = engine.assess(event_record)
    print(assessment.risk_score, assessment.risk_category.value, assessment.explanation)

Risk scores are configurable heuristic scores, not statistically calibrated
probabilities or guarantees of real-world danger.

Lazy imports keep ``python -m risk_scoring.risk_processor`` free of import
warnings.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from risk_scoring.risk_config import RiskScoringConfig
from risk_scoring.risk_engine import RiskEngine
from risk_scoring.risk_history import (
    RiskHistory,
    RiskHistoryEntry,
    RiskHistoryMatch,
)
from risk_scoring.risk_models import (
    RiskAdjustment,
    RiskAssessment,
    RiskCategory,
)
from risk_scoring.risk_rules import (
    FACTOR_AWAY_MODE,
    FACTOR_LOITERING_DURATION,
    FACTOR_NIGHT_TIME,
    FACTOR_PACKAGE_EVENT,
    FACTOR_REPEATED_ACTIVITY,
    FACTOR_SCORE_BOUNDS,
    FACTOR_SENSOR_CONFIRMATION,
    FACTOR_UNCERTAINTY_POLICY,
    RiskEventInput,
    RiskRuleEngine,
    normalize_event_input,
)
from risk_scoring.risk_utils import (
    RISK_EVENT_TYPES,
    RiskScoringError,
    RiskValidationError,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from risk_scoring.risk_processor import (
        RiskProcessingReport,
        RiskProcessor,
        load_events,
    )

_PROCESSOR_NAMES = frozenset(
    {
        "RiskProcessingReport",
        "RiskProcessor",
        "load_events",
        "write_risk_json",
    }
)


def __getattr__(name: str) -> Any:
    if name in _PROCESSOR_NAMES:
        if name == "write_risk_json":
            module = import_module("risk_scoring.risk_utils")
        else:
            module = import_module("risk_scoring.risk_processor")
        return getattr(module, name)
    raise AttributeError(f"module 'risk_scoring' has no attribute {name!r}")


__all__ = [
    "FACTOR_AWAY_MODE",
    "FACTOR_LOITERING_DURATION",
    "FACTOR_NIGHT_TIME",
    "FACTOR_PACKAGE_EVENT",
    "FACTOR_REPEATED_ACTIVITY",
    "FACTOR_SCORE_BOUNDS",
    "FACTOR_SENSOR_CONFIRMATION",
    "FACTOR_UNCERTAINTY_POLICY",
    "RISK_EVENT_TYPES",
    "RiskAdjustment",
    "RiskAssessment",
    "RiskCategory",
    "RiskEngine",
    "RiskEventInput",
    "RiskHistory",
    "RiskHistoryEntry",
    "RiskHistoryMatch",
    "RiskProcessingReport",
    "RiskProcessor",
    "RiskRuleEngine",
    "RiskScoringConfig",
    "RiskScoringError",
    "RiskValidationError",
    "load_events",
    "normalize_event_input",
    "write_risk_json",
]
