"""Data records for EdgeVeil Module 6 risk scoring.

All records are metadata only: event IDs, event types, scores, factor names,
reasons, evidence summaries and timezone-aware timestamps. No record holds a
camera frame, pixel array or personal biometric data.

A risk score is a configurable heuristic score, not a statistically calibrated
probability and not a guarantee of real-world danger.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Optional

from risk_scoring.risk_utils import (
    RISK_EVENT_TYPES,
    RiskValidationError,
    clean_number,
    finite_number,
    format_risk_timestamp,
    parse_risk_timestamp,
)


# --------------------------------------------------------------------------- #
# Enumerations
# --------------------------------------------------------------------------- #
class RiskCategory(str, Enum):
    """Risk category derived from configured score thresholds."""

    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"

    @classmethod
    def from_value(cls, value: Any) -> "RiskCategory":
        if isinstance(value, cls):
            return value
        text = str(value).strip().upper()
        try:
            return cls(text)
        except ValueError:
            known = ", ".join(item.value for item in cls)
            raise RiskValidationError(
                f"Unknown risk category {value!r}. Use one of: {known}."
            ) from None

    @classmethod
    def from_score(
        cls,
        score: Any,
        low_max: int = 24,
        moderate_max: int = 49,
        high_max: int = 74,
    ) -> "RiskCategory":
        """Default-threshold helper. The engine uses ``RiskScoringConfig`` instead."""
        value = finite_number(score, "risk_score")
        if not 0.0 <= value <= 100.0:
            raise RiskValidationError(f"risk_score must be in [0, 100], got {score!r}.")
        if value <= low_max:
            return cls.LOW
        if value <= moderate_max:
            return cls.MODERATE
        if value <= high_max:
            return cls.HIGH
        return cls.CRITICAL


# --------------------------------------------------------------------------- #
# Adjustment record
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class RiskAdjustment:
    """One explainable contextual adjustment to the base risk score."""

    factor_name: str
    adjustment_value: float
    reason: str
    evidence_source: str

    def __post_init__(self) -> None:
        if not isinstance(self.factor_name, str) or not self.factor_name.strip():
            raise RiskValidationError("factor_name must be a non-empty string.")
        factor = self.factor_name.strip().lower()
        if not all(part.isalnum() or part == "_" for part in factor):
            raise RiskValidationError(
                f"factor_name must use letters, digits and underscores, got {self.factor_name!r}."
            )
        object.__setattr__(self, "factor_name", factor)

        value = finite_number(self.adjustment_value, "adjustment_value")
        if not -1000.0 <= value <= 1000.0:
            raise RiskValidationError(
                "adjustment_value must be in [-1000, 1000], "
                f"got {self.adjustment_value!r}."
            )
        object.__setattr__(self, "adjustment_value", value)

        if not isinstance(self.reason, str) or not self.reason.strip():
            raise RiskValidationError("reason must be a non-empty string.")
        object.__setattr__(self, "reason", self.reason.strip())

        if not isinstance(self.evidence_source, str) or not self.evidence_source.strip():
            raise RiskValidationError("evidence_source must be a non-empty string.")
        object.__setattr__(self, "evidence_source", self.evidence_source.strip())

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_name": self.factor_name,
            "adjustment_value": clean_number(self.adjustment_value),
            "reason": self.reason,
            "evidence_source": self.evidence_source,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RiskAdjustment":
        if not isinstance(payload, Mapping):
            raise RiskValidationError(
                f"Expected an adjustment mapping, got {type(payload).__name__}."
            )
        try:
            return cls(
                factor_name=str(payload["factor_name"]),
                adjustment_value=payload["adjustment_value"],
                reason=str(payload["reason"]),
                evidence_source=str(payload["evidence_source"]),
            )
        except KeyError as exc:
            raise RiskValidationError(
                f"Risk adjustment is missing field {exc}."
            ) from exc


# --------------------------------------------------------------------------- #
# Risk assessment
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class RiskAssessment:
    """Explainable risk assessment for one Module 5 event.

    Attributes:
        assessment_id: Deterministic ID for this assessment.
        event_id: Module 5 event ID that was assessed.
        event_type: One of the six Module 5 event type names.
        risk_score: Final bounded heuristic score, 0 - 100.
        risk_category: LOW, MODERATE, HIGH or CRITICAL.
        base_score: Configured base weight for the event type.
        adjustments: Contextual adjustments applied, at most one per factor.
        evidence_summary: Metadata-only lines that support the assessment.
        explanation: Human-readable reason for the score.
        assessment_timestamp: ISO 8601 UTC timestamp of the assessment.
        confidence: Risk-assessment confidence derived from the available
            supporting evidence, in 0.05 - 0.95, or None when an external caller
            constructs a record without it. It is not a probability, is not the
            risk score and is not copied from Module 5 event confidence.
        insufficient_evidence: True when core event evidence is missing or weak.
        policy_version: Version of the scoring policy.
        missing_evidence: Explicit list of missing or weak evidence items.
    """

    assessment_id: str
    event_id: str
    event_type: str
    risk_score: int | float
    risk_category: RiskCategory
    base_score: int | float
    adjustments: tuple[RiskAdjustment, ...]
    evidence_summary: tuple[str, ...]
    explanation: str
    assessment_timestamp: str
    confidence: Optional[float]
    insufficient_evidence: bool
    policy_version: str
    missing_evidence: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not isinstance(self.assessment_id, str) or not self.assessment_id.strip():
            raise RiskValidationError("assessment_id must be a non-empty string.")
        object.__setattr__(self, "assessment_id", self.assessment_id.strip())

        if not isinstance(self.event_id, str) or not self.event_id.strip():
            raise RiskValidationError("event_id must be a non-empty string.")
        object.__setattr__(self, "event_id", self.event_id.strip())

        if not isinstance(self.event_type, str):
            raise RiskValidationError(
                f"event_type must be a string, got {type(self.event_type).__name__}."
            )
        event_type = self.event_type.strip().upper()
        if event_type not in RISK_EVENT_TYPES:
            known = ", ".join(sorted(RISK_EVENT_TYPES))
            raise RiskValidationError(
                f"Invalid event type {self.event_type!r}. Use one of: {known}."
            )
        object.__setattr__(self, "event_type", event_type)

        score = finite_number(self.risk_score, "risk_score")
        if not 0.0 <= score <= 100.0:
            raise RiskValidationError(
                f"risk_score must be in [0, 100], got {self.risk_score!r}."
            )
        object.__setattr__(self, "risk_score", clean_number(score))

        base = finite_number(self.base_score, "base_score")
        if not 0.0 <= base <= 100.0:
            raise RiskValidationError(
                f"base_score must be in [0, 100], got {self.base_score!r}."
            )
        object.__setattr__(self, "base_score", clean_number(base))

        object.__setattr__(self, "risk_category", RiskCategory.from_value(self.risk_category))

        try:
            adjustments = tuple(self.adjustments)
        except TypeError as exc:
            raise RiskValidationError("adjustments must be a sequence.") from exc
        for item in adjustments:
            if not isinstance(item, RiskAdjustment):
                raise RiskValidationError(
                    "Every adjustment must be a RiskAdjustment, got "
                    f"{type(item).__name__}."
                )
        factors = [item.factor_name for item in adjustments]
        if len(set(factors)) != len(factors):
            raise RiskValidationError(
                "Each factor may appear only once in adjustments; duplicate factors: "
                f"{sorted({name for name in factors if factors.count(name) > 1})}."
            )
        object.__setattr__(self, "adjustments", adjustments)

        try:
            summary = tuple(str(item) for item in self.evidence_summary)
        except TypeError as exc:
            raise RiskValidationError("evidence_summary must be a sequence of strings.") from exc
        if not summary or any(not item.strip() for item in summary):
            raise RiskValidationError("evidence_summary must contain non-empty lines.")
        object.__setattr__(
            self, "evidence_summary", tuple(item.strip() for item in summary)
        )

        if not isinstance(self.explanation, str) or not self.explanation.strip():
            raise RiskValidationError("explanation must be a non-empty string.")
        object.__setattr__(self, "explanation", self.explanation.strip())

        parsed = parse_risk_timestamp(self.assessment_timestamp, "assessment_timestamp")
        object.__setattr__(self, "assessment_timestamp", format_risk_timestamp(parsed))

        if self.confidence is not None:
            confidence = finite_number(self.confidence, "confidence")
            if not 0.0 <= confidence <= 1.0:
                raise RiskValidationError(
                    f"confidence must be in [0, 1] or None, got {self.confidence!r}."
                )
            object.__setattr__(self, "confidence", confidence)

        object.__setattr__(self, "insufficient_evidence", bool(self.insufficient_evidence))

        if not isinstance(self.policy_version, str) or not self.policy_version.strip():
            raise RiskValidationError("policy_version must be a non-empty string.")
        object.__setattr__(self, "policy_version", self.policy_version.strip())

        try:
            missing = tuple(str(item) for item in self.missing_evidence)
        except TypeError as exc:
            raise RiskValidationError("missing_evidence must be a sequence of strings.") from exc
        object.__setattr__(self, "missing_evidence", missing)

    def to_dict(self) -> dict[str, Any]:
        return {
            "assessment_id": self.assessment_id,
            "event_id": self.event_id,
            "event_type": self.event_type,
            "risk_score": clean_number(float(self.risk_score)),
            "risk_category": self.risk_category.value,
            "base_score": clean_number(float(self.base_score)),
            "adjustments": [item.to_dict() for item in self.adjustments],
            "evidence_summary": list(self.evidence_summary),
            "explanation": self.explanation,
            "assessment_timestamp": self.assessment_timestamp,
            "confidence": (
                None if self.confidence is None else round(float(self.confidence), 4)
            ),
            "insufficient_evidence": bool(self.insufficient_evidence),
            "policy_version": self.policy_version,
            "missing_evidence": list(self.missing_evidence),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RiskAssessment":
        if not isinstance(payload, Mapping):
            raise RiskValidationError(
                f"Expected an assessment mapping, got {type(payload).__name__}."
            )
        try:
            return cls(
                assessment_id=str(payload["assessment_id"]),
                event_id=str(payload["event_id"]),
                event_type=str(payload["event_type"]),
                risk_score=payload["risk_score"],
                risk_category=RiskCategory.from_value(payload["risk_category"]),
                base_score=payload["base_score"],
                adjustments=tuple(
                    RiskAdjustment.from_dict(item) for item in payload.get("adjustments", ())
                ),
                evidence_summary=tuple(payload.get("evidence_summary", ())),
                explanation=str(payload["explanation"]),
                assessment_timestamp=str(payload["assessment_timestamp"]),
                confidence=payload.get("confidence"),
                insufficient_evidence=bool(payload.get("insufficient_evidence", False)),
                policy_version=str(payload["policy_version"]),
                missing_evidence=tuple(payload.get("missing_evidence", ())),
            )
        except KeyError as exc:
            raise RiskValidationError(
                f"Risk assessment is missing field {exc}."
            ) from exc
