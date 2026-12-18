"""Deterministic explainable risk scoring engine for EdgeVeil Module 6.

Scoring formula (all factors are optional and applied at most once)::

    subtotal = base_weight[event_type] + valid contextual adjustments
    subtotal = subtotal + uncertainty policy adjustment (only when flagged)
    bounded  = clamp(subtotal, 0, config.max_score)
    risk_score = round_half_up(bounded)
    risk_category = config.category_for_score(risk_score)

The engine never changes an event type, never classifies a new event and never
uses random values or a trained model. Module 5 event confidence is an input to
assessment confidence only; it is not copied or multiplied into the risk score.
"""

from __future__ import annotations

from typing import Any, Optional

from risk_scoring.risk_config import RiskScoringConfig
from risk_scoring.risk_history import RiskHistory
from risk_scoring.risk_models import RiskAssessment, RiskCategory
from risk_scoring.risk_rules import RiskRuleEngine, normalize_event_input
from risk_scoring.risk_utils import (
    RiskValidationError,
    clamp_score,
    format_risk_timestamp,
    make_assessment_id,
    parse_risk_timestamp,
    round_half_up,
)


class RiskEngine:
    """Score Module 5 events and explain each score."""

    def __init__(
        self,
        config: Optional[RiskScoringConfig] = None,
        history: Optional[RiskHistory] = None,
        rules: Optional[RiskRuleEngine] = None,
    ) -> None:
        self.config = config or RiskScoringConfig()
        self.rules = rules or RiskRuleEngine(self.config)
        if history is None:
            history = RiskHistory(
                window_seconds=self.config.repeated_activity_window_seconds,
                max_entries=self.config.history_max_entries,
            )
        elif not isinstance(history, RiskHistory):
            raise RiskValidationError(
                f"history must be a RiskHistory or None, got {type(history).__name__}."
            )
        self.history = history
        self.assessments_count = 0
        self.duplicate_events = 0
        self.insufficient_events = 0

    def reset(self) -> None:
        """Clear history and runtime counters."""
        self.history.clear()
        self.assessments_count = 0
        self.duplicate_events = 0
        self.insufficient_events = 0

    def assess(self, event: Any, now: Optional[Any] = None) -> RiskAssessment:
        """Score one Module 5 ``EventRecord`` or matching event dictionary."""
        facts = normalize_event_input(event)
        existing = self.history.get(facts.event_id)

        if existing is not None and self.config.duplicate_event_policy == "return_existing":
            self.duplicate_events += 1
            return existing

        missing = self.rules.missing_evidence(facts)
        assessment_moment = (
            parse_risk_timestamp(now, "now")
            if now is not None
            else facts.end_timestamp
        )
        base = self.rules.base_score(facts.event_type)

        adjustments = []

        def add(item: Any) -> None:
            if item is not None:
                adjustments.append(item)

        add(self.rules.night_time_adjustment(facts))
        add(self.rules.loitering_adjustment(facts))
        add(self.rules.sensor_confirmation_adjustment(facts))
        add(self.rules.away_mode_adjustment(facts))
        add(self.rules.package_event_adjustment(facts))

        # A duplicate event ID never earns repeated-activity risk again.
        if existing is None:
            prior = self.history.find_prior(
                event_id=facts.event_id,
                reference_time=facts.end_timestamp,
                track_ids=facts.track_ids,
                zone_id=facts.zone_id,
            )
            add(self.rules.repeated_activity_adjustment(prior))
        else:
            self.duplicate_events += 1

        subtotal = float(base) + sum(item.adjustment_value for item in adjustments)
        uncertainty = self.rules.uncertainty_adjustment(subtotal, missing)
        add(uncertainty)
        if uncertainty is not None:
            subtotal += uncertainty.adjustment_value

        bounded = clamp_score(subtotal, 0.0, float(self.config.max_score))
        bounds = self.rules.bounds_adjustment(subtotal, bounded)
        add(bounds)
        if bounds is not None:
            subtotal = bounded
        score = round_half_up(clamp_score(subtotal, 0.0, float(self.config.max_score)))
        category = RiskCategory.from_value(self.config.category_for_score(score))

        assessment_confidence = self.rules.risk_confidence(
            facts, missing, tuple(adjustments)
        )
        evidence_summary = self.rules.build_evidence_summary(facts, missing)
        explanation = self.rules.build_explanation(
            facts,
            base,
            tuple(adjustments),
            missing,
            score,
            category.value,
            assessment_confidence,
        )
        timestamp_text = format_risk_timestamp(assessment_moment)
        assessment = RiskAssessment(
            assessment_id=make_assessment_id(
                facts.event_id,
                self.config.policy_version,
                timestamp_text,
                score,
            ),
            event_id=facts.event_id,
            event_type=facts.event_type,
            risk_score=score,
            risk_category=category,
            base_score=base,
            adjustments=tuple(adjustments),
            evidence_summary=evidence_summary,
            explanation=explanation,
            assessment_timestamp=timestamp_text,
            confidence=assessment_confidence,
            insufficient_evidence=bool(missing),
            policy_version=self.config.policy_version,
            missing_evidence=missing,
        )

        if existing is None:
            self.history.record(
                assessment,
                event_timestamp=facts.end_timestamp,
                track_ids=facts.track_ids,
                zone_id=facts.zone_id,
            )

        self.assessments_count += 1
        if missing:
            self.insufficient_events += 1
        return assessment

    def assess_many(
        self, events: Any, now: Optional[Any] = None
    ) -> tuple[RiskAssessment, ...]:
        """Assess an iterable of events in order and return all assessments."""
        return tuple(self.assess(event, now=now) for event in events)
