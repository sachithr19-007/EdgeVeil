"""Deterministic risk rules and factor builders for EdgeVeil Module 6.

The rules never classify an event again and never create a new event type. They
read one Module 5 event (as an ``EventRecord`` or a matching dictionary), take
its event type as given, and build explainable adjustments.

Every factor is applied at most once:
- ``night_time`` applies only to suspicious event types at night
  (DOORSTEP_LOITERING, PACKAGE_REMOVED, UNKNOWN_ACTIVITY). NIGHT_TIME_PRESENCE
  base weight already represents night presence, and a NORMAL_VISITOR or
  PACKAGE_DELIVERED gets no night adjustment merely from the clock time.
- ``loitering_duration`` applies only to DOORSTEP_LOITERING and only for the
  configured dwell band above the base classification.
- ``sensor_confirmation`` applies only when Module 5 marked fresh supporting
  sensor context. Stale, disconnected or missing sensor data never qualifies.
- ``away_mode`` applies only when the configured home state is explicitly AWAY.
- ``package_event`` applies only with explicit package-specific evidence
  (``package_class`` and ``package_key``); theft is not inferred.
- ``repeated_activity`` applies one fixed adjustment when a distinct prior event
  used the same track or zone inside the history window.
- ``uncertainty_policy`` and ``score_bounds`` are policy adjustments that keep
  low-evidence events and bounded scores transparent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Mapping, Optional

from risk_scoring.risk_config import RiskScoringConfig
from risk_scoring.risk_history import RiskHistoryMatch
from risk_scoring.risk_models import RiskAdjustment
from risk_scoring.risk_utils import (
    RISK_EVENT_TYPES,
    RiskValidationError,
    clean_number,
    describe_night_window,
    finite_number,
    format_risk_timestamp,
    night_window_contains,
    parse_risk_timestamp,
)

FACTOR_NIGHT_TIME = "night_time"
FACTOR_LOITERING_DURATION = "loitering_duration"
FACTOR_SENSOR_CONFIRMATION = "sensor_confirmation"
FACTOR_REPEATED_ACTIVITY = "repeated_activity"
FACTOR_AWAY_MODE = "away_mode"
FACTOR_PACKAGE_EVENT = "package_event"
FACTOR_UNCERTAINTY_POLICY = "uncertainty_policy"
FACTOR_SCORE_BOUNDS = "score_bounds"

SOURCE_EVENT_METADATA = "event_metadata"
SOURCE_SYSTEM_CONFIGURATION = "system_configuration"
SOURCE_RISK_HISTORY = "risk_history"
SOURCE_RISK_POLICY = "risk_scoring_policy"

NIGHT_RISK_EVENT_TYPES: frozenset[str] = frozenset(
    {"DOORSTEP_LOITERING", "PACKAGE_REMOVED", "UNKNOWN_ACTIVITY"}
)
PACKAGE_EVENT_TYPES: frozenset[str] = frozenset(
    {"PACKAGE_DELIVERED", "PACKAGE_REMOVED"}
)

_BAD_SENSOR_TOKENS = (
    "disconnected",
    "stale",
    "invalid",
    "timeout",
    "timed_out",
    "failed",
    "error",
    "unknown",
    "no_sensor_data",
    "not_supplied",
    "no_activity",
    "no_usable_state",
)


# --------------------------------------------------------------------------- #
# Event normalization
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class RiskEventInput:
    """Normalized, metadata-only view of one Module 5 event."""

    event_id: str
    event_type: str
    start_timestamp: datetime
    end_timestamp: datetime
    track_ids: tuple[int, ...]
    zone_id: str
    status: str
    confidence: Optional[float]
    evidence: tuple[str, ...]
    source_modules: tuple[str, ...]
    metadata: dict[str, Any]

    @property
    def duration_seconds(self) -> float:
        return (self.end_timestamp - self.start_timestamp).total_seconds()


def _read(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _enum_value(value: Any) -> Any:
    """Take ``.value`` from an Enum such as Module 5 EventType/EventStatus."""
    if value is None:
        return value
    if isinstance(value, Enum):
        return value.value
    return value


def normalize_event_input(event: Any) -> RiskEventInput:
    """Normalize an EventRecord or event mapping without changing event data."""
    if event is None:
        raise RiskValidationError("event must not be None.")

    raw_event_id = _read(event, "event_id")
    if not isinstance(raw_event_id, str) or not raw_event_id.strip():
        raise RiskValidationError("event_id must be a non-empty string.")
    event_id = raw_event_id.strip()

    raw_type = _enum_value(_read(event, "event_type"))
    if not isinstance(raw_type, str) or not raw_type.strip():
        raise RiskValidationError("event_type must be a non-empty string.")
    event_type = raw_type.strip().upper()
    if event_type not in RISK_EVENT_TYPES:
        known = ", ".join(sorted(RISK_EVENT_TYPES))
        raise RiskValidationError(
            f"Invalid event type {raw_type!r}. Use one of: {known}."
        )

    raw_start = _read(event, "start_timestamp")
    raw_end = _read(event, "end_timestamp")
    if raw_start is None:
        raise RiskValidationError("Event is missing start_timestamp.")
    if raw_end is None:
        raise RiskValidationError("Event is missing end_timestamp.")
    start = parse_risk_timestamp(raw_start, "start_timestamp")
    end = parse_risk_timestamp(raw_end, "end_timestamp")
    if end < start:
        raise RiskValidationError("end_timestamp must not be before start_timestamp.")

    raw_tracks = _read(event, "track_ids", ())
    if raw_tracks is None:
        raw_tracks = ()
    try:
        track_items = list(raw_tracks)
    except TypeError as exc:
        raise RiskValidationError("track_ids must be a sequence of positive integers.") from exc
    track_ids: list[int] = []
    for item in track_items:
        if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
            raise RiskValidationError(
                f"track_ids must be positive integers, got {item!r}."
            )
        track_ids.append(item)
    tracks = tuple(sorted(set(track_ids)))

    raw_zone = _read(event, "zone_id", "")
    zone_id = "" if raw_zone is None else str(raw_zone).strip()

    status_raw = _enum_value(_read(event, "status", "unknown"))
    status = str(status_raw).strip().lower() if status_raw is not None else "unknown"
    if not status:
        status = "unknown"

    raw_confidence = _read(event, "confidence", None)
    confidence: Optional[float]
    if raw_confidence is None:
        confidence = None
    else:
        confidence = finite_number(raw_confidence, "confidence")
        if not 0.0 <= confidence <= 1.0:
            raise RiskValidationError(
                f"confidence must be in [0, 1] or None, got {raw_confidence!r}."
            )

    raw_evidence = _read(event, "evidence", ())
    if raw_evidence is None:
        raw_evidence = ()
    if isinstance(raw_evidence, str):
        raw_evidence = (raw_evidence,)
    try:
        evidence = tuple(str(item) for item in raw_evidence)
    except TypeError as exc:
        raise RiskValidationError("evidence must be a sequence of strings.") from exc

    raw_modules = _read(event, "source_modules", ())
    if raw_modules is None:
        raw_modules = ()
    if isinstance(raw_modules, str):
        raw_modules = (raw_modules,)
    try:
        source_modules = tuple(str(item).strip() for item in raw_modules if str(item).strip())
    except TypeError as exc:
        raise RiskValidationError("source_modules must be a sequence of strings.") from exc

    raw_metadata = _read(event, "metadata", {})
    if raw_metadata is None:
        raw_metadata = {}
    if not isinstance(raw_metadata, Mapping):
        raise RiskValidationError(
            f"metadata must be a mapping, got {type(raw_metadata).__name__}."
        )
    # Only known metadata keys are read by the rules. The full mapping is not
    # copied into any assessment.
    metadata = {
        key: raw_metadata.get(key)
        for key in (
            "dwell_seconds",
            "threshold_seconds",
            "package_class",
            "package_key",
            "sensor_context_used",
            "sensor_fresh",
            "sensor_stale",
            "sensor_agreement",
            "sensor_status",
            "sensor_health",
            "pir_state",
            "mmwave_state",
            "privacy_status",
        )
        if key in raw_metadata
    }

    return RiskEventInput(
        event_id=event_id,
        event_type=event_type,
        start_timestamp=start,
        end_timestamp=end,
        track_ids=tracks,
        zone_id=zone_id,
        status=status,
        confidence=confidence,
        evidence=evidence,
        source_modules=source_modules,
        metadata=metadata,
    )


# --------------------------------------------------------------------------- #
# Rule engine
# --------------------------------------------------------------------------- #
class RiskRuleEngine:
    """Build base scores, contextual adjustments and explanations."""

    def __init__(self, config: Optional[RiskScoringConfig] = None) -> None:
        self.config = config or RiskScoringConfig()

    # ------------------------------------------------------------------ #
    # Base and evidence checks
    # ------------------------------------------------------------------ #
    def base_score(self, event_type: str) -> float:
        try:
            return self.config.event_weight(event_type)
        except ValueError as exc:
            raise RiskValidationError(str(exc)) from exc

    def missing_evidence(self, event: RiskEventInput) -> tuple[str, ...]:
        """Return explicit evidence gaps. Empty tuple means core evidence is usable."""
        missing: list[str] = []
        threshold = self.config.low_confidence_threshold

        if event.confidence is None:
            missing.append("confidence_missing")
        elif threshold > 0.0 and event.confidence < threshold:
            missing.append(
                f"confidence_below_threshold:{event.confidence:.4g}<{threshold:.4g}"
            )
        if not event.evidence:
            missing.append("event_evidence_missing")
        if event.status in {"insufficient_evidence", "unsupported"}:
            missing.append(f"event_status:{event.status}")
        if not event.source_modules:
            missing.append("source_modules_missing")
        if event.event_type in {"PACKAGE_DELIVERED", "PACKAGE_REMOVED"}:
            package_class = event.metadata.get("package_class")
            package_key = event.metadata.get("package_key")
            if not isinstance(package_class, str) or not package_class.strip():
                missing.append("package_specific_evidence_missing")
            if not isinstance(package_key, str) or not package_key.strip():
                missing.append("package_tracking_key_missing")
        return tuple(missing)

    # ------------------------------------------------------------------ #
    # Contextual factors
    # ------------------------------------------------------------------ #
    def night_time_adjustment(self, event: RiskEventInput) -> Optional[RiskAdjustment]:
        value = self.config.night_adjustment
        if value == 0.0:
            return None
        # Only suspicious event types qualify. NIGHT_TIME_PRESENCE base weight
        # already represents night presence; normal visitors and deliveries do
        # not become riskier from clock time alone.
        if event.event_type not in NIGHT_RISK_EVENT_TYPES:
            return None
        if not night_window_contains(
            event.end_timestamp,
            self.config.night_start,
            self.config.night_end,
            self.config.timezone,
        ):
            return None
        window = describe_night_window(
            self.config.night_start, self.config.night_end, self.config.timezone
        )
        reason = (
            f"Event time {format_risk_timestamp(event.end_timestamp)} falls inside "
            f"configured night hours ({window}). This factor applies only to "
            "suspicious event types at night. It is not added to NIGHT_TIME_PRESENCE "
            "(whose base covers night) or to NORMAL_VISITOR and PACKAGE_DELIVERED "
            "without other evidence."
        )
        return RiskAdjustment(
            factor_name=FACTOR_NIGHT_TIME,
            adjustment_value=value,
            reason=reason,
            evidence_source=SOURCE_EVENT_METADATA,
        )

    def loitering_adjustment(self, event: RiskEventInput) -> Optional[RiskAdjustment]:
        if event.event_type != "DOORSTEP_LOITERING":
            return None
        bands = self.config.loitering_duration_bands
        if not bands:
            return None
        raw_dwell = event.metadata.get("dwell_seconds")
        if raw_dwell is None or isinstance(raw_dwell, bool):
            return None
        try:
            dwell = float(raw_dwell)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(dwell) or dwell < 0.0:
            return None
        selected: Optional[tuple[float, float]] = None
        for minimum, adjustment in bands:
            if dwell >= minimum:
                selected = (minimum, adjustment)
        if selected is None or selected[1] == 0.0:
            return None
        minimum, adjustment = selected
        reason = (
            f"Observed dwell {dwell:.1f} s reached the configured loitering band "
            f">= {minimum:.1f} s. The base weight already covers crossing the "
            "loitering threshold, so this adds only the documented prolonged-dwell increment."
        )
        return RiskAdjustment(
            factor_name=FACTOR_LOITERING_DURATION,
            adjustment_value=adjustment,
            reason=reason,
            evidence_source=SOURCE_EVENT_METADATA,
        )

    @staticmethod
    def _bad_sensor_marker(value: Any) -> bool:
        if value is None:
            return False
        if isinstance(value, Mapping):
            return any(RiskRuleEngine._bad_sensor_marker(item) for item in value.values())
        if isinstance(value, (list, tuple)):
            return any(RiskRuleEngine._bad_sensor_marker(item) for item in value)
        text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
        return any(token in text for token in _BAD_SENSOR_TOKENS)

    def sensor_confirmation_adjustment(
        self, event: RiskEventInput
    ) -> Optional[RiskAdjustment]:
        value = self.config.sensor_confirmation_adjustment
        if value == 0.0:
            return None
        if "sensor_fusion" not in event.source_modules:
            return None
        if event.metadata.get("sensor_context_used") is not True:
            return None
        if event.metadata.get("sensor_fresh") is False:
            return None
        if event.metadata.get("sensor_stale") is True:
            return None
        for key in ("sensor_status", "sensor_health"):
            if self._bad_sensor_marker(event.metadata.get(key)):
                return None
        explicit_agreement = event.metadata.get("sensor_agreement")
        if explicit_agreement is False:
            return None

        has_states = (
            event.metadata.get("pir_state") is not None
            or event.metadata.get("mmwave_state") is not None
        )
        both_active = False
        if has_states:
            pir = str(event.metadata.get("pir_state") or "unknown").strip().lower()
            mmwave = str(event.metadata.get("mmwave_state") or "unknown").strip().lower()
            if pir != "active" or mmwave != "active":
                return None
            both_active = True

        if both_active or explicit_agreement is True:
            reason = (
                "Fresh supporting sensor context with PIR and mmWave agreement (both active) "
                "was recorded by Module 5. This increases confidence in the event evidence "
                "only; sensor agreement does not prove suspicious activity."
            )
        else:
            reason = (
                "Fresh supporting sensor context was recorded by Module 5. This increases "
                "confidence in the event evidence only; it does not prove suspicious activity. "
                "Stale or disconnected sensors never qualify."
            )
        return RiskAdjustment(
            factor_name=FACTOR_SENSOR_CONFIRMATION,
            adjustment_value=value,
            reason=reason,
            evidence_source=SOURCE_EVENT_METADATA,
        )

    def away_mode_adjustment(self, event: RiskEventInput) -> Optional[RiskAdjustment]:
        value = self.config.away_mode_adjustment
        if value == 0.0 or self.config.away_mode != "away":
            return None
        return RiskAdjustment(
            factor_name=FACTOR_AWAY_MODE,
            adjustment_value=value,
            reason=(
                "Home mode is configured as AWAY. Activity during Away mode can increase risk."
            ),
            evidence_source=SOURCE_SYSTEM_CONFIGURATION,
        )

    @staticmethod
    def _has_package_evidence(event: RiskEventInput) -> bool:
        package_class = event.metadata.get("package_class")
        package_key = event.metadata.get("package_key")
        return (
            isinstance(package_class, str)
            and bool(package_class.strip())
            and isinstance(package_key, str)
            and bool(package_key.strip())
        )

    def package_event_adjustment(self, event: RiskEventInput) -> Optional[RiskAdjustment]:
        if event.event_type not in PACKAGE_EVENT_TYPES:
            return None
        if not self._has_package_evidence(event):
            return None
        if event.event_type == "PACKAGE_DELIVERED":
            value = self.config.package_delivered_adjustment
            if value == 0.0:
                return None
            reason = (
                "Configured package-delivery adjustment applied with explicit "
                "package-specific evidence. Package delivery normally remains a low-risk "
                "event and theft is not inferred."
            )
        else:
            value = self.config.package_removed_adjustment
            if value == 0.0:
                return None
            reason = (
                "Module 5 recorded explicit package-specific evidence of a confirmed package "
                "missing after the disappearance timeout. The configured package-removal "
                "adjustment is applied; theft is not inferred from absence alone."
            )
        return RiskAdjustment(
            factor_name=FACTOR_PACKAGE_EVENT,
            adjustment_value=value,
            reason=reason,
            evidence_source=SOURCE_EVENT_METADATA,
        )

    def repeated_activity_adjustment(
        self, match: Optional[RiskHistoryMatch]
    ) -> Optional[RiskAdjustment]:
        value = self.config.repeated_activity_adjustment
        if match is None or value == 0.0:
            return None
        basis = "track ID" if match.match_basis == "track_id" else "zone"
        reason = (
            f"Prior distinct event {match.prior_event_id} ({match.prior_event_type}) used "
            f"the same {basis} '{match.matched_value}' {match.age_seconds:.1f} s earlier, "
            f"inside the {self.config.repeated_activity_window_seconds:.1f} s window. "
            "One fixed adjustment is applied per assessment, so repeated events cannot "
            "grow the score without bound."
        )
        return RiskAdjustment(
            factor_name=FACTOR_REPEATED_ACTIVITY,
            adjustment_value=value,
            reason=reason,
            evidence_source=SOURCE_RISK_HISTORY,
        )

    # ------------------------------------------------------------------ #
    # Policy adjustments
    # ------------------------------------------------------------------ #
    def uncertainty_adjustment(
        self, subtotal: float, missing: tuple[str, ...]
    ) -> Optional[RiskAdjustment]:
        if not missing:
            return None
        policy = self.config.uncertainty_policy
        if policy == "flag_only":
            return None
        if policy == "cap_score":
            cap = self.config.uncertainty_score_cap
            if subtotal <= cap:
                return None
            return RiskAdjustment(
                factor_name=FACTOR_UNCERTAINTY_POLICY,
                adjustment_value=cap - subtotal,
                reason=(
                    f"Insufficient evidence is flagged ({'; '.join(missing)}). Uncertainty "
                    f"policy 'cap_score' limits the heuristic risk to {clean_number(cap)}."
                ),
                evidence_source=SOURCE_RISK_POLICY,
            )
        if policy == "reduce":
            reduction = self.config.uncertainty_reduction
            if reduction == 0.0:
                return None
            return RiskAdjustment(
                factor_name=FACTOR_UNCERTAINTY_POLICY,
                adjustment_value=-reduction,
                reason=(
                    f"Insufficient evidence is flagged ({'; '.join(missing)}). Uncertainty "
                    f"policy 'reduce' lowers the heuristic risk by {clean_number(reduction)}."
                ),
                evidence_source=SOURCE_RISK_POLICY,
            )
        return None

    def bounds_adjustment(
        self, subtotal: float, final_score: float
    ) -> Optional[RiskAdjustment]:
        """Explain a clamp when the final bounded score differs from the subtotal."""
        difference = float(final_score) - float(subtotal)
        if abs(difference) < 1e-9:
            return None
        return RiskAdjustment(
            factor_name=FACTOR_SCORE_BOUNDS,
            adjustment_value=difference,
            reason=(
                f"Final heuristic score is clamped to the configured range 0..{self.config.max_score}; "
                f"the pre-clamp subtotal was {clean_number(subtotal)}."
            ),
            evidence_source=SOURCE_RISK_POLICY,
        )

    # ------------------------------------------------------------------ #
    # Evidence and explanation text
    # ------------------------------------------------------------------ #
    def risk_confidence(
        self,
        event: RiskEventInput,
        missing: tuple[str, ...],
        adjustments: tuple[RiskAdjustment, ...],
    ) -> float:
        """Confidence in the assessment from supporting evidence, 0.05 - 0.95.

        This is not the event confidence and not a probability. Module 5 event
        confidence is one weighted input (at most 0.20), never copied. Missing
        evidence lowers the result. Supporting context such as sensor
        confirmation and repeated history raises it slightly.
        """
        factors = {item.factor_name for item in adjustments}
        value = 0.0
        if event.evidence:
            value += 0.15
        if event.source_modules:
            value += 0.10
        if event.status == "confirmed":
            value += 0.15
        elif event.status == "unknown":
            value += 0.05
        if event.confidence is not None:
            value += 0.20 * event.confidence
        if event.track_ids:
            value += 0.10
        if FACTOR_SENSOR_CONFIRMATION in factors:
            value += 0.15
        privacy_status = str(event.metadata.get("privacy_status") or "").strip().lower()
        if privacy_status == "verified":
            value += 0.05
        if FACTOR_REPEATED_ACTIVITY in factors:
            value += 0.10
        if event.event_type in PACKAGE_EVENT_TYPES and self._has_package_evidence(event):
            value += 0.05
        if missing:
            value -= 0.10
        return round(min(0.95, max(0.05, value)), 4)

    def build_evidence_summary(
        self, event: RiskEventInput, missing: tuple[str, ...]
    ) -> tuple[str, ...]:
        lines: list[str] = [
            (
                f"event_id={event.event_id}; event_type={event.event_type}; "
                f"status={event.status}; zone_id={event.zone_id or 'unknown'}; "
                f"track_ids={list(event.track_ids)}"
            )
        ]
        if event.confidence is None:
            lines.append("confidence=missing (Module 5 confidence was not supplied)")
        else:
            lines.append(
                f"confidence={event.confidence:.4f} (Module 5 rule-based score, "
                "not a calibrated probability and not a risk multiplier)"
            )
        if event.evidence:
            lines.extend(f"module_5_evidence: {line}" for line in event.evidence)
        else:
            lines.append("module_5_evidence: missing")
        if missing:
            lines.append("missing_or_weak_evidence: " + ", ".join(missing))
        return tuple(lines)

    def build_explanation(
        self,
        event: RiskEventInput,
        base: float,
        adjustments: tuple[RiskAdjustment, ...],
        missing: tuple[str, ...],
        score: int,
        category: str,
        risk_confidence: Optional[float] = None,
    ) -> str:
        parts: list[str] = [
            f"{event.event_type} has base risk {clean_number(base)}."
        ]
        if adjustments:
            factor_parts = []
            for item in adjustments:
                sign = "+" if item.adjustment_value > 0 else ""
                factor_parts.append(
                    f"{item.factor_name} {sign}{clean_number(item.adjustment_value)} "
                    f"({item.reason})"
                )
            parts.append("Adjustments: " + "; ".join(factor_parts) + ".")
        else:
            parts.append("No contextual adjustments applied.")

        if missing:
            parts.append(
                "Insufficient evidence flagged: "
                + ", ".join(missing)
                + f". Uncertainty policy '{self.config.uncertainty_policy}' was applied."
            )
        else:
            parts.append("Core event evidence is sufficient for this heuristic assessment.")

        if risk_confidence is not None:
            parts.append(
                f"Assessment confidence {risk_confidence:.2f} reflects the available "
                "supporting evidence; it is not a probability and is not copied from "
                "Module 5 event confidence."
            )

        parts.append(
            f"Final heuristic risk score is {score} ({category}). "
            "This is a configurable heuristic score, not a calibrated probability or "
            "a guarantee of real-world danger."
        )
        return " ".join(parts)
