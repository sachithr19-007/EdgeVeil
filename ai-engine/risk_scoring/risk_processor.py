"""Integration processor and CLI for EdgeVeil Module 6 risk scoring.

Input is a Module 5 ``EventRecord``, a Module 5 classification result or report,
or the JSON form of one of those. The processor does not reclassify events and
never creates a new event type.

Command line, from ``ai-engine``::

    python -m risk_scoring.risk_processor --events output/event_classification/reports/sample_events.json
    python -m risk_scoring.risk_processor --events sample_events.json --away-mode away
    python -m risk_scoring.risk_processor --events sample_events.json --weight NIGHT_TIME_PRESENCE=40

Only metadata is read and written. No video or image is opened.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from risk_scoring.risk_config import RiskScoringConfig
from risk_scoring.risk_engine import RiskEngine
from risk_scoring.risk_models import RiskAssessment
from risk_scoring.risk_utils import (
    RiskScoringError,
    RiskValidationError,
    format_risk_timestamp,
    parse_risk_timestamp,
    utc_now,
    write_risk_json,
)

LOGGER = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Event input helpers
# --------------------------------------------------------------------------- #
def _extract_events(payload: Any) -> list[Any]:
    """Accept an EventRecord, report object, report dict, list or single event dict."""
    if payload is None:
        return []
    if isinstance(payload, Mapping):
        if "events" in payload:
            events = payload.get("events")
            if events is None:
                return []
            if not isinstance(events, (list, tuple)):
                raise RiskValidationError("Payload 'events' must be a list.")
            return list(events)
        if "event_id" in payload or "event_type" in payload:
            return [payload]
        raise RiskValidationError(
            "Event payload is not recognized. Pass one event, a list of events, "
            "or a Module 5 report with an 'events' list."
        )
    if isinstance(payload, (list, tuple)):
        return list(payload)
    if hasattr(payload, "events"):
        events = getattr(payload, "events")
        if events is None:
            return []
        return list(events)
    if hasattr(payload, "event_id"):
        return [payload]
    raise RiskValidationError(
        f"Unsupported event input {type(payload).__name__}. Pass EventRecord objects "
        "or Module 5 event JSON."
    )


def load_events(source: Any) -> list[Any]:
    """Load events from a JSON path, a payload object or an EventRecord."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise RiskValidationError(
                f"Could not read event file {path}: {exc}"
            ) from exc
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RiskValidationError(
                f"Event file {path} is not valid JSON: {exc.msg}."
            ) from exc
        return _extract_events(payload)
    return _extract_events(source)


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RiskProcessingReport:
    """Result of scoring a batch of Module 5 events."""

    timestamp: str
    assessments: tuple[RiskAssessment, ...]
    status: str
    event_count: int
    duplicate_count: int
    latency_ms: float
    reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        parse_risk_timestamp(self.timestamp, "timestamp")
        object.__setattr__(self, "assessments", tuple(self.assessments))
        object.__setattr__(self, "reasons", tuple(str(item) for item in self.reasons))

    @property
    def assessment_count(self) -> int:
        return len(self.assessments)

    @property
    def insufficient_evidence_count(self) -> int:
        return sum(1 for item in self.assessments if item.insufficient_evidence)

    @property
    def category_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for item in self.assessments:
            key = item.risk_category.value
            counts[key] = counts.get(key, 0) + 1
        return counts

    @property
    def score_statistics(self) -> dict[str, float]:
        if not self.assessments:
            return {"min": 0.0, "max": 0.0, "average": 0.0}
        scores = [float(item.risk_score) for item in self.assessments]
        return {
            "min": min(scores),
            "max": max(scores),
            "average": round(sum(scores) / len(scores), 2),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "risk_assessment_report",
            "timestamp": self.timestamp,
            "status": self.status,
            "event_count": int(self.event_count),
            "assessment_count": self.assessment_count,
            "duplicate_count": int(self.duplicate_count),
            "insufficient_evidence_count": self.insufficient_evidence_count,
            "category_counts": self.category_counts,
            "score_statistics": self.score_statistics,
            "assessments": [item.to_dict() for item in self.assessments],
            "reasons": list(self.reasons),
            "latency_ms": round(float(self.latency_ms), 3),
        }


# --------------------------------------------------------------------------- #
# Processor
# --------------------------------------------------------------------------- #
class RiskProcessor:
    """High-level entry point: collect Module 5 events, score them, write a report."""

    def __init__(
        self,
        config: Optional[RiskScoringConfig] = None,
        engine: Optional[RiskEngine] = None,
    ) -> None:
        self.config = config or RiskScoringConfig.from_env()
        self.engine = engine or RiskEngine(self.config)

    @property
    def history(self):
        return self.engine.history

    def reset(self) -> None:
        self.engine.reset()

    def assess(self, event: Any, now: Optional[Any] = None) -> RiskAssessment:
        return self.engine.assess(event, now=now)

    def process_events(
        self, events: Iterable[Any], now: Optional[Any] = None
    ) -> RiskProcessingReport:
        started = time.perf_counter()
        event_list = list(events)
        before_duplicates = self.engine.duplicate_events
        unique: list[RiskAssessment] = []
        seen_event_ids: set[str] = set()

        for event in event_list:
            assessment = self.engine.assess(event, now=now)
            if assessment.event_id in seen_event_ids:
                continue
            seen_event_ids.add(assessment.event_id)
            unique.append(assessment)

        duplicates = self.engine.duplicate_events - before_duplicates
        latency_ms = (time.perf_counter() - started) * 1000.0
        if unique:
            status = "assessed"
            reasons: list[str] = []
            if duplicates:
                reasons.append("duplicate_event_ids_not_re_adjusted")
            if any(item.insufficient_evidence for item in unique):
                reasons.append("insufficient_evidence_flagged")
        else:
            status = "no_events"
            reasons = ["no_events_supplied"]

        if now is not None:
            moment = parse_risk_timestamp(now, "now")
        elif unique:
            moment = parse_risk_timestamp(unique[-1].assessment_timestamp)
        else:
            moment = utc_now()

        return RiskProcessingReport(
            timestamp=format_risk_timestamp(moment),
            assessments=tuple(unique),
            status=status,
            event_count=len(event_list),
            duplicate_count=duplicates,
            latency_ms=latency_ms,
            reasons=tuple(dict.fromkeys(reasons)),
        )

    def process_payload(
        self, payload: Any, now: Optional[Any] = None
    ) -> RiskProcessingReport:
        return self.process_events(_extract_events(payload), now=now)

    def process_event_report(
        self, source: Any, now: Optional[Any] = None
    ) -> RiskProcessingReport:
        """Process a Module 5 report path, report dict, EventRecord list or event."""
        return self.process_events(load_events(source), now=now)

    process_events_from_source = process_event_report

    def write_report(
        self, report: RiskProcessingReport, output_path: str | Path
    ) -> Path:
        return write_risk_json(output_path, report.to_dict())


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def _parse_weight_argument(value: str) -> tuple[str, float]:
    if "=" not in value:
        raise ValueError("--weight must look like EVENT=VALUE, for example NIGHT_TIME_PRESENCE=40.")
    name, raw_number = value.split("=", 1)
    name = name.strip().upper()
    if not name:
        raise ValueError("--weight needs an event type name before '='.")
    try:
        number = float(raw_number.strip())
    except ValueError as exc:
        raise ValueError(f"--weight value must be a number, got {raw_number!r}.") from exc
    return name, number


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Score EdgeVeil Module 5 events with explainable risk rules. "
            "Reads and writes metadata-only JSON; no image or video is opened."
        )
    )
    parser.add_argument(
        "--events",
        type=Path,
        required=True,
        help="Module 5 event report JSON, event list JSON or single event JSON.",
    )
    parser.add_argument("--output", type=Path, default=None, help="Risk report JSON path.")
    parser.add_argument("--now", default=None, help="Optional assessment time, ISO 8601 UTC.")
    parser.add_argument("--night-start", default=None, help="Night start HH:MM.")
    parser.add_argument("--night-end", default=None, help="Night end HH:MM.")
    parser.add_argument("--timezone", default=None, help="Timezone name or offset.")
    parser.add_argument("--night-adjustment", type=float, default=None, help="Night adjustment.")
    parser.add_argument("--sensor-adjustment", type=float, default=None, help="Sensor confirmation adjustment.")
    parser.add_argument("--repeated-adjustment", type=float, default=None, help="Repeated activity adjustment.")
    parser.add_argument("--repeated-window", type=float, default=None, help="Repeated activity window in seconds.")
    parser.add_argument("--away-mode", default=None, help="Home state: unknown, home or away.")
    parser.add_argument("--away-adjustment", type=float, default=None, help="Away-mode adjustment.")
    parser.add_argument("--package-delivered-adjustment", type=float, default=None, help="Package delivered adjustment.")
    parser.add_argument("--package-removed-adjustment", type=float, default=None, help="Package removed adjustment.")
    parser.add_argument("--max-score", type=int, default=None, help="Upper score bound, 1-100.")
    parser.add_argument("--low-max", type=int, default=None, help="LOW category upper bound.")
    parser.add_argument("--moderate-max", type=int, default=None, help="MODERATE category upper bound.")
    parser.add_argument("--high-max", type=int, default=None, help="HIGH category upper bound.")
    parser.add_argument("--duplicate-policy", default=None, help="return_existing or reassess_without_repeat.")
    parser.add_argument("--uncertainty-policy", default=None, help="flag_only, cap_score or reduce.")
    parser.add_argument("--uncertainty-cap", type=float, default=None, help="Score cap for cap_score.")
    parser.add_argument("--uncertainty-reduction", type=float, default=None, help="Reduction for reduce policy.")
    parser.add_argument("--min-confidence", type=float, default=None, help="Low-confidence threshold, 0 disables.")
    parser.add_argument(
        "--weight",
        action="append",
        default=None,
        metavar="EVENT=VALUE",
        help="Override one event base weight. Repeat for several events.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    try:
        base_config = RiskScoringConfig.from_env()
        overrides: dict[str, Any] = {}
        direct_fields = {
            "night_start": args.night_start,
            "night_end": args.night_end,
            "timezone": args.timezone,
            "night_adjustment": args.night_adjustment,
            "sensor_confirmation_adjustment": args.sensor_adjustment,
            "repeated_activity_adjustment": args.repeated_adjustment,
            "repeated_activity_window_seconds": args.repeated_window,
            "away_mode": args.away_mode,
            "away_mode_adjustment": args.away_adjustment,
            "package_delivered_adjustment": args.package_delivered_adjustment,
            "package_removed_adjustment": args.package_removed_adjustment,
            "max_score": args.max_score,
            "low_max_score": args.low_max,
            "moderate_max_score": args.moderate_max,
            "high_max_score": args.high_max,
            "duplicate_event_policy": args.duplicate_policy,
            "uncertainty_policy": args.uncertainty_policy,
            "uncertainty_score_cap": args.uncertainty_cap,
            "uncertainty_reduction": args.uncertainty_reduction,
            "low_confidence_threshold": args.min_confidence,
        }
        for field_name, value in direct_fields.items():
            if value is not None:
                overrides[field_name] = value
        if args.weight:
            weights = dict(base_config.event_base_weights)
            for item in args.weight:
                name, number = _parse_weight_argument(item)
                weights[name] = number
            overrides["event_base_weights"] = weights
        config = replace(base_config, **overrides) if overrides else base_config

        processor = RiskProcessor(config)
        report = processor.process_event_report(args.events, now=args.now)
        target = (
            args.output
            if args.output is not None
            else config.report_output_dir / f"{args.events.stem}_risk.json"
        )
        written = processor.write_report(report, target)
        print(
            f"Assessed: {report.assessment_count} unique assessment(s) from "
            f"{report.event_count} event(s); duplicates={report.duplicate_count}; "
            f"insufficient_evidence={report.insufficient_evidence_count}."
        )
        for item in report.assessments:
            print(
                f"  {item.event_id} {item.event_type}: score={item.risk_score} "
                f"category={item.risk_category.value} "
                f"adjustments={[(adj.factor_name, adj.adjustment_value) for adj in item.adjustments]}"
            )
        print(f"Risk report: {written}")
    except (RiskScoringError, ValueError) as exc:
        LOGGER.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
