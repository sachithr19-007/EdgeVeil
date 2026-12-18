"""Event classification engine for EdgeVeil Module 5.

``EventClassifier`` combines the rule engine, package state manager and person
activity manager. It consumes normalized ``ObjectObservation`` records plus
optional Module 4 sensor context and Module 2 privacy context.

Safety rules enforced here:

* Sensor fusion alone never creates an event.
* Stale or invalid sensor context is ignored and never adds evidence.
* Package-specific classes only enter the package state machine. Missing
  package evidence does not create package events.
* Events are deduplicated by a configurable window.
* Event records carry metadata only, plus an optional Module 2 masked preview path.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from typing import Any, Iterable, Optional, Sequence

from config import EventClassificationConfig
from event_classification.event_models import (
    ClassificationResult,
    EventCandidate,
    EventRecord,
    EventStatus,
    ObjectObservation,
    PACKAGE_STATUS_AVAILABLE,
    PACKAGE_STATUS_INSUFFICIENT,
    PACKAGE_STATUS_UNSUPPORTED,
    PrivacyContext,
    SensorContext,
)
from event_classification.event_rules import EventRuleEngine
from event_classification.event_utils import (
    EventValidationError,
    format_event_timestamp,
    parse_event_timestamp,
    utc_now,
)
from event_classification.package_state_manager import PackageStateManager
from event_classification.person_activity_manager import PersonActivityManager


class EventClassifier:
    """Stateful, deterministic rule-based event classifier."""

    def __init__(self, config: Optional[EventClassificationConfig] = None) -> None:
        self.config = config or EventClassificationConfig.from_env()
        self.rules = EventRuleEngine(self.config)
        self.packages = PackageStateManager(self.config, self.rules)
        self.people = PersonActivityManager(self.config, self.rules)
        self._last_emitted: dict[str, datetime] = {}
        self.processed_frames = 0
        self.events_emitted = 0
        self.duplicates_suppressed = 0

    # ------------------------------------------------------------------ #
    # State
    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        """Forget all presence state, deduplication history and counters."""
        self.packages.reset()
        self.people.reset()
        self._last_emitted.clear()
        self.processed_frames = 0
        self.events_emitted = 0
        self.duplicates_suppressed = 0

    # ------------------------------------------------------------------ #
    # Single frame
    # ------------------------------------------------------------------ #
    def classify_frame(
        self,
        observations: Sequence[ObjectObservation],
        timestamp: Optional[Any] = None,
        sensor_context: Optional[SensorContext] = None,
        privacy_context: Optional[PrivacyContext] = None,
    ) -> ClassificationResult:
        """Classify one frame of observations at one frame time."""
        obs_list = self._validate_observations(observations)

        if sensor_context is not None and not isinstance(sensor_context, SensorContext):
            raise EventValidationError(
                f"sensor_context must be a SensorContext or None, got "
                f"{type(sensor_context).__name__}."
            )
        if privacy_context is not None and not isinstance(privacy_context, PrivacyContext):
            raise EventValidationError(
                f"privacy_context must be a PrivacyContext or None, got "
                f"{type(privacy_context).__name__}."
            )

        moment = self._resolve_frame_time(timestamp, obs_list, sensor_context)

        # Ignore sensor context that is too old or too far in the future for
        # this frame, even if the caller marked it fresh.
        if sensor_context is not None and sensor_context.fresh:
            delta = abs((moment - sensor_context.timestamp).total_seconds())
            if delta > self.config.sensor_max_age_seconds:
                sensor_context = replace(
                    sensor_context,
                    fresh=False,
                    stale_reason="sensor_decision_outside_max_age",
                )

        support, reasons, sensor_status = self.rules.build_support(
            sensor_context, privacy_context
        )
        result_evidence: list[str] = []

        usable: list[ObjectObservation] = []
        for observation in obs_list:
            if observation.timestamp > moment:
                reasons.append("future_observation_ignored")
            else:
                usable.append(observation)

        person_class_names = self.config.person_class_names
        package_class_names = self.config.package_class_names
        person_observations = [
            obs for obs in usable if obs.object_class in person_class_names
        ]
        package_observations = [
            obs for obs in usable if obs.object_class in package_class_names
        ]
        valid_person = [
            obs for obs in usable if self.rules.is_person_observation(obs)
        ]
        valid_package = [
            obs for obs in usable if self.rules.is_package_observation(obs)
        ]
        low_confidence = [
            obs
            for obs in person_observations + package_observations
            if obs.is_fresh and obs.confidence < self.config.min_detection_confidence
        ]

        candidates: list[EventCandidate] = []
        candidates.extend(self.people.update(person_observations, moment, support))
        candidates.extend(self.packages.update(package_observations, moment, support))

        # People without tracking information: night presence is still valid,
        # but daytime visitor/loitering cannot be proven without a track ID.
        untracked_person = [obs for obs in valid_person if obs.track_id is None]
        if untracked_person:
            if self.rules.is_night(moment):
                candidates.append(
                    self.rules.night_presence_candidate(
                        moment, untracked_person, support, track_id=None
                    )
                )
            else:
                in_zone_untracked = [
                    obs
                    for obs in untracked_person
                    if self.rules.in_doorstep_zone(obs.bounding_box, obs.frame_size)
                ]
                if in_zone_untracked:
                    max_conf = max(obs.confidence for obs in in_zone_untracked)
                    candidates.append(
                        self.rules.unknown_activity_candidate(
                            timestamp=moment,
                            reason="person_without_tracking_id",
                            evidence=[
                                "Person detected in configured doorstep zone without a track ID.",
                                f"Person observations in zone: {len(in_zone_untracked)} "
                                f"(max confidence {max_conf:.2f}).",
                                "Visitor and loitering rules need a Module 3 track ID; "
                                "no person event is inferred from sensor data.",
                            ],
                            support=support,
                            metadata={
                                "person_observations": len(in_zone_untracked),
                                "max_detection_confidence": round(max_conf, 4),
                            },
                        )
                    )

        # Safe fallback for valid objects in the zone that are neither person nor
        # package-specific classes. Packages are never inferred from COCO classes.
        if not candidates:
            unclassified = [
                obs
                for obs in usable
                if obs.is_fresh
                and obs.confidence >= self.config.min_detection_confidence
                and obs.object_class not in person_class_names
                and obs.object_class not in package_class_names
                and self.rules.in_doorstep_zone(obs.bounding_box, obs.frame_size)
            ]
            if unclassified:
                classes = sorted({obs.object_class for obs in unclassified})
                track_ids = tuple(
                    sorted({obs.track_id for obs in unclassified if obs.track_id is not None})
                )
                candidates.append(
                    self.rules.unknown_activity_candidate(
                        timestamp=moment,
                        reason="unclassified_object",
                        evidence=[
                            "Object(s) in configured doorstep zone could not be classified: "
                            f"{', '.join(classes)}.",
                            "Only person detections and configured package-specific classes "
                            "can create person or package events.",
                        ],
                        support=support,
                        track_ids=track_ids,
                        metadata={
                            "object_classes": classes,
                            "observations_in_zone": len(unclassified),
                        },
                    )
                )

        package_status = self.rules.package_detection_status(
            usable, has_known_packages=self.packages.has_known_packages
        )
        if package_status == PACKAGE_STATUS_UNSUPPORTED:
            reasons.append("package_detection_unsupported")
            result_evidence.append(
                "No package-specific class names are configured; package events are unsupported."
            )
        elif package_status == PACKAGE_STATUS_INSUFFICIENT and usable:
            reasons.append("no_package_specific_evidence")
            result_evidence.append(
                "No package-specific detection class was present; non-package classes "
                "are not treated as packages."
            )

        averted_events = self._deduplicate_and_build(candidates, support, reasons)
        events = tuple(averted_events)

        status = self._frame_status(
            events,
            usable,
            valid_person,
            valid_package,
            low_confidence,
            sensor_context,
            sensor_status,
            reasons,
            result_evidence,
        )

        self.processed_frames += 1
        return ClassificationResult(
            timestamp=format_event_timestamp(moment),
            events=events,
            status=status,
            reasons=tuple(dict.fromkeys(reasons)),
            evidence=tuple(dict.fromkeys(result_evidence)),
            package_detection_status=package_status,
            sensor_context=sensor_status,
            privacy_status=support.privacy_status,
        )

    # ------------------------------------------------------------------ #
    # Batch helpers
    # ------------------------------------------------------------------ #
    def classify_frames(
        self,
        observations: Sequence[ObjectObservation],
        now: Optional[Any] = None,
        sensor_context: Optional[SensorContext] = None,
        privacy_context: Optional[PrivacyContext] = None,
    ) -> list[ClassificationResult]:
        """Classify a stream of observations, one frame per timestamp.

        Observations are grouped by their own timestamp and processed in order.
        When ``now`` is later than the last observation time, one empty frame is
        processed at ``now`` so absence timeouts and exits can close.
        """
        obs_list = self._validate_observations(observations)
        parsed_now = parse_event_timestamp(now) if now is not None else None

        if not obs_list:
            moment = parsed_now or (
                sensor_context.timestamp
                if isinstance(sensor_context, SensorContext)
                else utc_now()
            )
            return [self.classify_frame([], moment, sensor_context, privacy_context)]

        usable = [
            obs for obs in obs_list if parsed_now is None or obs.timestamp <= parsed_now
        ]
        results: list[ClassificationResult] = []
        if not usable:
            moment = parsed_now or max(obs.timestamp for obs in obs_list)
            result = self.classify_frame([], moment, sensor_context, privacy_context)
            reasons = tuple(result.reasons) + ("future_observation_ignored",)
            results.append(replace(result, reasons=tuple(dict.fromkeys(reasons))))
            return results

        groups: dict[datetime, list[ObjectObservation]] = {}
        for observation in usable:
            groups.setdefault(observation.timestamp, []).append(observation)

        for frame_time in sorted(groups):
            results.append(
                self.classify_frame(
                    groups[frame_time], frame_time, sensor_context, privacy_context
                )
            )

        last_time = max(groups)
        if parsed_now is not None and parsed_now > last_time:
            results.append(
                self.classify_frame([], parsed_now, sensor_context, privacy_context)
            )

        if len(usable) < len(obs_list):
            last = results[-1]
            reasons = tuple(last.reasons) + ("future_observation_ignored",)
            results[-1] = replace(last, reasons=tuple(dict.fromkeys(reasons)))
        return results

    def combine_results(
        self,
        results: Sequence[ClassificationResult],
        moment: Optional[datetime] = None,
        extra_reasons: Iterable[str] = (),
    ) -> ClassificationResult:
        """Combine frame results into one result without changing state."""
        result_list = list(results)
        extra = list(extra_reasons)
        if not result_list:
            if moment is None:
                moment = utc_now()
            return ClassificationResult(
                timestamp=format_event_timestamp(moment),
                events=(),
                status="no_events",
                reasons=tuple(extra) or ("no_object_evidence",),
                package_detection_status=self._default_package_status(),
            )

        events: list[EventRecord] = []
        reasons: list[str] = list(extra)
        evidence: list[str] = []
        for item in result_list:
            events.extend(item.events)
            reasons.extend(item.reasons)
            evidence.extend(item.evidence)

        if moment is None:
            moment = parse_event_timestamp(result_list[-1].timestamp)

        if events:
            status = "classified"
        elif any(item.status == "insufficient_evidence" for item in result_list):
            status = "insufficient_evidence"
        else:
            status = "no_events"

        if any(
            item.package_detection_status == PACKAGE_STATUS_AVAILABLE
            for item in result_list
        ):
            package_status = PACKAGE_STATUS_AVAILABLE
        elif any(
            item.package_detection_status == PACKAGE_STATUS_UNSUPPORTED
            for item in result_list
        ):
            package_status = PACKAGE_STATUS_UNSUPPORTED
        else:
            package_status = PACKAGE_STATUS_INSUFFICIENT

        sensor_priority = [
            "used",
            "ignored_stale",
            "no_usable_state",
            "no_activity",
            "not_supplied",
        ]
        found = {item.sensor_context for item in result_list}
        sensor_context = next(
            (name for name in sensor_priority if name in found), "not_supplied"
        )
        privacy_status = next(
            (item.privacy_status for item in reversed(result_list) if item.privacy_status),
            None,
        )
        return ClassificationResult(
            timestamp=format_event_timestamp(moment),
            events=tuple(events),
            status=status,
            reasons=tuple(dict.fromkeys(reasons)),
            evidence=tuple(dict.fromkeys(evidence)),
            package_detection_status=package_status,
            sensor_context=sensor_context,
            privacy_status=privacy_status,
        )

    def classify(
        self,
        observations: Sequence[ObjectObservation],
        now: Optional[Any] = None,
        sensor_context: Optional[SensorContext] = None,
        privacy_context: Optional[PrivacyContext] = None,
    ) -> ClassificationResult:
        """Classify a stream of observations and return one combined result."""
        parsed_now = parse_event_timestamp(now) if now is not None else None
        frames = self.classify_frames(
            observations, now=now, sensor_context=sensor_context, privacy_context=privacy_context
        )
        if parsed_now is not None:
            moment = parsed_now
        elif observations:
            moment = max(obs.timestamp for obs in observations)
        elif sensor_context is not None:
            moment = sensor_context.timestamp
        else:
            moment = utc_now()
        return self.combine_results(frames, moment)

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _validate_observations(
        observations: Sequence[ObjectObservation],
    ) -> list[ObjectObservation]:
        if observations is None:
            raise EventValidationError("observations must be a sequence, got None.")
        try:
            items = list(observations)
        except TypeError as exc:
            raise EventValidationError(
                f"observations must be a sequence, got {type(observations).__name__}."
            ) from exc
        for item in items:
            if not isinstance(item, ObjectObservation):
                raise EventValidationError(
                    "Every observation must be an ObjectObservation, got "
                    f"{type(item).__name__}. Use the adapters in event_processor.py."
                )
        return items

    @staticmethod
    def _resolve_frame_time(
        timestamp: Optional[Any],
        observations: Sequence[ObjectObservation],
        sensor_context: Optional[SensorContext],
    ) -> datetime:
        if timestamp is not None:
            return parse_event_timestamp(timestamp, "timestamp")
        if observations:
            return max(obs.timestamp for obs in observations)
        if sensor_context is not None:
            return sensor_context.timestamp
        return utc_now()

    def _deduplicate_and_build(
        self,
        candidates: Sequence[EventCandidate],
        support: Any,
        reasons: list[str],
    ) -> list[EventRecord]:
        window = float(self.config.event_dedup_window_seconds)
        records: list[EventRecord] = []
        for candidate in candidates:
            key = candidate.dedup_key
            last = self._last_emitted.get(key)
            if last is not None:
                delta = (candidate.end_timestamp - last).total_seconds()
                if 0.0 <= delta < window:
                    self.duplicates_suppressed += 1
                    reasons.append(f"duplicate_suppressed:{candidate.event_type.value}")
                    continue
            extra: dict[str, Any] = {}
            if support.sensor_supporting:
                extra["sensor_context_used"] = True
            if support.privacy_status:
                extra["privacy_status"] = support.privacy_status
            preview = support.masked_preview_path if support.privacy_verified else None
            record = EventRecord.from_candidate(
                candidate,
                zone_id=candidate.zone_id or self.config.doorstep_zone_id,
                masked_preview_path=preview,
                extra_metadata=extra,
            )
            self._last_emitted[key] = candidate.end_timestamp
            self.events_emitted += 1
            records.append(record)
        return records

    def _frame_status(
        self,
        events: tuple[EventRecord, ...],
        usable: Sequence[ObjectObservation],
        valid_person: Sequence[ObjectObservation],
        valid_package: Sequence[ObjectObservation],
        low_confidence: Sequence[ObjectObservation],
        sensor_context: Optional[SensorContext],
        sensor_status: str,
        reasons: list[str],
        evidence: list[str],
    ) -> str:
        if events:
            return "classified"

        if sensor_context is not None and sensor_status in {
            "used",
            "ignored_stale",
            "no_usable_state",
        }:
            if sensor_status == "used":
                reasons.append("sensor_data_alone_cannot_create_event")
                evidence.append(
                    "Sensor fusion alone cannot prove that a person or package exists."
                )
            else:
                reasons.append("sensor_context_not_usable_for_event")
            return "insufficient_evidence"

        if usable and not valid_person and not valid_package:
            if low_confidence:
                reasons.append("below_min_detection_confidence")
            else:
                reasons.append("no_qualifying_object_evidence")
            return "insufficient_evidence"

        if not usable:
            reasons.append("no_object_evidence")
            return "no_events"

        reasons.append("no_classifiable_activity")
        return "no_events"

    def _default_package_status(self) -> str:
        if not self.config.package_class_names:
            return PACKAGE_STATUS_UNSUPPORTED
        if self.packages.has_known_packages:
            return PACKAGE_STATUS_AVAILABLE
        return PACKAGE_STATUS_INSUFFICIENT
