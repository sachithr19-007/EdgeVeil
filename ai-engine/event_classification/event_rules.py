"""Deterministic, explainable rules for EdgeVeil Module 5.

Every rule reads only configuration and normalized inputs (observations, sensor
context, privacy context). Each rule returns an ``EventCandidate`` whose
``evidence`` lines explain why the event was classified.

Confidence is a documented rule-based score, not a calibrated probability:

    base rule score
    + 0.10 when a specific track ID supports the event (where a track is needed)
    + 0.10 when fresh supporting sensor context is active (PIR or mmWave)
    + 0.05 when Module 2 privacy status is verified
    capped at 0.95.

Sensor context never creates an event by itself. Non-person and non-package
classes are never renamed or treated as packages.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterable, Optional, Sequence

from config import EventClassificationConfig
from event_classification.event_models import (
    EventCandidate,
    EventStatus,
    EventType,
    ObjectObservation,
    PACKAGE_STATUS_AVAILABLE,
    PACKAGE_STATUS_INSUFFICIENT,
    PACKAGE_STATUS_UNSUPPORTED,
    PrivacyContext,
    SensorContext,
    SupportingContext,
)
from event_classification.event_utils import (
    EventValidationError,
    box_center,
    describe_night_window,
    ensure_aware,
    format_event_timestamp,
    local_clock_time,
    night_window_contains,
)

# Documented confidence weights. Tests assert these values.
CONF_NIGHT_BASE = 0.60
CONF_TRACK_BONUS = 0.10
CONF_SENSOR_BONUS = 0.10
CONF_PRIVACY_BONUS = 0.05
CONF_LOITER_BASE = 0.70
CONF_VISITOR_BASE = 0.55
CONF_PACKAGE_DELIVERED_BASE = 0.65
CONF_PACKAGE_CONFIRM_BONUS = 0.15
CONF_PACKAGE_REMOVED_BASE = 0.65
CONF_PACKAGE_DISAPPEAR_BONUS = 0.15
CONF_UNKNOWN_BASE = 0.20
MAX_RULE_CONFIDENCE = 0.95


@dataclass(frozen=True)
class DoorstepZone:
    """Doorstep rectangle. Normalized coordinates are fractions of the frame."""

    zone_id: str
    x1: float
    y1: float
    x2: float
    y2: float
    normalized: bool = True

    def contains_box(
        self,
        bounding_box: Sequence[float],
        frame_size: Optional[tuple[int, int]] = None,
    ) -> bool:
        """True when the box centre is inside the zone.

        A normalized zone needs ``frame_size``. Without a frame size the box
        cannot be placed in the zone, so the result is False (no event).
        """
        cx, cy = box_center(bounding_box)
        if self.normalized:
            if frame_size is None:
                return False
            width, height = int(frame_size[0]), int(frame_size[1])
            if width <= 0 or height <= 0:
                return False
            cx /= width
            cy /= height
        return self.x1 <= cx <= self.x2 and self.y1 <= cy <= self.y2

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone_id": self.zone_id,
            "x1": self.x1,
            "y1": self.y1,
            "x2": self.x2,
            "y2": self.y2,
            "normalized": self.normalized,
        }


class EventRuleEngine:
    """Rule predicates and candidate builders for Module 5."""

    def __init__(self, config: EventClassificationConfig) -> None:
        self.config = config
        x1, y1, x2, y2 = config.doorstep_zone
        self.zone = DoorstepZone(
            zone_id=config.doorstep_zone_id,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            normalized=config.doorstep_zone_normalized,
        )

    # ------------------------------------------------------------------ #
    # Predicates
    # ------------------------------------------------------------------ #
    @property
    def night_window_text(self) -> str:
        return describe_night_window(
            self.config.night_start, self.config.night_end, self.config.timezone
        )

    def is_night(self, moment: datetime) -> bool:
        return night_window_contains(
            ensure_aware(moment),
            self.config.night_start,
            self.config.night_end,
            self.config.timezone,
        )

    def local_time_text(self, moment: datetime) -> str:
        return local_clock_time(moment, self.config.timezone).strftime("%H:%M:%S")

    def in_doorstep_zone(
        self,
        bounding_box: Sequence[float],
        frame_size: Optional[tuple[int, int]] = None,
    ) -> bool:
        return self.zone.contains_box(bounding_box, frame_size)

    def is_person_observation(self, observation: ObjectObservation) -> bool:
        return (
            observation.is_fresh
            and observation.object_class in self.config.person_class_names
            and observation.confidence >= self.config.min_detection_confidence
        )

    def is_package_observation(self, observation: ObjectObservation) -> bool:
        return (
            observation.is_fresh
            and observation.object_class in self.config.package_class_names
            and observation.confidence >= self.config.min_detection_confidence
        )

    def package_detection_status(
        self,
        observations: Sequence[ObjectObservation],
        has_known_packages: bool = False,
    ) -> str:
        """Package evidence availability for this frame or batch."""
        if not self.config.package_class_names:
            return PACKAGE_STATUS_UNSUPPORTED
        if has_known_packages:
            return PACKAGE_STATUS_AVAILABLE
        for observation in observations:
            if (
                observation.object_class in self.config.package_class_names
                and observation.confidence >= self.config.min_detection_confidence
            ):
                return PACKAGE_STATUS_AVAILABLE
        return PACKAGE_STATUS_INSUFFICIENT

    # ------------------------------------------------------------------ #
    # Supporting context (never proves an object exists)
    # ------------------------------------------------------------------ #
    def build_support(
        self,
        sensor_context: Optional[SensorContext],
        privacy_context: Optional[PrivacyContext],
    ) -> tuple[SupportingContext, list[str], str]:
        """Return ``(support, reasons, sensor_status)`` for the classifier."""
        reasons: list[str] = []
        sensor_status = "not_supplied"
        sensor_supporting = False
        sensor_evidence: Optional[str] = None
        sensor_mode: Optional[str] = None
        sensor_reason: Optional[str] = None

        if sensor_context is not None:
            if not isinstance(sensor_context, SensorContext):
                raise EventValidationError(
                    "sensor_context must be a SensorContext or None, got "
                    f"{type(sensor_context).__name__}."
                )
            sensor_mode = sensor_context.mode or None
            sensor_reason = sensor_context.reason or None
            if not sensor_context.fresh:
                sensor_status = "ignored_stale"
                reasons.append(
                    f"sensor_context_ignored:{sensor_context.stale_reason or 'stale_or_invalid'}"
                )
            elif not sensor_context.usable:
                sensor_status = "no_usable_state"
                reasons.append("sensor_context_no_usable_state")
            elif not sensor_context.any_active:
                sensor_status = "no_activity"
            else:
                sensor_status = "used"
                sensor_supporting = True
                sensor_evidence = (
                    "Supporting sensor context: "
                    f"PIR {sensor_context.pir_state}, mmWave {sensor_context.mmwave_state}"
                    f" (mode {sensor_context.mode or 'unknown'}, "
                    f"reason {sensor_context.reason or 'unknown'})."
                )

        privacy_status: Optional[str] = None
        privacy_verified = False
        preview_path: Optional[str] = None
        if privacy_context is not None:
            if not isinstance(privacy_context, PrivacyContext):
                raise EventValidationError(
                    "privacy_context must be a PrivacyContext or None, got "
                    f"{type(privacy_context).__name__}."
                )
            privacy_status = privacy_context.privacy_status
            if privacy_context.verified:
                privacy_verified = True
                preview_path = privacy_context.masked_preview_path
            else:
                reasons.append(f"privacy_not_verified:{privacy_context.privacy_status}")

        support = SupportingContext(
            sensor_supporting=sensor_supporting,
            sensor_evidence=sensor_evidence,
            sensor_mode=sensor_mode,
            sensor_reason=sensor_reason,
            privacy_verified=privacy_verified,
            masked_preview_path=preview_path,
            privacy_status=privacy_status,
        )
        return support, reasons, sensor_status

    def adjust(
        self,
        base_confidence: float,
        evidence: Sequence[str],
        source_modules: Sequence[str],
        support: SupportingContext,
        track_bonus: float = 0.0,
    ) -> tuple[float, tuple[str, ...], tuple[str, ...]]:
        """Apply documented bonuses and add supporting evidence lines."""
        confidence = float(base_confidence) + float(track_bonus)
        lines = [str(item) for item in evidence]
        modules = list(source_modules)

        if support.sensor_supporting and support.sensor_evidence:
            confidence += CONF_SENSOR_BONUS
            lines.append(support.sensor_evidence)
            if "sensor_fusion" not in modules:
                modules.append("sensor_fusion")
        if support.privacy_verified:
            confidence += CONF_PRIVACY_BONUS
            lines.append("Privacy status verified by Module 2; only masked output is referenced.")
            if "privacy" not in modules:
                modules.append("privacy")

        confidence = min(MAX_RULE_CONFIDENCE, round(confidence, 4))
        return confidence, tuple(lines), tuple(modules)

    # ------------------------------------------------------------------ #
    # Person rules
    # ------------------------------------------------------------------ #
    def night_presence_candidate(
        self,
        timestamp: datetime,
        person_observations: Sequence[ObjectObservation],
        support: SupportingContext,
        track_id: Optional[int] = None,
    ) -> EventCandidate:
        if not person_observations:
            raise EventValidationError("night_presence_candidate needs person observations.")
        moment = ensure_aware(timestamp)
        max_confidence = max(obs.confidence for obs in person_observations)
        in_zone = any(
            self.in_doorstep_zone(obs.bounding_box, obs.frame_size)
            for obs in person_observations
        )
        evidence = [
            f"Person detected (class '{self.config.person_class_names[0]}', "
            f"confidence {max_confidence:.2f})."
        ]
        if track_id is not None:
            evidence.append(f"Track ID: {track_id}.")
        evidence.append(
            f"Timestamp {format_event_timestamp(moment)} falls within configured night hours "
            f"({self.night_window_text}); local time {self.local_time_text(moment)}."
        )
        modules = ["detection"] + (["tracking"] if track_id is not None else [])
        confidence, lines, module_list = self.adjust(
            CONF_NIGHT_BASE,
            evidence,
            modules,
            support,
            track_bonus=CONF_TRACK_BONUS if track_id is not None else 0.0,
        )
        metadata = {
            "event_rule": "night_time_presence",
            "timezone": self.config.timezone,
            "local_time": self.local_time_text(moment),
            "night_start": self.config.night_start,
            "night_end": self.config.night_end,
            "in_doorstep_zone": bool(in_zone),
            "person_observations": len(person_observations),
            "max_detection_confidence": round(max_confidence, 4),
        }
        return EventCandidate(
            event_type=EventType.NIGHT_TIME_PRESENCE,
            start_timestamp=moment,
            end_timestamp=moment,
            confidence=confidence,
            evidence=lines,
            track_ids=(track_id,) if track_id is not None else (),
            source_modules=module_list,
            zone_id=self.config.doorstep_zone_id if in_zone else "scene",
            identity=f"night:{track_id}" if track_id is not None else "night:untracked",
            status=EventStatus.CONFIRMED,
            metadata=metadata,
        )

    def loitering_candidate(
        self,
        track_id: int,
        entry_timestamp: datetime,
        now: datetime,
        dwell_seconds: float,
        observations_in_zone: int,
        support: SupportingContext,
    ) -> EventCandidate:
        entry = ensure_aware(entry_timestamp)
        moment = ensure_aware(now)
        evidence = [
            "Person entered configured doorstep zone.",
            f"Track ID: {track_id}.",
            f"Continuous observed dwell {dwell_seconds:.1f} s reached the configured "
            f"threshold {self.config.loitering_threshold_seconds:.1f} s.",
            f"Observations in zone: {observations_in_zone}.",
        ]
        confidence, lines, modules = self.adjust(
            CONF_LOITER_BASE,
            evidence,
            ["detection", "tracking"],
            support,
            track_bonus=CONF_TRACK_BONUS,
        )
        metadata = {
            "event_rule": "doorstep_loitering",
            "entry_timestamp": format_event_timestamp(entry),
            "dwell_seconds": round(float(dwell_seconds), 3),
            "threshold_seconds": float(self.config.loitering_threshold_seconds),
            "observations_in_zone": int(observations_in_zone),
            "zone": self.zone.to_dict(),
        }
        return EventCandidate(
            event_type=EventType.DOORSTEP_LOITERING,
            start_timestamp=entry,
            end_timestamp=moment,
            confidence=confidence,
            evidence=lines,
            track_ids=(int(track_id),),
            source_modules=modules,
            zone_id=self.config.doorstep_zone_id,
            identity=f"loiter:{track_id}",
            status=EventStatus.CONFIRMED,
            metadata=metadata,
        )

    def normal_visitor_candidate(
        self,
        track_id: int,
        entry_timestamp: datetime,
        exit_timestamp: datetime,
        dwell_seconds: float,
        observations_in_zone: int,
        max_confidence: float,
        support: SupportingContext,
    ) -> Optional[EventCandidate]:
        """Return a NORMAL_VISITOR event, or None below the visitor dwell threshold."""
        if dwell_seconds < self.config.visitor_dwell_threshold_seconds:
            return None
        entry = ensure_aware(entry_timestamp)
        exit_time = ensure_aware(exit_timestamp)
        if exit_time < entry:
            exit_time = entry
        evidence = [
            "Person entered and left configured doorstep zone.",
            f"Track ID: {track_id}.",
            f"Observed dwell {dwell_seconds:.1f} s stayed below the loitering threshold "
            f"{self.config.loitering_threshold_seconds:.1f} s.",
            f"Dwell met the configured visitor threshold "
            f"{self.config.visitor_dwell_threshold_seconds:.1f} s.",
        ]
        confidence, lines, modules = self.adjust(
            CONF_VISITOR_BASE,
            evidence,
            ["detection", "tracking"],
            support,
            track_bonus=CONF_TRACK_BONUS,
        )
        metadata = {
            "event_rule": "normal_visitor",
            "entry_timestamp": format_event_timestamp(entry),
            "exit_timestamp": format_event_timestamp(exit_time),
            "dwell_seconds": round(float(dwell_seconds), 3),
            "visitor_dwell_threshold_seconds": float(
                self.config.visitor_dwell_threshold_seconds
            ),
            "loitering_threshold_seconds": float(self.config.loitering_threshold_seconds),
            "observations_in_zone": int(observations_in_zone),
            "max_detection_confidence": round(float(max_confidence), 4),
        }
        return EventCandidate(
            event_type=EventType.NORMAL_VISITOR,
            start_timestamp=entry,
            end_timestamp=exit_time,
            confidence=confidence,
            evidence=lines,
            track_ids=(int(track_id),),
            source_modules=modules,
            zone_id=self.config.doorstep_zone_id,
            identity=f"visitor:{track_id}",
            status=EventStatus.CONFIRMED,
            metadata=metadata,
        )

    # ------------------------------------------------------------------ #
    # Package rules
    # ------------------------------------------------------------------ #
    def package_delivered_candidate(
        self,
        package_key: str,
        package_class: str,
        track_id: Optional[int],
        first_seen: datetime,
        now: datetime,
        observations_in_zone: int,
        max_confidence: float,
        support: SupportingContext,
    ) -> EventCandidate:
        first = ensure_aware(first_seen)
        moment = ensure_aware(now)
        stayed = (moment - first).total_seconds()
        evidence = [
            f"Package-specific detection (class '{package_class}') observed in configured "
            f"doorstep zone '{self.config.doorstep_zone_id}'.",
            f"Package stayed in the zone for {stayed:.1f} s; confirmation threshold is "
            f"{self.config.package_confirmation_seconds:.1f} s.",
            f"Package observations in zone: {observations_in_zone}.",
        ]
        if track_id is not None:
            evidence.append(f"Track ID: {track_id}.")
        confidence, lines, modules = self.adjust(
            CONF_PACKAGE_DELIVERED_BASE + CONF_PACKAGE_CONFIRM_BONUS,
            evidence,
            ["detection"] + (["tracking"] if track_id is not None else []),
            support,
            track_bonus=CONF_TRACK_BONUS if track_id is not None else 0.0,
        )
        metadata = {
            "event_rule": "package_delivered",
            "package_key": package_key,
            "package_class": package_class,
            "track_id": track_id,
            "zone_id": self.config.doorstep_zone_id,
            "first_seen_timestamp": format_event_timestamp(first),
            "observation_seconds": round(float(stayed), 3),
            "confirmation_threshold_seconds": float(self.config.package_confirmation_seconds),
            "observations_in_zone": int(observations_in_zone),
            "max_detection_confidence": round(float(max_confidence), 4),
        }
        return EventCandidate(
            event_type=EventType.PACKAGE_DELIVERED,
            start_timestamp=first,
            end_timestamp=moment,
            confidence=confidence,
            evidence=lines,
            track_ids=(track_id,) if track_id is not None else (),
            source_modules=modules,
            zone_id=self.config.doorstep_zone_id,
            identity=f"package:{package_key}:delivered",
            status=EventStatus.CONFIRMED,
            metadata=metadata,
        )

    def package_removed_candidate(
        self,
        package_key: str,
        package_class: str,
        track_id: Optional[int],
        last_seen_in_zone: datetime,
        now: datetime,
        absence_seconds: float,
        confirmed_at: Optional[datetime],
        support: SupportingContext,
    ) -> EventCandidate:
        last = ensure_aware(last_seen_in_zone)
        moment = ensure_aware(now)
        evidence = [
            "Previously confirmed package was detected in the configured doorstep zone.",
            f"Package '{package_class}' is no longer present in configured zone "
            f"'{self.config.doorstep_zone_id}'.",
            f"Disappearance timeout exceeded: {absence_seconds:.1f} s >= "
            f"{self.config.package_disappearance_timeout_seconds:.1f} s.",
        ]
        if track_id is not None:
            evidence.append(f"Track ID: {track_id}.")
        confidence, lines, modules = self.adjust(
            CONF_PACKAGE_REMOVED_BASE + CONF_PACKAGE_DISAPPEAR_BONUS,
            evidence,
            ["detection"] + (["tracking"] if track_id is not None else []),
            support,
            track_bonus=CONF_TRACK_BONUS if track_id is not None else 0.0,
        )
        metadata = {
            "event_rule": "package_removed",
            "package_key": package_key,
            "package_class": package_class,
            "track_id": track_id,
            "zone_id": self.config.doorstep_zone_id,
            "last_seen_in_zone": format_event_timestamp(last),
            "confirmed_at": (
                format_event_timestamp(ensure_aware(confirmed_at)) if confirmed_at else None
            ),
            "absence_seconds": round(float(absence_seconds), 3),
            "disappearance_timeout_seconds": float(
                self.config.package_disappearance_timeout_seconds
            ),
        }
        return EventCandidate(
            event_type=EventType.PACKAGE_REMOVED,
            start_timestamp=last,
            end_timestamp=moment,
            confidence=confidence,
            evidence=lines,
            track_ids=(track_id,) if track_id is not None else (),
            source_modules=modules,
            zone_id=self.config.doorstep_zone_id,
            identity=f"package:{package_key}:removed",
            status=EventStatus.CONFIRMED,
            metadata=metadata,
        )

    # ------------------------------------------------------------------ #
    # Safe fallback
    # ------------------------------------------------------------------ #
    def unknown_activity_candidate(
        self,
        timestamp: datetime,
        reason: str,
        evidence: Sequence[str],
        support: SupportingContext,
        track_ids: Sequence[int] = (),
        metadata: Optional[dict[str, Any]] = None,
    ) -> EventCandidate:
        moment = ensure_aware(timestamp)
        lines = [str(item) for item in evidence]
        if not lines:
            lines = [f"Evidence could not establish a specific event type ({reason})."]
        payload: dict[str, Any] = {"event_rule": "unknown_activity", "reason": reason}
        if metadata:
            payload.update(metadata)
        modules = ["detection"] + (["tracking"] if track_ids else [])
        return EventCandidate(
            event_type=EventType.UNKNOWN_ACTIVITY,
            start_timestamp=moment,
            end_timestamp=moment,
            confidence=CONF_UNKNOWN_BASE,
            evidence=lines,
            track_ids=tuple(int(item) for item in track_ids),
            source_modules=tuple(modules),
            zone_id=self.config.doorstep_zone_id,
            identity=f"unknown:{reason}",
            status=EventStatus.UNKNOWN,
            metadata=payload,
        )
