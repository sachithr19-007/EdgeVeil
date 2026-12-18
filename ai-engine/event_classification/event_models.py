"""Data records for EdgeVeil Module 5 event classification.

Everything here is metadata: classes, boxes, track IDs, timestamps, rule scores
and evidence lines. No record holds a camera frame or a pixel array. If a visual
preview is referenced, it is a Module 2 masked output path only.

``confidence`` on an event is a documented rule-based score in the range 0.0 to
1.0. It is not a statistically calibrated probability. Risk scoring is separate
and belongs to a later module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Iterable, Mapping, Optional, Sequence

from event_classification.event_utils import (
    EventValidationError,
    assert_metadata_only,
    ensure_aware,
    format_event_timestamp,
    make_event_id,
    normalize_class_name,
    parse_event_timestamp,
    valid_box,
)


# --------------------------------------------------------------------------- #
# Enumerations
# --------------------------------------------------------------------------- #
class EventType(str, Enum):
    """Event types Module 5 can classify."""

    PACKAGE_DELIVERED = "PACKAGE_DELIVERED"
    PACKAGE_REMOVED = "PACKAGE_REMOVED"
    NIGHT_TIME_PRESENCE = "NIGHT_TIME_PRESENCE"
    DOORSTEP_LOITERING = "DOORSTEP_LOITERING"
    NORMAL_VISITOR = "NORMAL_VISITOR"
    UNKNOWN_ACTIVITY = "UNKNOWN_ACTIVITY"

    @classmethod
    def from_value(cls, value: Any) -> "EventType":
        if isinstance(value, cls):
            return value
        text = str(value).strip()
        try:
            return cls(text.upper())
        except ValueError:
            known = ", ".join(item.value for item in cls)
            raise EventValidationError(
                f"Unknown event type {value!r}. Use one of: {known}."
            ) from None


class EventStatus(str, Enum):
    """Status of one classification outcome or event record.

    ``confirmed`` - the rule found the required evidence.
    ``unknown`` - safe fallback, evidence exists but no event type fits.
    ``insufficient_evidence`` - not enough evidence for an event type.
    ``unsupported`` - the needed detector class is not configured.
    """

    CONFIRMED = "confirmed"
    UNKNOWN = "unknown"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    UNSUPPORTED = "unsupported"

    @classmethod
    def from_value(cls, value: Any) -> "EventStatus":
        if isinstance(value, cls):
            return value
        text = str(value).strip().lower()
        try:
            return cls(text)
        except ValueError:
            known = ", ".join(item.value for item in cls)
            raise EventValidationError(
                f"Unknown event status {value!r}. Use one of: {known}."
            ) from None


PACKAGE_STATUS_AVAILABLE = "available"
PACKAGE_STATUS_INSUFFICIENT = "insufficient_evidence"
PACKAGE_STATUS_UNSUPPORTED = "unsupported"
PACKAGE_STATUSES = frozenset(
    {PACKAGE_STATUS_AVAILABLE, PACKAGE_STATUS_INSUFFICIENT, PACKAGE_STATUS_UNSUPPORTED}
)


# --------------------------------------------------------------------------- #
# Input observations
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class ObjectObservation:
    """One normalized detection or track observation for the classifier.

    Adapters in ``event_processor.py`` build these from Module 1 detections and
    Module 3 track rows, so the rules never read internal module classes.

    Attributes:
        object_class: Detector class name, for example ``person`` or ``package``.
        timestamp: Timezone-aware observation time. Naive values are UTC.
        bounding_box: ``(x1, y1, x2, y2)`` in pixels.
        confidence: Detector or tracker confidence, 0.0 - 1.0.
        track_id: Module 3 track ID, or None when tracking information is missing.
        frame_number: Optional frame index.
        frame_size: Optional ``(width, height)`` of the frame, needed for a
            normalized doorstep zone.
        status: ``observed`` for a fresh detection. Module 3 statuses
            ``tentative`` and ``confirmed`` count as fresh. ``lost`` and
            ``expired`` do not count as fresh observations.
    """

    object_class: str
    timestamp: datetime
    bounding_box: tuple[float, float, float, float]
    confidence: float = 1.0
    track_id: Optional[int] = None
    frame_number: Optional[int] = None
    frame_size: Optional[tuple[int, int]] = None
    status: str = "observed"

    def __post_init__(self) -> None:
        object.__setattr__(self, "object_class", normalize_class_name(self.object_class))
        object.__setattr__(self, "timestamp", ensure_aware(self.timestamp))

        if not valid_box(self.bounding_box):
            raise EventValidationError(
                f"bounding_box must be (x1, y1, x2, y2) with x2 > x1 and y2 > y1, "
                f"got {self.bounding_box!r}."
            )
        box = tuple(float(value) for value in self.bounding_box)  # type: ignore[arg-type]
        object.__setattr__(self, "bounding_box", box)

        confidence = float(self.confidence)
        if not 0.0 <= confidence <= 1.0:
            raise EventValidationError(
                f"confidence must be in [0, 1], got {self.confidence!r}."
            )
        object.__setattr__(self, "confidence", confidence)

        if self.track_id is not None:
            if isinstance(self.track_id, bool) or not isinstance(self.track_id, int):
                raise EventValidationError(
                    f"track_id must be a positive integer or None, got {self.track_id!r}."
                )
            if self.track_id <= 0:
                raise EventValidationError(
                    f"track_id must be a positive integer, got {self.track_id}."
                )
        if self.frame_number is not None:
            if isinstance(self.frame_number, bool) or not isinstance(self.frame_number, int):
                raise EventValidationError(
                    f"frame_number must be an integer or None, got {self.frame_number!r}."
                )
            if self.frame_number < 0:
                raise EventValidationError(
                    f"frame_number must be 0 or more, got {self.frame_number}."
                )
        if self.frame_size is not None:
            if (
                not isinstance(self.frame_size, (tuple, list))
                or len(self.frame_size) != 2
            ):
                raise EventValidationError(
                    f"frame_size must be (width, height), got {self.frame_size!r}."
                )
            width, height = int(self.frame_size[0]), int(self.frame_size[1])
            if width <= 0 or height <= 0:
                raise EventValidationError(
                    f"frame_size values must be positive, got {self.frame_size!r}."
                )
            object.__setattr__(self, "frame_size", (width, height))
        status = str(self.status).strip().lower()
        if not status:
            raise EventValidationError("status must not be empty.")
        object.__setattr__(self, "status", status)

    @property
    def is_fresh(self) -> bool:
        """True for a fresh detection. Lost and expired track rows are not fresh."""
        return self.status not in {"lost", "expired"}

    @property
    def is_expired(self) -> bool:
        return self.status == "expired"

    def to_dict(self) -> dict[str, Any]:
        return {
            "object_class": self.object_class,
            "timestamp": format_event_timestamp(self.timestamp),
            "bounding_box": {
                "x1": self.bounding_box[0],
                "y1": self.bounding_box[1],
                "x2": self.bounding_box[2],
                "y2": self.bounding_box[3],
            },
            "confidence": round(self.confidence, 4),
            "track_id": self.track_id,
            "frame_number": self.frame_number,
            "frame_size": list(self.frame_size) if self.frame_size else None,
            "status": self.status,
        }

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any],
        default_timestamp: Optional[Any] = None,
        frame_size: Optional[tuple[int, int]] = None,
        default_track_id: Optional[int] = None,
    ) -> "ObjectObservation":
        """Build an observation from a Module 1 or Module 3 style dictionary."""
        if not isinstance(payload, Mapping):
            raise EventValidationError(
                f"Expected an observation mapping, got {type(payload).__name__}."
            )
        object_class = payload.get("object_class", payload.get("class", payload.get("label")))
        if object_class is None:
            raise EventValidationError("Observation is missing 'object_class'.")

        raw_timestamp = payload.get("timestamp", default_timestamp)
        if raw_timestamp is None:
            raise EventValidationError("Observation is missing 'timestamp'.")
        timestamp = parse_event_timestamp(raw_timestamp, "timestamp")

        raw_box = payload.get("bounding_box", payload.get("box"))
        if isinstance(raw_box, Mapping):
            try:
                box = (
                    float(raw_box["x1"]),
                    float(raw_box["y1"]),
                    float(raw_box["x2"]),
                    float(raw_box["y2"]),
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise EventValidationError(
                    f"Observation bounding_box is not valid: {raw_box!r}."
                ) from exc
        elif isinstance(raw_box, (tuple, list)) and len(raw_box) == 4:
            box = tuple(float(value) for value in raw_box)  # type: ignore[assignment]
        else:
            raise EventValidationError(
                f"Observation is missing a valid 'bounding_box', got {raw_box!r}."
            )

        raw_frame_size = payload.get("frame_size", frame_size)
        parsed_frame_size: Optional[tuple[int, int]] = None
        if raw_frame_size is not None:
            if not isinstance(raw_frame_size, (tuple, list)) or len(raw_frame_size) != 2:
                raise EventValidationError(
                    f"frame_size must be (width, height), got {raw_frame_size!r}."
                )
            parsed_frame_size = (int(raw_frame_size[0]), int(raw_frame_size[1]))

        track_id = payload.get("track_id", default_track_id)
        status = payload.get("track_status", payload.get("status", "observed"))
        return cls(
            object_class=str(object_class),
            timestamp=timestamp,
            bounding_box=box,  # type: ignore[arg-type]
            confidence=float(payload.get("confidence", 1.0)),
            track_id=None if track_id is None else int(track_id),
            frame_number=(
                None
                if payload.get("frame_number") is None
                else int(payload["frame_number"])
            ),
            frame_size=parsed_frame_size,
            status=str(status),
        )


# --------------------------------------------------------------------------- #
# Supporting context from Modules 2 and 4
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class SensorContext:
    """Normalized Module 4 fusion decision used as supporting context only.

    Sensor activity never proves that a person or package exists. A stale,
    disconnected, timed-out or invalid decision has ``fresh=False`` and is
    ignored by the classifier.
    """

    timestamp: datetime
    pir_state: str = "unknown"
    mmwave_state: str = "unknown"
    wake_camera: bool = False
    action: str = ""
    mode: str = ""
    reason: str = ""
    agreement: Optional[bool] = None
    confidence: float = 0.0
    holding: bool = False
    fresh: bool = True
    stale_reason: Optional[str] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", ensure_aware(self.timestamp))
        for name in ("pir_state", "mmwave_state"):
            value = str(getattr(self, name)).strip().lower()
            if value not in {"active", "inactive", "unknown"}:
                raise EventValidationError(
                    f"{name} must be active, inactive or unknown, got {value!r}."
                )
            object.__setattr__(self, name, value)
        confidence = float(self.confidence)
        if not 0.0 <= confidence <= 1.0:
            raise EventValidationError(
                f"confidence must be in [0, 1], got {self.confidence!r}."
            )
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "fresh", bool(self.fresh))

    @property
    def any_active(self) -> bool:
        return self.pir_state == "active" or self.mmwave_state == "active"

    @property
    def usable(self) -> bool:
        """True when the decision is fresh and has at least one known state."""
        return self.fresh and (
            self.pir_state != "unknown" or self.mmwave_state != "unknown"
        )

    @property
    def supporting(self) -> bool:
        """True when the decision is usable and at least one sensor is active."""
        return self.usable and self.any_active

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": format_event_timestamp(self.timestamp),
            "pir_state": self.pir_state,
            "mmwave_state": self.mmwave_state,
            "wake_camera": self.wake_camera,
            "action": self.action,
            "mode": self.mode,
            "reason": self.reason,
            "agreement": self.agreement,
            "confidence": round(self.confidence, 4),
            "holding": self.holding,
            "fresh": self.fresh,
            "stale_reason": self.stale_reason,
        }


@dataclass(frozen=True, slots=True)
class PrivacyContext:
    """Privacy status from Module 2. Holds only a masked preview path, never a raw path."""

    privacy_status: str = "unknown"
    masked_preview_path: Optional[str] = None
    faces_detected: int = 0

    def __post_init__(self) -> None:
        status = str(self.privacy_status).strip().lower()
        if not status:
            raise EventValidationError("privacy_status must not be empty.")
        object.__setattr__(self, "privacy_status", status)
        if self.faces_detected < 0:
            raise EventValidationError(
                f"faces_detected must be 0 or more, got {self.faces_detected}."
            )
        path = self.masked_preview_path
        if path is not None:
            if not isinstance(path, str) or not path.strip():
                raise EventValidationError(
                    "masked_preview_path must be a non-empty string or None."
                )
            object.__setattr__(self, "masked_preview_path", path.strip())

    @property
    def verified(self) -> bool:
        return self.privacy_status == "verified"

    def to_dict(self) -> dict[str, Any]:
        return {
            "privacy_status": self.privacy_status,
            "masked_preview_path": self.masked_preview_path,
            "faces_detected": int(self.faces_detected),
        }


@dataclass(frozen=True, slots=True)
class SupportingContext:
    """Internal context passed to rules: supporting sensor and privacy status."""

    sensor_supporting: bool = False
    sensor_evidence: Optional[str] = None
    sensor_mode: Optional[str] = None
    sensor_reason: Optional[str] = None
    privacy_verified: bool = False
    masked_preview_path: Optional[str] = None
    privacy_status: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sensor_supporting": self.sensor_supporting,
            "sensor_evidence": self.sensor_evidence,
            "sensor_mode": self.sensor_mode,
            "sensor_reason": self.sensor_reason,
            "privacy_verified": self.privacy_verified,
            "masked_preview_path": self.masked_preview_path,
            "privacy_status": self.privacy_status,
        }


# --------------------------------------------------------------------------- #
# Rule output and final event record
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class EventCandidate:
    """Event produced by a rule or state manager, before ID and deduplication."""

    event_type: EventType
    start_timestamp: datetime
    end_timestamp: datetime
    confidence: float
    evidence: tuple[str, ...]
    track_ids: tuple[int, ...] = ()
    source_modules: tuple[str, ...] = ("detection",)
    zone_id: str = ""
    identity: str = ""
    status: EventStatus = EventStatus.CONFIRMED
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "event_type", EventType.from_value(self.event_type))
        object.__setattr__(self, "status", EventStatus.from_value(self.status))
        start = ensure_aware(self.start_timestamp)
        end = ensure_aware(self.end_timestamp)
        if end < start:
            raise EventValidationError(
                f"end_timestamp {format_event_timestamp(end)} is before "
                f"start_timestamp {format_event_timestamp(start)}."
            )
        object.__setattr__(self, "start_timestamp", start)
        object.__setattr__(self, "end_timestamp", end)

        confidence = float(self.confidence)
        if not 0.0 <= confidence <= 1.0:
            raise EventValidationError(
                f"confidence must be in [0, 1], got {self.confidence!r}."
            )
        object.__setattr__(self, "confidence", confidence)

        evidence = tuple(str(item) for item in self.evidence)
        if not evidence or any(not item.strip() for item in evidence):
            raise EventValidationError("An event candidate needs non-empty evidence.")
        object.__setattr__(self, "evidence", evidence)

        track_ids = tuple(int(item) for item in self.track_ids)
        if any(item <= 0 for item in track_ids):
            raise EventValidationError("track_ids must be positive integers.")
        object.__setattr__(self, "track_ids", track_ids)

        modules = tuple(str(item) for item in self.source_modules) or ("detection",)
        object.__setattr__(self, "source_modules", modules)
        assert_metadata_only(self.metadata, "candidate.metadata")

    @property
    def dedup_key(self) -> str:
        """Identity used for the deduplication window."""
        return self.identity or self.event_type.value


@dataclass(frozen=True, slots=True)
class EventRecord:
    """Structured, privacy-safe event record.

    Attributes:
        event_id: Deterministic ID built from event type, time span and identity.
        event_type: One of the ``EventType`` values.
        start_timestamp, end_timestamp: ISO 8601 UTC strings; end is not before start.
        track_ids: Module 3 track IDs involved, preserved from the input.
        confidence: Rule-based score 0.0 - 1.0, not a calibrated probability.
        evidence: Human-readable reasons that explain the classification.
        source_modules: Modules that supplied evidence, e.g. ``detection``,
            ``tracking``, ``sensor_fusion`` or ``privacy``.
        zone_id: Doorstep zone ID, or ``scene`` for evidence outside the zone.
        status: ``confirmed`` or ``unknown`` for emitted events.
        metadata: Extra JSON-safe metadata only. No raw frames or pixels.
    """

    event_id: str
    event_type: EventType
    start_timestamp: str
    end_timestamp: str
    track_ids: tuple[int, ...]
    confidence: float
    evidence: tuple[str, ...]
    source_modules: tuple[str, ...]
    zone_id: str
    status: EventStatus
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.event_id, str) or not self.event_id.strip():
            raise EventValidationError("event_id must be a non-empty string.")
        object.__setattr__(self, "event_type", EventType.from_value(self.event_type))
        object.__setattr__(self, "status", EventStatus.from_value(self.status))

        start = parse_event_timestamp(self.start_timestamp, "start_timestamp")
        end = parse_event_timestamp(self.end_timestamp, "end_timestamp")
        if end < start:
            raise EventValidationError(
                "end_timestamp must not be before start_timestamp."
            )
        object.__setattr__(self, "start_timestamp", format_event_timestamp(start))
        object.__setattr__(self, "end_timestamp", format_event_timestamp(end))

        confidence = float(self.confidence)
        if not 0.0 <= confidence <= 1.0:
            raise EventValidationError(
                f"confidence must be in [0, 1], got {self.confidence!r}."
            )
        object.__setattr__(self, "confidence", confidence)

        track_ids = tuple(int(item) for item in self.track_ids)
        if any(item <= 0 for item in track_ids):
            raise EventValidationError("track_ids must be positive integers.")
        object.__setattr__(self, "track_ids", track_ids)

        evidence = tuple(str(item) for item in self.evidence)
        if not evidence or any(not item.strip() for item in evidence):
            raise EventValidationError("Every event needs at least one evidence line.")
        object.__setattr__(self, "evidence", evidence)

        modules = tuple(str(item) for item in self.source_modules)
        if not modules or any(not item.strip() for item in modules):
            raise EventValidationError("source_modules must not be empty.")
        object.__setattr__(self, "source_modules", modules)

        if not isinstance(self.zone_id, str) or not self.zone_id.strip():
            raise EventValidationError("zone_id must be a non-empty string.")
        object.__setattr__(self, "zone_id", self.zone_id.strip())

        metadata = dict(self.metadata)
        assert_metadata_only(metadata, "EventRecord.metadata")
        object.__setattr__(self, "metadata", metadata)

    @classmethod
    def from_candidate(
        cls,
        candidate: EventCandidate,
        zone_id: str,
        masked_preview_path: Optional[str] = None,
        extra_metadata: Optional[Mapping[str, Any]] = None,
    ) -> "EventRecord":
        """Turn a rule candidate into a final record with an ID and zone ID."""
        metadata = dict(candidate.metadata)
        if extra_metadata:
            metadata.update(extra_metadata)
        if masked_preview_path and "masked_preview_path" not in metadata:
            metadata["masked_preview_path"] = masked_preview_path
        event_id = make_event_id(
            candidate.event_type.value,
            candidate.start_timestamp,
            candidate.end_timestamp,
            candidate.dedup_key,
            candidate.track_ids,
        )
        return cls(
            event_id=event_id,
            event_type=candidate.event_type,
            start_timestamp=format_event_timestamp(candidate.start_timestamp),
            end_timestamp=format_event_timestamp(candidate.end_timestamp),
            track_ids=candidate.track_ids,
            confidence=round(candidate.confidence, 4),
            evidence=candidate.evidence,
            source_modules=candidate.source_modules,
            zone_id=zone_id or candidate.zone_id or "doorstep",
            status=candidate.status,
            metadata=metadata,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type.value,
            "start_timestamp": self.start_timestamp,
            "end_timestamp": self.end_timestamp,
            "track_ids": list(self.track_ids),
            "confidence": round(self.confidence, 4),
            "confidence_kind": "rule_based_score_not_calibrated_probability",
            "evidence": list(self.evidence),
            "source_modules": list(self.source_modules),
            "zone_id": self.zone_id,
            "status": self.status.value,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "EventRecord":
        if not isinstance(payload, Mapping):
            raise EventValidationError(
                f"Expected an event mapping, got {type(payload).__name__}."
            )
        try:
            return cls(
                event_id=str(payload["event_id"]),
                event_type=EventType.from_value(payload["event_type"]),
                start_timestamp=str(payload["start_timestamp"]),
                end_timestamp=str(payload["end_timestamp"]),
                track_ids=tuple(payload.get("track_ids", ())),
                confidence=float(payload["confidence"]),
                evidence=tuple(payload.get("evidence", ())),
                source_modules=tuple(payload.get("source_modules", ())),
                zone_id=str(payload["zone_id"]),
                status=EventStatus.from_value(payload["status"]),
                metadata=dict(payload.get("metadata", {})),
            )
        except KeyError as exc:
            raise EventValidationError(f"Event record is missing field {exc}.") from exc


@dataclass(frozen=True, slots=True)
class ClassificationResult:
    """Result of classifying one frame or one batch of observations."""

    timestamp: str
    events: tuple[EventRecord, ...]
    status: str
    reasons: tuple[str, ...] = ()
    evidence: tuple[str, ...] = ()
    package_detection_status: str = PACKAGE_STATUS_INSUFFICIENT
    sensor_context: str = "not_supplied"
    privacy_status: Optional[str] = None

    def __post_init__(self) -> None:
        parse_event_timestamp(self.timestamp, "timestamp")
        if self.package_detection_status not in PACKAGE_STATUSES:
            raise EventValidationError(
                f"Unknown package_detection_status {self.package_detection_status!r}."
            )
        if not isinstance(self.events, tuple):
            object.__setattr__(self, "events", tuple(self.events))
        object.__setattr__(self, "reasons", tuple(str(item) for item in self.reasons))
        object.__setattr__(self, "evidence", tuple(str(item) for item in self.evidence))

    @property
    def has_events(self) -> bool:
        return bool(self.events)

    def event_types(self) -> list[str]:
        return [event.event_type.value for event in self.events]

    def to_dict(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for event in self.events:
            counts[event.event_type.value] = counts.get(event.event_type.value, 0) + 1
        return {
            "timestamp": self.timestamp,
            "status": self.status,
            "event_count": len(self.events),
            "event_counts": counts,
            "events": [event.to_dict() for event in self.events],
            "reasons": list(self.reasons),
            "evidence": list(self.evidence),
            "package_detection_status": self.package_detection_status,
            "sensor_context": self.sensor_context,
            "privacy_status": self.privacy_status,
        }
