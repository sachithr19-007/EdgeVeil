"""Bounded in-memory risk history for repeated-activity detection.

Module 6 keeps only recent assessments in memory. There is no database
dependency; persistent storage belongs to a later module.

History rules:
- One entry per event ID. A duplicate event ID does not add another entry.
- Entries older than the configured window expire.
- The number of entries is capped; the oldest entry is dropped first.
- A match uses the same track ID when present, otherwise the same zone ID.
- An event never matches itself, and future entries never match an older event.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, Optional

from risk_scoring.risk_models import RiskAssessment, RiskCategory
from risk_scoring.risk_utils import (
    RiskValidationError,
    finite_number,
    parse_risk_timestamp,
)

_CATEGORY_RANK: dict[str, int] = {
    "LOW": 0,
    "MODERATE": 1,
    "HIGH": 2,
    "CRITICAL": 3,
}


@dataclass(frozen=True, slots=True)
class RiskHistoryMatch:
    """One prior assessment that makes the current event a repeat."""

    prior_event_id: str
    prior_event_type: str
    match_basis: str
    matched_value: str
    age_seconds: float
    prior_risk_score: float
    prior_risk_category: str

    def to_dict(self) -> dict[str, object]:
        return {
            "prior_event_id": self.prior_event_id,
            "prior_event_type": self.prior_event_type,
            "match_basis": self.match_basis,
            "matched_value": self.matched_value,
            "age_seconds": round(self.age_seconds, 3),
            "prior_risk_score": self.prior_risk_score,
            "prior_risk_category": self.prior_risk_category,
        }


@dataclass(frozen=True, slots=True)
class RiskHistoryEntry:
    """Stored assessment plus the event context required for repeat matching."""

    assessment: RiskAssessment
    event_timestamp: datetime
    track_ids: tuple[int, ...] = ()
    zone_id: str = ""

    @property
    def event_id(self) -> str:
        return self.assessment.event_id


class RiskHistory:
    """Lightweight bounded history of recent risk assessments."""

    def __init__(self, window_seconds: float = 300.0, max_entries: int = 500) -> None:
        window = finite_number(window_seconds, "window_seconds")
        if window <= 0.0:
            raise RiskValidationError("window_seconds must be positive.")
        if isinstance(max_entries, bool) or int(max_entries) < 1:
            raise RiskValidationError("max_entries must be at least 1.")
        self.window_seconds = window
        self.max_entries = int(max_entries)
        self._entries: "OrderedDict[str, RiskHistoryEntry]" = OrderedDict()
        self.expired_count = 0
        self.evicted_count = 0

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, event_id: object) -> bool:
        return event_id in self._entries

    def event_ids(self) -> tuple[str, ...]:
        """Event IDs in insertion order (oldest first)."""
        return tuple(self._entries.keys())

    def contains(self, event_id: str) -> bool:
        return event_id in self._entries

    def get(self, event_id: str) -> Optional[RiskAssessment]:
        entry = self._entries.get(event_id)
        return entry.assessment if entry is not None else None

    def get_entry(self, event_id: str) -> Optional[RiskHistoryEntry]:
        return self._entries.get(event_id)

    def expire(self, reference_time: object) -> int:
        """Remove entries older than the window relative to ``reference_time``."""
        reference = parse_risk_timestamp(reference_time, "reference_time")
        cutoff = reference.timestamp() - self.window_seconds
        expired = [
            event_id
            for event_id, entry in self._entries.items()
            if entry.event_timestamp.timestamp() < cutoff
        ]
        for event_id in expired:
            del self._entries[event_id]
        self.expired_count += len(expired)
        return len(expired)

    def record(
        self,
        assessment: RiskAssessment,
        event_timestamp: object = None,
        track_ids: Iterable[int] = (),
        zone_id: str = "",
    ) -> bool:
        """Store an assessment. Returns False when the event ID already exists."""
        if not isinstance(assessment, RiskAssessment):
            raise RiskValidationError(
                f"assessment must be a RiskAssessment, got {type(assessment).__name__}."
            )
        moment = (
            parse_risk_timestamp(assessment.assessment_timestamp, "assessment_timestamp")
            if event_timestamp is None
            else parse_risk_timestamp(event_timestamp, "event_timestamp")
        )
        self.expire(moment)
        if assessment.event_id in self._entries:
            return False
        if len(self._entries) >= self.max_entries:
            self._entries.popitem(last=False)
            self.evicted_count += 1
        parsed_tracks: list[int] = []
        for item in track_ids:
            if isinstance(item, bool) or int(item) <= 0:
                raise RiskValidationError(
                    f"track_ids must be positive integers, got {item!r}."
                )
            parsed_tracks.append(int(item))
        self._entries[assessment.event_id] = RiskHistoryEntry(
            assessment=assessment,
            event_timestamp=moment,
            track_ids=tuple(sorted(set(parsed_tracks))),
            zone_id=str(zone_id).strip(),
        )
        return True

    def find_prior(
        self,
        event_id: str,
        reference_time: object,
        track_ids: Iterable[int] = (),
        zone_id: str = "",
    ) -> Optional[RiskHistoryMatch]:
        """Find the most recent distinct prior event with the same track or zone.

        Same-track matches take priority over same-zone matches. Only entries at
        or before ``reference_time`` and inside the window are considered.
        """
        reference = parse_risk_timestamp(reference_time, "reference_time")
        reference_ts = reference.timestamp()
        current_tracks = {int(item) for item in track_ids}
        current_zone = str(zone_id).strip()

        track_match: Optional[RiskHistoryMatch] = None
        track_match_ts = float("-inf")
        zone_match: Optional[RiskHistoryMatch] = None
        zone_match_ts = float("-inf")

        for entry in self._entries.values():
            if entry.event_id == event_id:
                continue
            age = reference_ts - entry.event_timestamp.timestamp()
            if age < 0.0 or age > self.window_seconds:
                continue
            assessment = entry.assessment
            common_tracks = sorted(current_tracks.intersection(entry.track_ids))
            if common_tracks:
                if entry.event_timestamp.timestamp() > track_match_ts:
                    track_match_ts = entry.event_timestamp.timestamp()
                    track_match = RiskHistoryMatch(
                        prior_event_id=entry.event_id,
                        prior_event_type=assessment.event_type,
                        match_basis="track_id",
                        matched_value=str(common_tracks[0]),
                        age_seconds=age,
                        prior_risk_score=float(assessment.risk_score),
                        prior_risk_category=assessment.risk_category.value,
                    )
            elif current_zone and entry.zone_id == current_zone:
                if entry.event_timestamp.timestamp() > zone_match_ts:
                    zone_match_ts = entry.event_timestamp.timestamp()
                    zone_match = RiskHistoryMatch(
                        prior_event_id=entry.event_id,
                        prior_event_type=assessment.event_type,
                        match_basis="zone_id",
                        matched_value=current_zone,
                        age_seconds=age,
                        prior_risk_score=float(assessment.risk_score),
                        prior_risk_category=assessment.risk_category.value,
                    )
        return track_match if track_match is not None else zone_match

    def recent_high_risk(
        self,
        min_category: object = "HIGH",
        limit: Optional[int] = None,
        reference_time: object = None,
    ) -> tuple[RiskAssessment, ...]:
        """Return stored assessments at or above ``min_category``, newest first.

        The default returns HIGH and CRITICAL assessments. Pass ``limit`` to cap
        the result. Pass ``reference_time`` to expire old entries first.
        """
        category = RiskCategory.from_value(min_category)
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
                raise RiskValidationError("limit must be a non-negative integer or None.")
        if reference_time is not None:
            self.expire(reference_time)
        minimum_rank = _CATEGORY_RANK[category.value]
        entries = sorted(
            self._entries.values(),
            key=lambda entry: entry.event_timestamp.timestamp(),
            reverse=True,
        )
        matches = [
            entry.assessment
            for entry in entries
            if _CATEGORY_RANK[entry.assessment.risk_category.value] >= minimum_rank
        ]
        if limit is not None:
            return tuple(matches[:limit])
        return tuple(matches)

    def clear(self) -> None:
        """Remove every entry and reset runtime counters."""
        self._entries.clear()
        self.expired_count = 0
        self.evicted_count = 0

    reset = clear
