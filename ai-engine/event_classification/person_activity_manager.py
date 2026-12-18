"""Person activity state for EdgeVeil Module 5.

The manager keeps one presence per Module 3 track ID:

* Entering the doorstep zone starts the presence at the entry time.
* Continuous observed dwell that reaches ``loitering_threshold_seconds`` emits
  one DOORSTEP_LOITERING event for that presence.
* Leaving the zone, track expiration or a gap longer than
  ``person_absence_timeout_seconds`` closes the presence. A completed short stay
  becomes one NORMAL_VISITOR event, unless loitering or night presence was
  already classified for the same presence (stronger evidence).
* Missing frames are tolerated up to ``person_absence_timeout_seconds``. Lost
  Module 3 rows are not fresh detections. Expired rows close the presence.

Track IDs are never invented. A person without a track ID is handled by the
classifier as a safe fallback (night presence or UNKNOWN_ACTIVITY).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional, Sequence

from config import EventClassificationConfig
from event_classification.event_models import (
    EventCandidate,
    ObjectObservation,
    SupportingContext,
)
from event_classification.event_rules import EventRuleEngine
from event_classification.event_utils import ensure_aware, format_event_timestamp


@dataclass
class PersonPresence:
    """One continuous tracked presence in the doorstep zone."""

    track_id: int
    zone_id: str
    entry_timestamp: datetime
    last_seen_in_zone: datetime
    observations_in_zone: int = 1
    max_confidence: float = 0.0
    last_box: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    loitering_emitted: bool = False
    night_emitted: bool = False

    def summary(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "zone_id": self.zone_id,
            "entry_timestamp": format_event_timestamp(self.entry_timestamp),
            "last_seen_in_zone": format_event_timestamp(self.last_seen_in_zone),
            "observations_in_zone": int(self.observations_in_zone),
            "max_confidence": round(float(self.max_confidence), 4),
            "loitering_emitted": bool(self.loitering_emitted),
            "night_emitted": bool(self.night_emitted),
        }


class PersonActivityManager:
    """Track entry, dwell, loitering, exit and visitor classification."""

    def __init__(self, config: EventClassificationConfig, rules: EventRuleEngine) -> None:
        self.config = config
        self.rules = rules
        self._present: dict[int, PersonPresence] = {}
        # Night streak: track IDs that already emitted a NIGHT_TIME_PRESENCE in
        # their current continuous night observation streak.
        self._night_last: dict[int, datetime] = {}

    # ------------------------------------------------------------------ #
    # Access
    # ------------------------------------------------------------------ #
    @property
    def active_presences(self) -> list[PersonPresence]:
        return list(self._present.values())

    def snapshot(self) -> list[dict[str, Any]]:
        return [presence.summary() for presence in self._present.values()]

    def reset(self) -> None:
        self._present.clear()
        self._night_last.clear()

    # ------------------------------------------------------------------ #
    # Update
    # ------------------------------------------------------------------ #
    def update(
        self,
        person_observations: Sequence[ObjectObservation],
        now: datetime,
        support: SupportingContext,
    ) -> list[EventCandidate]:
        """Apply one frame of person-class observations for all tracked people."""
        moment = ensure_aware(now)
        events: list[EventCandidate] = []
        expired_tracks: set[int] = set()
        groups: dict[int, list[ObjectObservation]] = {}

        for observation in person_observations:
            if observation.track_id is None:
                # Untracked people are handled by the classifier fallback.
                continue
            if observation.is_expired:
                expired_tracks.add(observation.track_id)
                continue
            if not self.rules.is_person_observation(observation):
                # Lost rows, other statuses and low-confidence detections are not
                # fresh observations. The presence gap logic handles them.
                continue
            if observation.timestamp > moment:
                continue
            groups.setdefault(observation.track_id, []).append(observation)

        # Expired tracks close their presence at the last time they were seen.
        for track_id in sorted(expired_tracks):
            presence = self._present.pop(track_id, None)
            if presence is not None:
                events.extend(
                    self._close_presence(
                        presence,
                        presence.last_seen_in_zone,
                        support,
                        night_flag=presence.night_emitted or track_id in self._night_last,
                    )
                )
            self._night_last.pop(track_id, None)

        absence = float(self.config.person_absence_timeout_seconds)
        seen_tracks: set[int] = set()
        for track_id in sorted(groups):
            observations = sorted(groups[track_id], key=lambda item: item.timestamp)
            seen_tracks.add(track_id)
            max_confidence = max(item.confidence for item in observations)
            in_zone_observations = [
                item
                for item in observations
                if self.rules.in_doorstep_zone(item.bounding_box, item.frame_size)
            ]
            is_in_zone = bool(in_zone_observations)

            # A track that returns after a long gap starts a new presence and a
            # new night streak. Close the old presence at its last seen time.
            stale_presence = self._present.get(track_id)
            if (
                stale_presence is not None
                and is_in_zone
                and (moment - stale_presence.last_seen_in_zone).total_seconds() > absence
            ):
                del self._present[track_id]
                events.extend(
                    self._close_presence(
                        stale_presence,
                        stale_presence.last_seen_in_zone,
                        support,
                        night_flag=stale_presence.night_emitted
                        or track_id in self._night_last,
                    )
                )
            last_night = self._night_last.get(track_id)
            if last_night is not None and (moment - last_night).total_seconds() > absence:
                self._night_last.pop(track_id, None)

            # Night presence requires a real person detection, never a sensor.
            night_active = False
            if self.rules.is_night(moment):
                night_active = True
                if track_id not in self._night_last:
                    events.append(
                        self.rules.night_presence_candidate(
                            moment, observations, support, track_id=track_id
                        )
                    )
                self._night_last[track_id] = moment
            else:
                self._night_last.pop(track_id, None)

            presence = self._present.get(track_id)
            if is_in_zone:
                box = in_zone_observations[0].bounding_box
                if presence is None:
                    presence = PersonPresence(
                        track_id=track_id,
                        zone_id=self.config.doorstep_zone_id,
                        entry_timestamp=moment,
                        last_seen_in_zone=moment,
                        observations_in_zone=1,
                        max_confidence=max_confidence,
                        last_box=box,
                        night_emitted=night_active,
                    )
                    self._present[track_id] = presence
                else:
                    presence.last_seen_in_zone = moment
                    presence.observations_in_zone += 1
                    presence.max_confidence = max(presence.max_confidence, max_confidence)
                    presence.last_box = box
                    if night_active:
                        presence.night_emitted = True

                dwell = (moment - presence.entry_timestamp).total_seconds()
                if (
                    not presence.loitering_emitted
                    and dwell >= self.config.loitering_threshold_seconds
                    and presence.observations_in_zone
                    >= max(1, self.config.min_person_observations)
                ):
                    presence.loitering_emitted = True
                    events.append(
                        self.rules.loitering_candidate(
                            track_id=track_id,
                            entry_timestamp=presence.entry_timestamp,
                            now=moment,
                            dwell_seconds=dwell,
                            observations_in_zone=presence.observations_in_zone,
                            support=support,
                        )
                    )
            elif presence is not None:
                # The track was observed outside the zone: the person left.
                del self._present[track_id]
                events.extend(
                    self._close_presence(
                        presence,
                        moment,
                        support,
                        night_flag=presence.night_emitted or night_active,
                    )
                )

        # Presences not observed in this frame: tolerate a short gap, then close.
        for track_id, presence in list(self._present.items()):
            if track_id in seen_tracks:
                continue
            gap = (moment - presence.last_seen_in_zone).total_seconds()
            if gap > absence:
                del self._present[track_id]
                events.extend(
                    self._close_presence(
                        presence,
                        presence.last_seen_in_zone,
                        support,
                        night_flag=presence.night_emitted or track_id in self._night_last,
                    )
                )
                self._night_last.pop(track_id, None)

        # Drop night streaks that have gone quiet longer than the gap tolerance.
        for track_id, last_night in list(self._night_last.items()):
            if track_id in seen_tracks:
                continue
            if (moment - last_night).total_seconds() > absence:
                self._night_last.pop(track_id, None)

        return events

    # ------------------------------------------------------------------ #
    # Close one presence
    # ------------------------------------------------------------------ #
    def _close_presence(
        self,
        presence: PersonPresence,
        exit_timestamp: datetime,
        support: SupportingContext,
        night_flag: bool,
    ) -> list[EventCandidate]:
        exit_time = ensure_aware(exit_timestamp)
        if exit_time < presence.entry_timestamp:
            exit_time = presence.entry_timestamp
        dwell = (exit_time - presence.entry_timestamp).total_seconds()

        # Stronger evidence (loitering or night presence) suppresses the weaker
        # NORMAL_VISITOR classification for the same presence.
        if presence.loitering_emitted or night_flag:
            return []

        visitor = self.rules.normal_visitor_candidate(
            track_id=presence.track_id,
            entry_timestamp=presence.entry_timestamp,
            exit_timestamp=exit_time,
            dwell_seconds=dwell,
            observations_in_zone=presence.observations_in_zone,
            max_confidence=presence.max_confidence,
            support=support,
        )
        if visitor is not None:
            return [visitor]

        evidence = [
            "Person entered and left configured doorstep zone.",
            f"Track ID: {presence.track_id}.",
            f"Observed dwell {dwell:.1f} s is below the visitor dwell threshold "
            f"{self.config.visitor_dwell_threshold_seconds:.1f} s.",
        ]
        return [
            self.rules.unknown_activity_candidate(
                timestamp=exit_time,
                reason="dwell_below_visitor_threshold",
                evidence=evidence,
                support=support,
                track_ids=(presence.track_id,),
                metadata={
                    "entry_timestamp": format_event_timestamp(presence.entry_timestamp),
                    "exit_timestamp": format_event_timestamp(exit_time),
                    "dwell_seconds": round(float(dwell), 3),
                    "visitor_dwell_threshold_seconds": float(
                        self.config.visitor_dwell_threshold_seconds
                    ),
                    "observations_in_zone": int(presence.observations_in_zone),
                },
            )
        ]
