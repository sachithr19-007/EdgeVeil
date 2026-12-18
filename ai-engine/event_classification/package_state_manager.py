"""Package presence state for EdgeVeil Module 5.

Only explicit package-specific classes from ``package_class_names`` enter this
manager. A COCO class such as ``suitcase``, ``backpack`` or ``handbag`` is never
treated as a package.

A package becomes ``confirmed`` after it stays in the doorstep zone for
``package_confirmation_seconds`` and has at least ``min_package_observations``
observations. A confirmed package is ``removed`` only after it has been missing
from the zone for ``package_disappearance_timeout_seconds``. One missing frame
is a temporary detection failure, not a removal.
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
from event_classification.event_utils import (
    box_iou,
    ensure_aware,
    format_event_timestamp,
)

PACKAGE_TENTATIVE = "tentative"
PACKAGE_CONFIRMED = "confirmed"
PACKAGE_REMOVED = "removed"


@dataclass
class PackageState:
    """Presence history of one package candidate in the doorstep zone."""

    key: str
    track_id: Optional[int]
    object_class: str
    zone_id: str
    first_seen: datetime
    last_seen: datetime
    last_seen_in_zone: datetime
    last_box: tuple[float, float, float, float]
    observations: int = 1
    max_confidence: float = 0.0
    status: str = PACKAGE_TENTATIVE
    confirmed_at: Optional[datetime] = None
    delivered_emitted: bool = False
    removed_emitted: bool = False

    def summary(self) -> dict[str, Any]:
        return {
            "package_key": self.key,
            "track_id": self.track_id,
            "object_class": self.object_class,
            "zone_id": self.zone_id,
            "first_seen": format_event_timestamp(self.first_seen),
            "last_seen_in_zone": format_event_timestamp(self.last_seen_in_zone),
            "observations_in_zone": int(self.observations),
            "max_confidence": round(float(self.max_confidence), 4),
            "status": self.status,
            "confirmed_at": (
                format_event_timestamp(self.confirmed_at) if self.confirmed_at else None
            ),
            "delivered_emitted": bool(self.delivered_emitted),
            "removed_emitted": bool(self.removed_emitted),
        }


class PackageStateManager:
    """Track package arrival, confirmation and removal over time."""

    def __init__(self, config: EventClassificationConfig, rules: EventRuleEngine) -> None:
        self.config = config
        self.rules = rules
        self._states: dict[str, PackageState] = {}
        self._untracked_counter = 0

    # ------------------------------------------------------------------ #
    # Access
    # ------------------------------------------------------------------ #
    @property
    def states(self) -> list[PackageState]:
        return list(self._states.values())

    def get(self, key: str) -> Optional[PackageState]:
        return self._states.get(key)

    def confirmed_packages(self) -> list[PackageState]:
        return [state for state in self._states.values() if state.status == PACKAGE_CONFIRMED]

    @property
    def has_known_packages(self) -> bool:
        return bool(self._states)

    def snapshot(self) -> list[dict[str, Any]]:
        return [state.summary() for state in self._states.values()]

    def reset(self) -> None:
        self._states.clear()
        self._untracked_counter = 0

    # ------------------------------------------------------------------ #
    # Update
    # ------------------------------------------------------------------ #
    def update(
        self,
        package_observations: Sequence[ObjectObservation],
        now: datetime,
        support: SupportingContext,
    ) -> list[EventCandidate]:
        """Apply one frame of package-class observations and check removals."""
        moment = ensure_aware(now)
        events: list[EventCandidate] = []
        seen_in_zone: set[str] = set()

        for observation in package_observations:
            if not self.rules.is_package_observation(observation):
                continue
            if observation.timestamp > moment:
                # Future timestamps are ignored by the classifier before this call.
                continue

            key = self._key_for(observation, moment)
            in_zone = self.rules.in_doorstep_zone(
                observation.bounding_box, observation.frame_size
            )
            if not in_zone:
                # Package outside the zone is not a delivery. For a confirmed
                # package the removal check below measures absence from the zone.
                continue

            state = self._states.get(key)
            if state is None or state.status == PACKAGE_REMOVED:
                state = PackageState(
                    key=key,
                    track_id=observation.track_id,
                    object_class=observation.object_class,
                    zone_id=self.config.doorstep_zone_id,
                    first_seen=observation.timestamp,
                    last_seen=observation.timestamp,
                    last_seen_in_zone=observation.timestamp,
                    last_box=observation.bounding_box,
                    observations=1,
                    max_confidence=observation.confidence,
                )
                self._states[key] = state
            else:
                state.last_seen = observation.timestamp
                state.last_seen_in_zone = observation.timestamp
                state.last_box = observation.bounding_box
                state.observations += 1
                state.max_confidence = max(state.max_confidence, observation.confidence)
                state.object_class = observation.object_class

            seen_in_zone.add(key)

            if state.status == PACKAGE_TENTATIVE:
                elapsed = (observation.timestamp - state.first_seen).total_seconds()
                if (
                    elapsed >= self.config.package_confirmation_seconds
                    and state.observations >= max(1, self.config.min_package_observations)
                ):
                    state.status = PACKAGE_CONFIRMED
                    state.confirmed_at = observation.timestamp
                    state.delivered_emitted = True
                    events.append(
                        self.rules.package_delivered_candidate(
                            package_key=state.key,
                            package_class=state.object_class,
                            track_id=state.track_id,
                            first_seen=state.first_seen,
                            now=observation.timestamp,
                            observations_in_zone=state.observations,
                            max_confidence=state.max_confidence,
                            support=support,
                        )
                    )

        # A confirmed package that was not observed in the zone this frame may
        # have been removed. Wait for the disappearance timeout before reporting.
        for key, state in list(self._states.items()):
            if state.status != PACKAGE_CONFIRMED or state.removed_emitted:
                continue
            if key in seen_in_zone:
                continue
            absence = (moment - state.last_seen_in_zone).total_seconds()
            if absence >= self.config.package_disappearance_timeout_seconds:
                state.status = PACKAGE_REMOVED
                state.removed_emitted = True
                events.append(
                    self.rules.package_removed_candidate(
                        package_key=state.key,
                        package_class=state.object_class,
                        track_id=state.track_id,
                        last_seen_in_zone=state.last_seen_in_zone,
                        now=moment,
                        absence_seconds=absence,
                        confirmed_at=state.confirmed_at,
                        support=support,
                    )
                )

        return events

    # ------------------------------------------------------------------ #
    # Identity
    # ------------------------------------------------------------------ #
    def _key_for(self, observation: ObjectObservation, now: datetime) -> str:
        if observation.track_id is not None:
            return f"track:{observation.track_id}"
        return self._match_untracked(observation, now)

    def _match_untracked(self, observation: ObjectObservation, now: datetime) -> str:
        """Reuse an untracked package state when boxes overlap. Else make a new key."""
        best_key: Optional[str] = None
        best_iou = 0.0
        window = max(
            self.config.package_disappearance_timeout_seconds,
            self.config.package_confirmation_seconds,
        )
        for key, state in self._states.items():
            if state.track_id is not None or state.status == PACKAGE_REMOVED:
                continue
            if (now - state.last_seen_in_zone).total_seconds() > max(
                window, self.config.person_absence_timeout_seconds
            ):
                continue
            overlap = box_iou(observation.bounding_box, state.last_box)
            if overlap > best_iou:
                best_iou = overlap
                best_key = key
        if best_key is not None and best_iou > 0.0:
            return best_key
        self._untracked_counter += 1
        return f"untracked:{self._untracked_counter}"
