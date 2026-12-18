"""Unit tests for Module 6 bounded risk history and repeated-event matching."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

AI_ENGINE_DIR = Path(__file__).resolve().parents[1]
if str(AI_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_ENGINE_DIR))

from risk_scoring.risk_history import RiskHistory  # noqa: E402
from risk_scoring.risk_models import RiskAssessment, RiskCategory  # noqa: E402
from risk_scoring.risk_utils import (  # noqa: E402
    RiskValidationError,
    format_risk_timestamp,
)

T = datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)


def make_assessment(
    event_id: str = "evt_1",
    event_type: str = "NORMAL_VISITOR",
    score: int = 5,
    category: RiskCategory = RiskCategory.LOW,
    moment: datetime = T,
) -> RiskAssessment:
    return RiskAssessment(
        assessment_id=f"risk_{event_id}",
        event_id=event_id,
        event_type=event_type,
        risk_score=score,
        risk_category=category,
        base_score=score,
        adjustments=(),
        evidence_summary=(f"event_id={event_id}",),
        explanation="Test assessment.",
        assessment_timestamp=format_risk_timestamp(moment),
        confidence=0.8,
        insufficient_evidence=False,
        policy_version="1.0",
    )


def history(**kwargs: object) -> RiskHistory:
    values: dict[str, object] = {"window_seconds": 300.0, "max_entries": 50}
    values.update(kwargs)
    return RiskHistory(**values)  # type: ignore[arg-type]


def test_constructor_validates_window_and_capacity() -> None:
    with pytest.raises(RiskValidationError, match="window_seconds"):
        RiskHistory(window_seconds=0)
    with pytest.raises(RiskValidationError, match="window_seconds"):
        RiskHistory(window_seconds=float("nan"))
    with pytest.raises(RiskValidationError, match="max_entries"):
        RiskHistory(max_entries=0)
    with pytest.raises(RiskValidationError, match="max_entries"):
        RiskHistory(max_entries=True)


def test_record_get_contains_and_duplicate_event_ids() -> None:
    store = history()
    first = make_assessment("evt_1", score=5)
    assert store.record(first, T, track_ids=(7,), zone_id="doorstep") is True
    assert len(store) == 1
    assert store.contains("evt_1")
    assert "evt_1" in store
    assert store.get("evt_1") == first
    assert store.get("missing") is None
    assert store.event_ids() == ("evt_1",)

    duplicate = make_assessment("evt_1", score=99, category=RiskCategory.CRITICAL)
    assert store.record(duplicate, T, track_ids=(7,), zone_id="doorstep") is False
    assert len(store) == 1
    assert store.get("evt_1") == first
    entry = store.get_entry("evt_1")
    assert entry is not None
    assert entry.track_ids == (7,)
    assert entry.zone_id == "doorstep"


def test_record_uses_assessment_timestamp_when_event_time_is_omitted() -> None:
    store = history()
    item = make_assessment("evt_1")
    assert store.record(item, track_ids=(1,)) is True
    assert store.get_entry("evt_1").event_timestamp == T  # type: ignore[union-attr]


def test_record_rejects_bad_inputs() -> None:
    store = history()
    with pytest.raises(RiskValidationError, match="assessment"):
        store.record({"event_id": "evt_1"}, T)  # type: ignore[arg-type]
    with pytest.raises(RiskValidationError, match="track_ids"):
        store.record(make_assessment(), T, track_ids=(0,))
    with pytest.raises(RiskValidationError):
        store.record(make_assessment(), "not-a-time")


def test_expire_removes_entries_older_than_window_and_keeps_boundary() -> None:
    store = history(window_seconds=60.0)
    store.record(make_assessment("evt_old", moment=T), T, track_ids=(1,), zone_id="doorstep")
    store.record(
        make_assessment("evt_new", moment=T + timedelta(seconds=60)),
        T + timedelta(seconds=60),
        track_ids=(2,),
        zone_id="doorstep",
    )
    # At exactly +60 s, evt_old is at the window boundary and is kept.
    assert store.expire(T + timedelta(seconds=60)) == 0
    # One millisecond later it expires, while evt_new stays.
    removed = store.expire(T + timedelta(seconds=60, milliseconds=1))
    assert removed == 1
    assert store.expired_count == 1
    assert store.event_ids() == ("evt_new",)


def test_record_expires_old_entries_automatically() -> None:
    store = history(window_seconds=30.0)
    store.record(make_assessment("evt_old", moment=T), T, track_ids=(1,))
    store.record(
        make_assessment("evt_new", moment=T + timedelta(seconds=31)),
        T + timedelta(seconds=31),
        track_ids=(2,),
    )
    assert store.event_ids() == ("evt_new",)
    assert store.expired_count == 1


def test_max_entries_evicts_oldest_insertion_and_keeps_memory_bounded() -> None:
    store = history(window_seconds=600.0, max_entries=3)
    for index in range(5):
        moment = T + timedelta(seconds=index)
        store.record(
            make_assessment(f"evt_{index}", moment=moment), moment, track_ids=(index + 1,)
        )
    assert len(store) == 3
    assert store.event_ids() == ("evt_2", "evt_3", "evt_4")
    assert store.evicted_count == 2
    assert store.get("evt_0") is None
    assert store.get("evt_4") is not None


def test_reset_clears_entries_and_counters() -> None:
    store = history(window_seconds=10.0, max_entries=1)
    store.record(make_assessment("evt_1", moment=T), T)
    store.record(make_assessment("evt_2", moment=T + timedelta(seconds=1)), T + timedelta(seconds=1))
    store.expire(T + timedelta(seconds=100))
    assert len(store) == 0 or len(store) == 1
    store.reset()
    assert len(store) == 0
    assert store.event_ids() == ()
    assert store.expired_count == 0
    assert store.evicted_count == 0
    # clear is an alias for reset.
    store.record(make_assessment("evt_3", moment=T), T)
    store.clear()
    assert len(store) == 0


def test_find_prior_matches_same_track_and_prefers_most_recent() -> None:
    store = history(window_seconds=300.0)
    early = make_assessment("evt_a", "NORMAL_VISITOR", 5, moment=T)
    store.record(early, T, track_ids=(7,), zone_id="doorstep")
    later_time = T + timedelta(seconds=40)
    later = make_assessment("evt_b", "DOORSTEP_LOITERING", 40, RiskCategory.MODERATE, later_time)
    store.record(later, later_time, track_ids=(7, 9), zone_id="doorstep")
    zone_time = T + timedelta(seconds=60)
    zone_only = make_assessment("evt_c", "NORMAL_VISITOR", 5, moment=zone_time)
    store.record(zone_only, zone_time, track_ids=(99,), zone_id="doorstep")

    match = store.find_prior(
        event_id="evt_new",
        reference_time=T + timedelta(seconds=100),
        track_ids=(7,),
        zone_id="doorstep",
    )
    assert match is not None
    assert match.prior_event_id == "evt_b"
    assert match.match_basis == "track_id"
    assert match.matched_value == "7"
    assert match.age_seconds == pytest.approx(60.0)
    assert match.prior_event_type == "DOORSTEP_LOITERING"
    assert match.prior_risk_category == "MODERATE"


def test_find_prior_falls_back_to_same_zone_when_track_differs() -> None:
    store = history(window_seconds=300.0)
    store.record(make_assessment("evt_a", moment=T), T, track_ids=(1,), zone_id="doorstep")
    match = store.find_prior(
        "evt_new",
        T + timedelta(seconds=30),
        track_ids=(2,),
        zone_id="doorstep",
    )
    assert match is not None
    assert match.prior_event_id == "evt_a"
    assert match.match_basis == "zone_id"
    assert match.matched_value == "doorstep"


def test_find_prior_ignores_same_event_id_future_and_old_entries() -> None:
    # Same event ID never matches itself, and a future entry is ignored.
    store = history(window_seconds=100.0)
    store.record(make_assessment("evt_current", moment=T), T, track_ids=(5,), zone_id="doorstep")
    future_time = T + timedelta(seconds=50)
    store.record(
        make_assessment("evt_future", "NORMAL_VISITOR", 5, moment=future_time),
        future_time,
        track_ids=(5,),
        zone_id="doorstep",
    )
    assert (
        store.find_prior(
            "evt_current",
            T + timedelta(seconds=10),
            track_ids=(5,),
            zone_id="doorstep",
        )
        is None
    )
    # The future entry is valid for a later reference and is matched once it is prior.
    later_match = store.find_prior(
        "evt_new",
        T + timedelta(seconds=60),
        track_ids=(5,),
        zone_id="doorstep",
    )
    assert later_match is not None
    assert later_match.prior_event_id == "evt_future"
    assert later_match.age_seconds == pytest.approx(10.0)

    # An entry outside the configured window never matches.
    old_store = history(window_seconds=100.0)
    old_store.record(make_assessment("evt_old", moment=T), T, track_ids=(5,), zone_id="doorstep")
    assert (
        old_store.find_prior(
            "evt_new",
            T + timedelta(seconds=101),
            track_ids=(5,),
            zone_id="doorstep",
        )
        is None
    )


def test_recent_high_risk_returns_newest_first_and_honours_limit() -> None:
    store = history(window_seconds=600.0)
    low = make_assessment("evt_low", "NORMAL_VISITOR", 5, RiskCategory.LOW, T)
    moderate = make_assessment("evt_mod", "NIGHT_TIME_PRESENCE", 35, RiskCategory.MODERATE, T + timedelta(seconds=10))
    high = make_assessment("evt_high", "DOORSTEP_LOITERING", 60, RiskCategory.HIGH, T + timedelta(seconds=20))
    critical = make_assessment("evt_crit", "PACKAGE_REMOVED", 90, RiskCategory.CRITICAL, T + timedelta(seconds=30))
    store.record(low, T, track_ids=(1,))
    store.record(moderate, T + timedelta(seconds=10), track_ids=(2,))
    store.record(high, T + timedelta(seconds=20), track_ids=(3,))
    store.record(critical, T + timedelta(seconds=30), track_ids=(4,))

    default = store.recent_high_risk()
    assert [item.event_id for item in default] == ["evt_crit", "evt_high"]
    assert [item.event_id for item in store.recent_high_risk(min_category="CRITICAL")] == [
        "evt_crit"
    ]
    assert [item.event_id for item in store.recent_high_risk(limit=1)] == ["evt_crit"]
    assert store.recent_high_risk(limit=0) == ()
    assert [item.event_id for item in store.recent_high_risk(min_category="LOW")] == [
        "evt_crit",
        "evt_high",
        "evt_mod",
        "evt_low",
    ]
    with pytest.raises(RiskValidationError, match="risk category"):
        store.recent_high_risk(min_category="SEVERE")
    with pytest.raises(RiskValidationError, match="limit"):
        store.recent_high_risk(limit=-1)


def test_find_prior_requires_same_zone_when_tracks_do_not_match() -> None:
    store = history(window_seconds=300.0)
    store.record(make_assessment("evt_a", moment=T), T, track_ids=(1,), zone_id="driveway")
    assert (
        store.find_prior(
            "evt_new",
            T + timedelta(seconds=10),
            track_ids=(2,),
            zone_id="doorstep",
        )
        is None
    )
    assert (
        store.find_prior(
            "evt_new",
            T + timedelta(seconds=10),
            track_ids=(),
            zone_id="",
        )
        is None
    )


def test_find_prior_includes_exact_window_boundary() -> None:
    store = history(window_seconds=60.0)
    store.record(make_assessment("evt_a", moment=T), T, track_ids=(1,), zone_id="doorstep")
    match = store.find_prior(
        "evt_new", T + timedelta(seconds=60), track_ids=(1,), zone_id="doorstep"
    )
    assert match is not None
    assert match.age_seconds == pytest.approx(60.0)
    assert (
        store.find_prior(
            "evt_new",
            T + timedelta(seconds=60, milliseconds=1),
            track_ids=(1,),
            zone_id="doorstep",
        )
        is None
    )


def test_find_prior_with_empty_track_ids_and_empty_zone_returns_none() -> None:
    store = history()
    store.record(make_assessment("evt_a", moment=T), T, track_ids=(), zone_id="")
    assert store.find_prior("evt_new", T + timedelta(seconds=5)) is None
