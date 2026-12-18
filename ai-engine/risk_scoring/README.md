# EdgeVeil – Module 6: Risk Scoring

This module turns Module 5 `EventRecord` objects into explainable, bounded risk
assessments. It uses deterministic Python rules. It does **not** use an LLM, an
external AI API, a trained model, a GPU, a database or random values.

**Important:** risk scores are configurable heuristic scores. They are **not**
statistically calibrated probabilities and **not** guarantees of real-world
danger. Treat them as a transparent triage aid for a homeowner or dashboard.

## Files

```text
risk_scoring/
    __init__.py          public exports (lazy processor imports)
    risk_models.py       RiskAssessment, RiskAdjustment, RiskCategory
    risk_config.py       re-exports RiskScoringConfig from config.py
    risk_rules.py        event normalization, factor rules, risk confidence
    risk_engine.py       deterministic scoring pipeline
    risk_history.py      bounded in-memory history and repeat detection
    risk_processor.py    Module 5 event loading, batch report, CLI
    risk_utils.py        time, night window, rounding, IDs, JSON output
    README.md            this guide
```

`RiskScoringConfig` lives in the project `config.py` with the other module
configurations, so there is one configuration system and no duplicate config
class.

## Architecture

```
Module 5 (event_classification)
  EventRecord / ClassificationResult / event JSON
                  |
                  v
        risk_processor.py  (loads metadata-only events)
                  |
                  v
        risk_rules.normalize_event_input
                  |
                  v
             RiskEngine
   base score + contextual factors + policy
                  |
        +---------+----------+
        v                    v
  RiskHistory          RiskAssessment
  (bounded memory)     (score, category, explanation)
                             |
                             v
                Future backend / dashboard
```

Scoring never calls Module 5 classification again. It never changes an event
type and never invents a new event type. The package imports only the Python
standard library. It does not import `detection`, `privacy`, `tracking`,
`sensor_fusion`, OpenCV, NumPy, serial code or any network library.

## Risk categories

Default integer thresholds:

| Score | Category |
|---|---|
| 0–24 | `LOW` |
| 25–49 | `MODERATE` |
| 50–74 | `HIGH` |
| 75–100 | `CRITICAL` |

Bounds are configurable with `low_max_score`, `moderate_max_score`,
`high_max_score` and `max_score`. Validation requires:

```text
0 <= low_max_score < moderate_max_score < high_max_score < max_score <= 100
```

Each integer score maps to exactly one category, with no overlap and no gap.
Final scores are clamped to `0 .. max_score` (default `0 .. 100`).

## Risk scoring formula

```text
subtotal = base_weight[event_type]
         + valid contextual adjustments   (at most one of each factor)
         + uncertainty policy adjustment  (only when evidence is flagged)
bounded = clamp(subtotal, 0, config.max_score)
risk_score = round_half_up(bounded)
risk_category = config.category_for_score(risk_score)
```

- `base_weight[event_type]` comes from `RiskScoringConfig.event_base_weights`.
- Each contextual factor is added at most once. Duplicate factor names are
  rejected by `RiskAssessment`.
- A clamp difference is shown as a `score_bounds` adjustment, so the report
  explains why the final score differs from the subtotal.
- `risk_conf` in the explanation and the `confidence` field is **assessment
  confidence**, derived from supporting evidence:
  - `+0.15` event evidence lines present
  - `+0.10` source modules present
  - `+0.15` status `confirmed` (`+0.05` for `unknown`)
  - `+0.20 * event.confidence` when Module 5 confidence is present (one input,
    never copied)
  - `+0.10` track IDs present
  - `+0.15` fresh sensor confirmation factor applied
  - `+0.05` verified privacy status in event metadata
  - `+0.10` repeated-activity factor applied
  - `+0.05` explicit package evidence on a package event
  - `-0.10` when any evidence gap is flagged
  - clamped to `0.05 .. 0.95`

Event confidence is not multiplied into the risk score. A high-confidence
normal visitor stays low risk, and a low-confidence event receives the
configured uncertainty policy instead of being treated as dangerous.

## Default event base scores

| Event type | Base score |
|---|---:|
| `NORMAL_VISITOR` | 5 |
| `NIGHT_TIME_PRESENCE` | 35 |
| `DOORSTEP_LOITERING` | 40 |
| `PACKAGE_DELIVERED` | 10 |
| `PACKAGE_REMOVED` | 45 |
| `UNKNOWN_ACTIVITY` | 15 |

These are initial design parameters. They are not measured probabilities. All
six values are configurable. Unknown event types raise
`RiskValidationError`; the engine cannot create event types.

## Contextual adjustments

Each adjustment stores `factor_name`, `adjustment_value`, `reason` and
`evidence_source`.

| Factor | Default | Applies when | Evidence source |
|---|---:|---|---|
| `night_time` | +10 | Event time is inside the configured night window, and the event type is `DOORSTEP_LOITERING`, `PACKAGE_REMOVED` or `UNKNOWN_ACTIVITY`. | `event_metadata` |
| `loitering_duration` | +5 / +10 / +20 | `DOORSTEP_LOITERING` with `metadata.dwell_seconds` reaching a configured band (30 s, 60 s, 120 s). The highest qualifying band applies once. | `event_metadata` |
| `sensor_confirmation` | +5 | Module 5 marked fresh supporting sensor context (`sensor_context_used: true` and `sensor_fusion` in `source_modules`). If PIR/mmWave states are present, both must be `active`. | `event_metadata` |
| `away_mode` | +15 | `RiskScoringConfig.away_mode == "away"`. `home` and `unknown` do not apply. | `system_configuration` |
| `package_event` | delivered 0, removed +5 | Package event with explicit `package_class` and `package_key`. Theft is never inferred from absence alone. | `event_metadata` |
| `repeated_activity` | +5 | One distinct prior event used the same track ID, or the same zone ID when no track matches, inside `repeated_activity_window_seconds`. One fixed adjustment applies per assessment. | `risk_history` |
| `uncertainty_policy` | cap 40 or reduce 10 | Insufficient or weak evidence is flagged. | `risk_scoring_policy` |
| `score_bounds` | variable | Clamping changed the subtotal. | `risk_scoring_policy` |

Important rules:

- **Night hours:** `NIGHT_TIME_PRESENCE` base risk already represents night
  presence, so `night_time` is not added again. `NORMAL_VISITOR` and
  `PACKAGE_DELIVERED` do not get a night adjustment merely from clock time.
- **Loitering:** the base weight covers reaching the loitering threshold. Dwell
  bands add only the documented prolonged-dwell increment. No dwell metadata
  means no adjustment and no invented duration.
- **Sensors:** agreement or fresh supporting context can raise confidence in the
  event evidence. It never proves suspicious activity on its own. Disconnected,
  stale, timed-out, invalid, unknown or missing sensor context never qualifies.
  A disconnected or stale sensor does not create an event or an adjustment.
- **Away mode:** missing occupancy information is `unknown` and is never treated
  as `away`.
- **Packages:** package removal needs explicit package-specific evidence from
  Module 5. An arbitrary `suitcase`, `backpack`, `person` or other class is never
  treated as a package. The adjustment reason says theft is not inferred.
- **Repeated activity:** duplicate event IDs return the existing assessment by
  default, or are reassessed without the repeat factor. Duplicate IDs never earn
  repeated-activity risk again and cannot inflate the score without bound.
- **Missing evidence:** missing data never increases risk. The assessment sets
  `insufficient_evidence: true`, lists `missing_evidence`, and applies the
  configured uncertainty policy:
  - `flag_only`: flag only, no score change.
  - `cap_score` (default): limit the heuristic score to `uncertainty_score_cap`
    (default 40) when the subtotal is higher.
  - `reduce`: subtract `uncertainty_reduction` (default 10).
- **Confidence threshold:** a Module 5 confidence below
  `low_confidence_threshold` (default 0.35) is flagged as weak evidence. Set it
  to 0 to disable this check.

## Missing evidence handling

The engine flags:

- missing Module 5 confidence (`confidence`)
- event confidence below `low_confidence_threshold`
- missing `evidence` lines
- status `insufficient_evidence` or `unsupported`
- missing `source_modules`
- package events without `package_class` or `package_key`

It never invents confidence, dwell time, sensor state or package evidence.

## RiskAssessment output

```json
{
  "assessment_id": "risk_14a71f61b43b6d8e",
  "event_id": "evt_remove",
  "event_type": "PACKAGE_REMOVED",
  "risk_score": 80,
  "risk_category": "CRITICAL",
  "base_score": 45,
  "adjustments": [
    {
      "factor_name": "night_time",
      "adjustment_value": 10,
      "reason": "Event time ... falls inside configured night hours (22:00-06:00 UTC). ...",
      "evidence_source": "event_metadata"
    },
    {
      "factor_name": "away_mode",
      "adjustment_value": 15,
      "reason": "Home mode is configured as AWAY. Activity during Away mode can increase risk.",
      "evidence_source": "system_configuration"
    }
  ],
  "evidence_summary": [
    "event_id=evt_remove; event_type=PACKAGE_REMOVED; status=confirmed; zone_id=doorstep; track_ids=[12]",
    "confidence=0.8000 (Module 5 rule-based score, not a calibrated probability and not a risk multiplier)",
    "module_5_evidence: ..."
  ],
  "explanation": "PACKAGE_REMOVED has base risk 45. Adjustments: ... Final heuristic risk score is 80 (CRITICAL). This is a configurable heuristic score, not a calibrated probability or a guarantee of real-world danger.",
  "assessment_timestamp": "2026-12-14T23:30:01.000+00:00",
  "confidence": 0.86,
  "insufficient_evidence": false,
  "policy_version": "1.0",
  "missing_evidence": []
}
```

Each assessment includes deterministic `assessment_id`, event identity, score,
category, base score, adjustments, evidence summary, plain-language explanation,
timezone-aware timestamp, assessment confidence, missing evidence list and
policy version. All fields are JSON serialisable. `RiskAssessment.to_dict()` and
`RiskAssessment.from_dict()` round-trip.

No assessment holds raw camera frames, pixels, raw video paths or biometric
data. The full input event metadata mapping is not copied into the assessment;
only known factor fields are read.

## Risk history

`RiskHistory` is a small in-memory store, not a database. Module 8 will own
persistent storage.

- One entry per event ID; duplicate event IDs do not add another entry.
- Entries older than `repeated_activity_window_seconds` expire.
- Size is bounded by `history_max_entries` (default 500); oldest entries are
  evicted first.
- Lookup by event ID with `get(event_id)` and `history[event_id]` behaviour via
  `get_entry`.
- Repeated detection with `find_prior(...)`: same track ID first, then same zone
  ID. The current event and future entries never match.
- `recent_high_risk(min_category="HIGH", limit=None)` returns recent high-risk
  assessments, newest first.
- `reset()` / `clear()` removes all entries and resets counters.

## Configuration

`RiskScoringConfig` in `config.py` supports:

- `event_base_weights`
- `low_max_score`, `moderate_max_score`, `high_max_score`, `max_score`
- `night_start`, `night_end`, `timezone`, `night_adjustment`
- `loitering_duration_bands`
- `sensor_confirmation_adjustment`
- `repeated_activity_adjustment`, `repeated_activity_window_seconds`
- `history_max_entries`
- `away_mode` (`unknown`, `home`, `away`), `away_mode_adjustment`
- `package_delivered_adjustment`, `package_removed_adjustment`
- `duplicate_event_policy` (`return_existing`, `reassess_without_repeat`)
- `uncertainty_policy` (`flag_only`, `cap_score`, `reduce`),
  `uncertainty_score_cap`, `uncertainty_reduction`, `low_confidence_threshold`
- `policy_version`, `output_dir`

Environment overrides include `EDGEVEIL_RISK_AWAY_MODE`,
`EDGEVEIL_RISK_NIGHT_ADJ`, `EDGEVEIL_RISK_SENSOR_ADJ`,
`EDGEVEIL_RISK_REPEAT_ADJ`, `EDGEVEIL_RISK_REPEAT_WINDOW`,
`EDGEVEIL_RISK_HISTORY_MAX`, `EDGEVEIL_RISK_LOITER_BANDS`,
`EDGEVEIL_RISK_PACKAGE_REMOVED_ADJ`, `EDGEVEIL_RISK_UNCERTAINTY_POLICY`,
`EDGEVEIL_RISK_MAX_SCORE`, category bounds `EDGEVEIL_RISK_LOW_MAX` /
`MODERATE_MAX` / `HIGH_MAX`, and per-event weights such as
`EDGEVEIL_RISK_WEIGHT_NIGHT_TIME_PRESENCE`. See the `RiskScoringConfig`
docstring for the complete list.

Invalid config is rejected at construction: missing event weights, unknown
event types, non-finite or out-of-range values, overlapping or gapped category
thresholds, bad night times or timezones, unsorted dwell bands, invalid modes
and zero history capacity.

## Integration with Module 5

The engine accepts an actual `EventRecord` or its `to_dict()` mapping. The
processor also accepts a Module 5 `ClassificationResult`, an
`EventProcessingReport`, an event report dictionary, a list of events, a single
event JSON, or a path to a Module 5 JSON file.

```python
from config import EventClassificationConfig, RiskScoringConfig
from event_classification import EventClassifier, ObjectObservation
from risk_scoring import RiskEngine

# Module 5 classification (metadata only)
classifier = EventClassifier(EventClassificationConfig())
result = classifier.classify(observations, now=stream_end)

# Module 6 scoring
engine = RiskEngine(RiskScoringConfig(away_mode="away"))
for event in result.events:
    assessment = engine.assess(event)
    print(
        assessment.event_id,
        assessment.event_type,
        assessment.risk_score,
        assessment.risk_category.value,
        assessment.explanation,
    )
```

## Command line

From `ai-engine`, score a Module 5 event report:

```bat
python -m risk_scoring.risk_processor --events output\event_classification\reports\sample_events.json
python -m risk_scoring.risk_processor --events sample_events.json --away-mode away
python -m risk_scoring.risk_processor --events sample_events.json --weight NIGHT_TIME_PRESENCE=40
```

Default report output is
`output/risk_scoring/reports/<events-stem>_risk.json`. Use `--output PATH` to
change it.

Useful flags: `--away-mode`, `--weight EVENT=VALUE`, `--night-start`,
`--night-end`, `--timezone`, `--night-adjustment`, `--sensor-adjustment`,
`--repeated-adjustment`, `--repeated-window`, `--away-adjustment`,
`--package-delivered-adjustment`, `--package-removed-adjustment`,
`--duplicate-policy`, `--uncertainty-policy`, `--uncertainty-cap`,
`--uncertainty-reduction`, `--min-confidence`, `--max-score`, `--low-max`,
`--moderate-max`, `--high-max`, `--now`.

The CLI only reads and writes JSON metadata. It never opens an image or video.

## Running tests

From `ai-engine`:

```bat
..\.venv\Scripts\python.exe -m pytest tests\test_risk_config.py tests\test_risk_models.py tests\test_risk_rules.py tests\test_risk_engine.py tests\test_risk_history.py tests\test_risk_processor.py -q
```

Full project suite:

```bat
..\.venv\Scripts\python.exe -m pytest tests -q
```

Compile check:

```bat
..\.venv\Scripts\python.exe -m compileall -q risk_scoring config.py tests
```

## Limitations

- Scores are configurable heuristics, not scientifically calibrated
  probabilities or guarantees of danger.
- The base weights and adjustments are starting design values. Tune them only
  with labelled real doorway data and document the change.
- Module 5 exposes supporting sensor context as a Boolean flag and evidence
  lines, not full Module 4 agreement records. The processor can read optional
  agreement fields (`pir_state`, `mmwave_state`, `sensor_agreement`,
  `sensor_health`, `sensor_stale`) when present, but Module 5 does not currently
  write all of them to event metadata. Missing detail means no sensor
  adjustment.
- Package removal risk needs a real package-specific detector from Module 1.
  The default COCO model has no package class. Synthetic package records are
  used in tests.
- Risk history is in memory only and is lost on restart. Persistent storage is
  Module 8 work.
- The engine does not send alerts, control hardware or manage a dashboard. Those
  belong to later modules.
- There is no Raspberry Pi 4 latency measurement yet. The scoring code is pure
  standard-library Python with small bounded data structures, but measure it on
  the target hardware before quoting a latency number.
