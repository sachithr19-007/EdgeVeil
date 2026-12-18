"""Integration and processing pipeline for EdgeVeil Module 5.

Adapters turn outputs from Modules 1-4 into the small normalized records the
event classifier uses, so the rules never depend on internal module classes:

* Module 1 detections -> ``ObjectObservation`` (no track ID).
* Module 2 masked-frame/result -> ``PrivacyContext`` with the masked output
  path only. Raw paths are never read or stored.
* Module 3 tracking metadata / track observations -> ``ObjectObservation`` rows
  with track IDs, statuses and frame size.
* Module 4 fusion decision -> ``SensorContext`` including a freshness check.

Command line, from ``ai-engine``::

    python -m event_classification.event_processor --tracking output/tracking/json/sample_tracking.json
    python -m event_classification.event_processor --tracking tracking.json --fusion fusion_decision.json --privacy privacy.json
    python -m event_classification.event_processor --detections output/json/sample_detections.json

Only metadata is read and written. The pipeline never opens a video or image.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from config import EventClassificationConfig
from event_classification.event_classifier import EventClassifier
from event_classification.event_models import (
    ClassificationResult,
    EventRecord,
    ObjectObservation,
    PrivacyContext,
    SensorContext,
)
from event_classification.event_utils import (
    EventClassificationError,
    EventValidationError,
    ensure_aware,
    format_event_timestamp,
    parse_event_timestamp,
    utc_now,
    write_event_json,
)

LOGGER = logging.getLogger(__name__)

_MISSING = object()


# --------------------------------------------------------------------------- #
# Small mapping helpers
# --------------------------------------------------------------------------- #
def _read_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _read_nested(obj: Any, name: str, default: Any = None) -> Any:
    return _read_field(obj, name, default)


def _frame_size_from_pair(width: Any, height: Any) -> Optional[tuple[int, int]]:
    if width is None or height is None:
        return None
    try:
        w, h = int(width), int(height)
    except (TypeError, ValueError):
        return None
    if w <= 0 or h <= 0:
        return None
    return (w, h)


# --------------------------------------------------------------------------- #
# Adapters
# --------------------------------------------------------------------------- #
def observation_from_detection(
    detection: Any,
    frame_size: Optional[tuple[int, int]] = None,
    track_id: Optional[int] = None,
) -> ObjectObservation:
    """Convert one Module 1 ``Detection`` (or matching dict) to an observation."""
    if isinstance(detection, ObjectObservation):
        return detection
    if isinstance(detection, Mapping):
        payload = dict(detection)
    else:
        box = _read_field(detection, "bounding_box")
        if box is None:
            box = {
                "x1": _read_field(detection, "x1"),
                "y1": _read_field(detection, "y1"),
                "x2": _read_field(detection, "x2"),
                "y2": _read_field(detection, "y2"),
            }
        payload = {
            "object_class": _read_field(detection, "object_class"),
            "confidence": _read_field(detection, "confidence", 1.0),
            "bounding_box": box if not isinstance(box, (tuple, list)) else list(box),
            "timestamp": _read_field(detection, "timestamp"),
            "frame_number": _read_field(detection, "frame_number"),
        }
    if track_id is not None and payload.get("track_id") is None:
        payload["track_id"] = track_id
    return ObjectObservation.from_dict(payload, frame_size=frame_size)


def observations_from_detection_result(
    result: Any,
    frame_size: Optional[tuple[int, int]] = None,
) -> list[ObjectObservation]:
    """Convert a Module 1 image/video result or JSON dict into observations."""
    if isinstance(result, Mapping):
        detections = result.get("detections", [])
        width = result.get("image_width", result.get("video_width"))
        height = result.get("image_height", result.get("video_height"))
    else:
        detections = _read_field(result, "detections", []) or []
        width = _read_field(result, "image_width")
        height = _read_field(result, "image_height")
    if frame_size is None:
        frame_size = _frame_size_from_pair(width, height)
    return [
        observation_from_detection(detection, frame_size=frame_size)
        for detection in detections
    ]


def _track_observation_to_dict(row: Any) -> dict[str, Any]:
    if isinstance(row, Mapping):
        return dict(row)
    if hasattr(row, "to_dict"):
        data = row.to_dict()
        if isinstance(data, Mapping):
            return dict(data)
    return {
        "object_class": _read_field(row, "object_class"),
        "timestamp": _read_field(row, "timestamp"),
        "bounding_box": {
            "x1": _read_field(row, "x1"),
            "y1": _read_field(row, "y1"),
            "x2": _read_field(row, "x2"),
            "y2": _read_field(row, "y2"),
        },
        "confidence": _read_field(row, "confidence", 1.0),
        "track_id": _read_field(row, "track_id"),
        "frame_number": _read_field(row, "frame_number"),
        "track_status": _read_field(row, "track_status", "observed"),
    }


def observations_from_tracking_payload(
    payload: Any,
    frame_size: Optional[tuple[int, int]] = None,
) -> list[ObjectObservation]:
    """Convert Module 3 tracking metadata (dict or result object) to observations.

    A tracking payload must contain ``observations`` rows, as written by Module 3
    in ``<name>_tracking.json``.
    """
    rows: Any = None
    width = height = None

    if isinstance(payload, Mapping):
        rows = payload.get("observations")
        width = payload.get("image_width")
        height = payload.get("image_height")
    else:
        if hasattr(payload, "to_dict"):
            data = payload.to_dict()
            if isinstance(data, Mapping) and "observations" in data:
                rows = data.get("observations")
                width = data.get("image_width")
                height = data.get("image_height")
        if rows is None:
            direct = getattr(payload, "observations", None)
            if direct is not None:
                rows = [
                    row.to_dict() if hasattr(row, "to_dict") else row for row in direct
                ]
                width = getattr(payload, "image_width", None)
                height = getattr(payload, "image_height", None)

    if rows is None:
        raise EventValidationError(
            "Tracking payload has no 'observations' rows. Pass the Module 3 "
            "tracking metadata JSON (<name>_tracking.json)."
        )
    if not isinstance(rows, (list, tuple)):
        raise EventValidationError("Tracking payload 'observations' must be a list.")
    if frame_size is None:
        frame_size = _frame_size_from_pair(width, height)

    observations: list[ObjectObservation] = []
    for row in rows:
        data = _track_observation_to_dict(row)
        observations.append(ObjectObservation.from_dict(data, frame_size=frame_size))
    return observations


def observations_from_tracking_result(
    result: Any,
    frame_size: Optional[tuple[int, int]] = None,
) -> list[ObjectObservation]:
    """Convert a Module 3 result, a result dict or a metadata JSON path."""
    if isinstance(result, (str, Path)):
        path = Path(result)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise EventValidationError(
                f"Could not read tracking metadata {path}: {exc}"
            ) from exc
        except json.JSONDecodeError as exc:
            raise EventValidationError(
                f"Tracking metadata {path} is not valid JSON: {exc.msg}."
            ) from exc
        return observations_from_tracking_payload(payload, frame_size=frame_size)

    if isinstance(result, Mapping):
        return observations_from_tracking_payload(result, frame_size=frame_size)

    direct = getattr(result, "observations", None)
    if direct is not None:
        payload = {
            "observations": [
                row.to_dict() if hasattr(row, "to_dict") else row for row in direct
            ],
            "image_width": getattr(result, "image_width", None),
            "image_height": getattr(result, "image_height", None),
        }
        return observations_from_tracking_payload(payload, frame_size=frame_size)

    metadata_path = getattr(result, "metadata_path", None)
    if metadata_path:
        return observations_from_tracking_result(metadata_path, frame_size=frame_size)

    if hasattr(result, "to_dict"):
        data = result.to_dict()
        if isinstance(data, Mapping) and "observations" in data:
            return observations_from_tracking_payload(data, frame_size=frame_size)

    raise EventValidationError(
        "Could not find tracking observations on this result. Pass the tracking "
        "metadata JSON path or a dict with 'observations'."
    )


def _decision_payload(decision: Any) -> dict[str, Any]:
    if isinstance(decision, Mapping):
        return dict(decision)
    if hasattr(decision, "to_dict"):
        data = decision.to_dict()
        if isinstance(data, Mapping):
            return dict(data)
    payload: dict[str, Any] = {}
    for name in (
        "timestamp",
        "pir_state",
        "mmwave_state",
        "wake_camera",
        "action",
        "mode",
        "reason",
        "agreement",
        "confidence",
        "holding",
        "sensor_health",
        "sensor_age_ms",
    ):
        payload[name] = _read_field(decision, name)
    return payload


def sensor_context_from_decision(
    decision: Any,
    now: Optional[Any] = None,
    max_age_seconds: float = 5.0,
) -> SensorContext:
    """Convert a Module 4 ``FusionDecision`` or dict into fresh/stale context.

    A disconnected, timed-out, stale, invalid or too-old decision is marked
    ``fresh=False``. The classifier then ignores it and never creates an event
    from sensor data alone.
    """
    payload = _decision_payload(decision)
    raw_timestamp = payload.get("timestamp")
    if raw_timestamp is None:
        if now is not None:
            timestamp = parse_event_timestamp(now)
        else:
            raise EventValidationError("Fusion decision has no timestamp.")
    else:
        timestamp = parse_event_timestamp(raw_timestamp, "sensor timestamp")

    pir_state = str(payload.get("pir_state") or "unknown").strip().lower()
    mmwave_state = str(payload.get("mmwave_state") or "unknown").strip().lower()

    fresh = True
    stale_reason: Optional[str] = None
    health = payload.get("sensor_health") or []
    if isinstance(health, (list, tuple)):
        for entry in health:
            status = _read_field(entry, "status")
            if status is None:
                continue
            status_text = str(status).strip().lower()
            if status_text and status_text != "ok":
                sensor_name = _read_field(entry, "sensor") or "sensor"
                fresh = False
                stale_reason = f"sensor_{sensor_name}_{status_text}"
                break

    age_ms = payload.get("sensor_age_ms")
    if fresh and age_ms is not None:
        try:
            if float(age_ms) > float(max_age_seconds) * 1000.0:
                fresh = False
                stale_reason = "sensor_reading_stale"
        except (TypeError, ValueError):
            fresh = False
            stale_reason = "sensor_age_invalid"

    if fresh and now is not None:
        age = (parse_event_timestamp(now) - timestamp).total_seconds()
        if age > float(max_age_seconds):
            fresh = False
            stale_reason = "sensor_decision_older_than_max_age"
        elif age < -float(max_age_seconds):
            fresh = False
            stale_reason = "sensor_decision_in_future"

    agreement_raw = payload.get("agreement")
    agreement: Optional[bool]
    if isinstance(agreement_raw, bool):
        agreement = agreement_raw
    else:
        agreement = None

    try:
        confidence = float(payload.get("confidence") or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0

    return SensorContext(
        timestamp=timestamp,
        pir_state=pir_state,
        mmwave_state=mmwave_state,
        wake_camera=bool(payload.get("wake_camera", False)),
        action=str(payload.get("action") or ""),
        mode=str(payload.get("mode") or ""),
        reason=str(payload.get("reason") or ""),
        agreement=agreement,
        confidence=confidence,
        holding=bool(payload.get("holding", False)),
        fresh=fresh,
        stale_reason=stale_reason,
    )


def privacy_context_from_result(result: Any) -> PrivacyContext:
    """Convert a Module 2 masked result or report to a privacy context.

    Only ``masked_image_path`` and ``masked_video_path`` are read. Raw input
    paths such as ``image_path`` or ``video_path`` are never read or stored.
    """
    if isinstance(result, Mapping):
        payload = result
        status = payload.get("privacy_status", "unknown")
        faces = payload.get("faces_detected", 0) or 0
        masked = (
            payload.get("masked_image_path")
            or payload.get("masked_video_path")
            or payload.get("masked_preview_path")
        )
    else:
        if hasattr(result, "to_dict"):
            data = result.to_dict()
            if isinstance(data, Mapping):
                status = data.get("privacy_status", "unknown")
                faces = data.get("faces_detected", 0) or 0
                masked = (
                    data.get("masked_image_path")
                    or data.get("masked_video_path")
                    or data.get("masked_preview_path")
                )
            else:
                status = _read_field(result, "privacy_status", "unknown")
                faces = _read_field(result, "faces_detected", 0) or 0
                masked = _read_field(result, "masked_image_path") or _read_field(
                    result, "masked_video_path"
                )
        else:
            status = _read_field(result, "privacy_status", "unknown")
            faces = _read_field(result, "faces_detected", 0) or 0
            masked = _read_field(result, "masked_image_path") or _read_field(
                result, "masked_video_path"
            )
    return PrivacyContext(
        privacy_status=str(status or "unknown"),
        masked_preview_path=str(masked) if masked else None,
        faces_detected=int(faces),
    )


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class EventProcessingReport:
    """Result of processing a tracking or detection payload."""

    timestamp: str
    events: tuple[EventRecord, ...]
    status: str
    package_detection_status: str
    sensor_context: str
    privacy_status: Optional[str]
    observations: int
    frames_processed: int
    latency_ms: float
    reasons: tuple[str, ...] = ()
    evidence: tuple[str, ...] = ()
    frames: tuple[ClassificationResult, ...] = ()

    @property
    def event_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for event in self.events:
            key = event.event_type.value
            counts[key] = counts.get(key, 0) + 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "event_classification",
            "timestamp": self.timestamp,
            "status": self.status,
            "event_count": len(self.events),
            "event_counts": self.event_counts,
            "events": [event.to_dict() for event in self.events],
            "reasons": list(self.reasons),
            "evidence": list(self.evidence),
            "package_detection_status": self.package_detection_status,
            "sensor_context": self.sensor_context,
            "privacy_status": self.privacy_status,
            "observations": int(self.observations),
            "frames_processed": int(self.frames_processed),
            "latency_ms": round(float(self.latency_ms), 3),
            "frame_results": [
                {
                    "timestamp": frame.timestamp,
                    "status": frame.status,
                    "event_count": len(frame.events),
                    "reasons": list(frame.reasons),
                }
                for frame in self.frames
            ],
        }


# --------------------------------------------------------------------------- #
# Processor
# --------------------------------------------------------------------------- #
class EventProcessor:
    """High-level entry point: adapters, classifier and report output."""

    def __init__(
        self,
        config: Optional[EventClassificationConfig] = None,
        classifier: Optional[EventClassifier] = None,
    ) -> None:
        self.config = config or EventClassificationConfig.from_env()
        self.classifier = classifier or EventClassifier(self.config)

    def reset(self) -> None:
        self.classifier.reset()

    def process_frame(
        self,
        observations: Sequence[ObjectObservation],
        timestamp: Optional[Any] = None,
        sensor_context: Optional[SensorContext] = None,
        privacy_context: Optional[PrivacyContext] = None,
    ) -> ClassificationResult:
        return self.classifier.classify_frame(
            observations,
            timestamp=timestamp,
            sensor_context=sensor_context,
            privacy_context=privacy_context,
        )

    def process_observations(
        self,
        observations: Sequence[ObjectObservation],
        now: Optional[Any] = None,
        sensor_context: Optional[SensorContext] = None,
        privacy_context: Optional[PrivacyContext] = None,
    ) -> ClassificationResult:
        return self.classifier.classify(
            observations,
            now=now,
            sensor_context=sensor_context,
            privacy_context=privacy_context,
        )

    def _run(
        self,
        observations: Sequence[ObjectObservation],
        fusion_decision: Any = None,
        privacy_result: Any = None,
        now: Optional[Any] = None,
        max_age_seconds: Optional[float] = None,
    ) -> EventProcessingReport:
        started = time.perf_counter()
        observation_list = list(observations)

        sensor_context: Optional[SensorContext] = None
        if fusion_decision is not None:
            adapter_now = parse_event_timestamp(now) if now is not None else (
                max((obs.timestamp for obs in observation_list), default=None)
            )
            sensor_context = sensor_context_from_decision(
                fusion_decision,
                now=adapter_now,
                max_age_seconds=(
                    self.config.sensor_max_age_seconds
                    if max_age_seconds is None
                    else float(max_age_seconds)
                ),
            )
        privacy_context: Optional[PrivacyContext] = None
        if privacy_result is not None:
            privacy_context = privacy_context_from_result(privacy_result)

        parsed_now = parse_event_timestamp(now) if now is not None else None
        frame_results = self.classifier.classify_frames(
            observation_list,
            now=parsed_now,
            sensor_context=sensor_context,
            privacy_context=privacy_context,
        )
        if parsed_now is not None:
            moment = parsed_now
        elif observation_list:
            moment = max(obs.timestamp for obs in observation_list)
        elif sensor_context is not None:
            moment = sensor_context.timestamp
        else:
            moment = utc_now()
        combined = self.classifier.combine_results(frame_results, moment)
        latency_ms = (time.perf_counter() - started) * 1000.0

        return EventProcessingReport(
            timestamp=combined.timestamp,
            events=combined.events,
            status=combined.status,
            package_detection_status=combined.package_detection_status,
            sensor_context=combined.sensor_context,
            privacy_status=combined.privacy_status,
            observations=len(observation_list),
            frames_processed=len(frame_results),
            latency_ms=latency_ms,
            reasons=combined.reasons,
            evidence=combined.evidence,
            frames=tuple(frame_results),
        )

    def process_tracking_payload(
        self,
        payload: Any,
        fusion_decision: Any = None,
        privacy_result: Any = None,
        now: Optional[Any] = None,
        max_age_seconds: Optional[float] = None,
    ) -> EventProcessingReport:
        observations = observations_from_tracking_payload(payload)
        return self._run(
            observations,
            fusion_decision=fusion_decision,
            privacy_result=privacy_result,
            now=now,
            max_age_seconds=max_age_seconds,
        )

    def process_tracking_result(
        self,
        result: Any,
        fusion_decision: Any = None,
        privacy_result: Any = None,
        now: Optional[Any] = None,
        max_age_seconds: Optional[float] = None,
    ) -> EventProcessingReport:
        observations = observations_from_tracking_result(result)
        return self._run(
            observations,
            fusion_decision=fusion_decision,
            privacy_result=privacy_result,
            now=now,
            max_age_seconds=max_age_seconds,
        )

    def process_detection_payload(
        self,
        payload: Any,
        fusion_decision: Any = None,
        privacy_result: Any = None,
        now: Optional[Any] = None,
        max_age_seconds: Optional[float] = None,
    ) -> EventProcessingReport:
        observations = observations_from_detection_result(payload)
        return self._run(
            observations,
            fusion_decision=fusion_decision,
            privacy_result=privacy_result,
            now=now,
            max_age_seconds=max_age_seconds,
        )

    def write_report(self, report: EventProcessingReport, output_path: str | Path) -> Path:
        return write_event_json(output_path, report.to_dict())


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def _load_json_file(path: Path, label: str) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise EventClassificationError(f"Could not read {label} file {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise EventValidationError(f"{label} file {path} is not valid JSON: {exc.msg}.") from exc


def _parse_zone_argument(value: str) -> tuple[float, float, float, float]:
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != 4:
        raise ValueError("--zone must be four numbers like 0.25,0.2,0.75,0.95.")
    numbers = tuple(float(part) for part in parts)
    return numbers  # type: ignore[return-value]


def _parse_class_argument(value: str) -> tuple[str, ...]:
    text = value.strip().lower()
    if text in {"none", "-"}:
        return ()
    return tuple(part.strip() for part in text.split(",") if part.strip())


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Classify EdgeVeil events from Module 3 tracking metadata or Module 1 "
            "detections. Events are metadata only; no frames are read or written."
        )
    )
    parser.add_argument("--tracking", type=Path, default=None, help="Module 3 tracking JSON.")
    parser.add_argument("--detections", type=Path, default=None, help="Module 1 detection JSON.")
    parser.add_argument("--fusion", type=Path, default=None, help="Module 4 fusion decision JSON.")
    parser.add_argument("--privacy", type=Path, default=None, help="Module 2 privacy report JSON.")
    parser.add_argument("--output", type=Path, default=None, help="Event report JSON path.")
    parser.add_argument("--now", default=None, help="Optional stream end time, ISO 8601 UTC.")
    parser.add_argument("--night-start", default=None, help="Night start HH:MM.")
    parser.add_argument("--night-end", default=None, help="Night end HH:MM.")
    parser.add_argument("--timezone", default=None, help="Timezone name or offset.")
    parser.add_argument("--loiter", type=float, default=None, help="Loitering threshold in seconds.")
    parser.add_argument("--visitor-dwell", type=float, default=None, help="Visitor dwell threshold in seconds.")
    parser.add_argument("--package-confirm", type=float, default=None, help="Package confirmation seconds.")
    parser.add_argument("--package-timeout", type=float, default=None, help="Package disappearance timeout in seconds.")
    parser.add_argument("--dedup-window", type=float, default=None, help="Event deduplication window in seconds.")
    parser.add_argument("--zone", default=None, help="Doorstep zone x1,y1,x2,y2.")
    parser.add_argument("--zone-id", default=None, help="Doorstep zone ID.")
    parser.add_argument("--zone-pixel", action="store_true", help="Treat --zone values as pixels.")
    parser.add_argument("--package-classes", default=None, help="Comma-separated package classes, or none.")
    parser.add_argument("--min-conf", type=float, default=None, help="Minimum detection confidence.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if args.tracking is None and args.detections is None:
        parser.error("Provide --tracking PATH or --detections PATH.")
    if args.tracking is not None and args.detections is not None:
        parser.error("Provide only one of --tracking or --detections.")

    try:
        overrides: dict[str, Any] = {}
        if args.night_start is not None:
            overrides["night_start"] = args.night_start
        if args.night_end is not None:
            overrides["night_end"] = args.night_end
        if args.timezone is not None:
            overrides["timezone"] = args.timezone
        if args.loiter is not None:
            overrides["loitering_threshold_seconds"] = args.loiter
        if args.visitor_dwell is not None:
            overrides["visitor_dwell_threshold_seconds"] = args.visitor_dwell
        if args.package_confirm is not None:
            overrides["package_confirmation_seconds"] = args.package_confirm
        if args.package_timeout is not None:
            overrides["package_disappearance_timeout_seconds"] = args.package_timeout
        if args.dedup_window is not None:
            overrides["event_dedup_window_seconds"] = args.dedup_window
        if args.zone is not None:
            overrides["doorstep_zone"] = _parse_zone_argument(args.zone)
        if args.zone_id is not None:
            overrides["doorstep_zone_id"] = args.zone_id
        if args.zone_pixel:
            overrides["doorstep_zone_normalized"] = False
        if args.package_classes is not None:
            overrides["package_class_names"] = _parse_class_argument(args.package_classes)
        if args.min_conf is not None:
            overrides["min_detection_confidence"] = args.min_conf
        base_config = EventClassificationConfig.from_env()
        config = replace(base_config, **overrides) if overrides else base_config

        tracking_payload = (
            _load_json_file(args.tracking, "tracking") if args.tracking else None
        )
        detection_payload = (
            _load_json_file(args.detections, "detection") if args.detections else None
        )
        fusion_payload = (
            _load_json_file(args.fusion, "fusion") if args.fusion else None
        )
        privacy_payload = (
            _load_json_file(args.privacy, "privacy") if args.privacy else None
        )

        processor = EventProcessor(config)
        if tracking_payload is not None:
            report = processor.process_tracking_payload(
                tracking_payload,
                fusion_decision=fusion_payload,
                privacy_result=privacy_payload,
                now=args.now,
            )
            stem = args.tracking.stem
        else:
            report = processor.process_detection_payload(
                detection_payload,
                fusion_decision=fusion_payload,
                privacy_result=privacy_payload,
                now=args.now,
            )
            stem = args.detections.stem
        target = (
            args.output
            if args.output is not None
            else config.report_output_dir / f"{stem}_events.json"
        )
        written = processor.write_report(report, target)
        print(
            f"Events: {len(report.events)} in {report.frames_processed} frame(s), "
            f"{report.observations} observation(s)."
        )
        for event in report.events:
            print(
                f"  {event.event_type.value} {event.start_timestamp} -> "
                f"{event.end_timestamp} conf={event.confidence:.2f} "
                f"tracks={list(event.track_ids)} status={event.status.value}"
            )
        print(f"Package detection: {report.package_detection_status}")
        print(f"Event report: {written}")
    except EventClassificationError as exc:
        LOGGER.error("%s", exc)
        return 1
    except ValueError as exc:
        LOGGER.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
