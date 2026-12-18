"""Publish Module 5 events and Module 6 risk alerts over MQTT (Module 9).

Event metadata is validated with Module 5 and risk assessments with Module 6
before publishing. Raw frames and unmasked images are rejected by the shared
metadata checks and by the message encoder.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from config import MqttConfig
from database.validation import MetadataValidationError, validate_event_payload
from event_classification.event_models import EventRecord
from event_classification.event_utils import EventValidationError
from mqtt.messages import (
    MqttMessageError,
    build_detection_event_message,
    build_risk_alert_message,
)
from mqtt.topics import MqttTopics
from risk_scoring.risk_models import RiskAssessment

ALERT_CATEGORIES: frozenset[str] = frozenset({"HIGH", "CRITICAL"})


class EventRiskPublisher:
    """Build validated MQTT messages for events and risk alerts."""

    def __init__(
        self,
        client: Any,
        topics: MqttTopics,
        config: Optional[MqttConfig] = None,
    ) -> None:
        self.client = client
        self.topics = topics
        self.config = config or getattr(client, "config", None) or MqttConfig()

    @staticmethod
    def _coerce_event(event: EventRecord | Mapping[str, Any]) -> EventRecord:
        if isinstance(event, EventRecord):
            record = event
        elif isinstance(event, Mapping):
            try:
                validate_event_payload(event)
            except MetadataValidationError as exc:
                raise MqttMessageError(str(exc)) from exc
            try:
                record = EventRecord.from_dict(event)
            except EventValidationError as exc:
                raise MqttMessageError(str(exc)) from exc
        else:
            raise MqttMessageError(
                f"event must be an EventRecord or mapping, got {type(event).__name__}."
            )
        try:
            validate_event_payload(record.to_dict())
        except MetadataValidationError as exc:
            raise MqttMessageError(str(exc)) from exc
        return record

    @staticmethod
    def _coerce_assessment(
        assessment: RiskAssessment | Mapping[str, Any]
    ) -> RiskAssessment:
        if isinstance(assessment, RiskAssessment):
            return assessment
        if isinstance(assessment, Mapping):
            try:
                validate_event_payload(assessment)
            except MetadataValidationError as exc:
                raise MqttMessageError(str(exc)) from exc
            try:
                return RiskAssessment.from_dict(assessment)
            except Exception as exc:
                raise MqttMessageError(str(exc)) from exc
        raise MqttMessageError(
            "assessment must be a RiskAssessment or mapping, "
            f"got {type(assessment).__name__}."
        )

    def publish_risk_alert(self, assessment: RiskAssessment | Mapping[str, Any]) -> list[str]:
        """Publish a risk alert only for HIGH and CRITICAL assessments."""
        record = self._coerce_assessment(assessment)
        if record.risk_category.value not in ALERT_CATEGORIES:
            return []
        payload = build_risk_alert_message(record)
        self.client.publish(
            self.topics.risk_alerts,
            payload,
            qos=self.config.qos,
        )
        return [self.topics.risk_alerts]

    def publish_event(
        self,
        event: EventRecord | Mapping[str, Any],
        assessment: Optional[RiskAssessment | Mapping[str, Any]] = None,
    ) -> list[str]:
        """Publish event metadata and, when high risk, its risk alert."""
        record = self._coerce_event(event)
        payload = build_detection_event_message(record)
        self.client.publish(self.topics.events, payload, qos=self.config.qos)
        published = [self.topics.events]
        if assessment is not None:
            risk = self._coerce_assessment(assessment)
            if risk.event_id != record.event_id:
                raise MqttMessageError(
                    f"Risk assessment event_id {risk.event_id!r} does not match "
                    f"event {record.event_id!r}."
                )
            published.extend(self.publish_risk_alert(risk))
        return published

    publish_event_and_risk = publish_event
