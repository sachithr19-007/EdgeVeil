"""EdgeVeil Module 5: rule-based event classification.

The module classifies meaningful entryway activity from Module 1 detections,
Module 3 track histories, Module 4 sensor-fusion decisions and Module 2 privacy
status. It uses deterministic Python rules, not a trained model or an LLM.

Public interface::

    from config import EventClassificationConfig
    from event_classification import EventClassifier, ObjectObservation

    classifier = EventClassifier(EventClassificationConfig())
    result = classifier.classify(observations, now=timestamp)
    for event in result.events:
        print(event.event_type.value, event.confidence, event.evidence)

Events carry metadata only. Raw frames are never stored, logged or sent. An
optional visual preview path must be a Module 2 masked output.

Lazy imports keep ``python -m event_classification.event_processor`` free of
import warnings.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from event_classification.event_classifier import EventClassifier
from event_classification.event_models import (
    ClassificationResult,
    EventCandidate,
    EventRecord,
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
from event_classification.event_rules import (
    CONF_LOITER_BASE,
    CONF_NIGHT_BASE,
    CONF_PACKAGE_CONFIRM_BONUS,
    CONF_PACKAGE_DELIVERED_BASE,
    CONF_PACKAGE_DISAPPEAR_BONUS,
    CONF_PACKAGE_REMOVED_BASE,
    CONF_PRIVACY_BONUS,
    CONF_SENSOR_BONUS,
    CONF_TRACK_BONUS,
    CONF_UNKNOWN_BASE,
    CONF_VISITOR_BASE,
    DoorstepZone,
    EventRuleEngine,
    MAX_RULE_CONFIDENCE,
)
from event_classification.event_utils import (
    EventClassificationError,
    EventValidationError,
)
from event_classification.package_state_manager import (
    PACKAGE_CONFIRMED,
    PACKAGE_REMOVED,
    PACKAGE_TENTATIVE,
    PackageState,
    PackageStateManager,
)
from event_classification.person_activity_manager import (
    PersonActivityManager,
    PersonPresence,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from event_classification.event_processor import (
        EventProcessingReport,
        EventProcessor,
        observation_from_detection,
        observations_from_detection_result,
        observations_from_tracking_payload,
        observations_from_tracking_result,
        privacy_context_from_result,
        sensor_context_from_decision,
    )

_PROCESSOR_NAMES = frozenset(
    {
        "EventProcessingReport",
        "EventProcessor",
        "observation_from_detection",
        "observations_from_detection_result",
        "observations_from_tracking_payload",
        "observations_from_tracking_result",
        "privacy_context_from_result",
        "sensor_context_from_decision",
        "write_event_json",
    }
)


def __getattr__(name: str) -> Any:
    if name in _PROCESSOR_NAMES:
        module = import_module("event_classification.event_processor")
        if name == "write_event_json":
            module = import_module("event_classification.event_utils")
        return getattr(module, name)
    raise AttributeError(f"module 'event_classification' has no attribute {name!r}")


__all__ = [
    "CONF_LOITER_BASE",
    "CONF_NIGHT_BASE",
    "CONF_PACKAGE_CONFIRM_BONUS",
    "CONF_PACKAGE_DELIVERED_BASE",
    "CONF_PACKAGE_DISAPPEAR_BONUS",
    "CONF_PACKAGE_REMOVED_BASE",
    "CONF_PRIVACY_BONUS",
    "CONF_SENSOR_BONUS",
    "CONF_TRACK_BONUS",
    "CONF_UNKNOWN_BASE",
    "CONF_VISITOR_BASE",
    "ClassificationResult",
    "DoorstepZone",
    "EventCandidate",
    "EventClassificationError",
    "EventClassifier",
    "EventProcessingReport",
    "EventProcessor",
    "EventRecord",
    "EventRuleEngine",
    "EventStatus",
    "EventType",
    "EventValidationError",
    "MAX_RULE_CONFIDENCE",
    "ObjectObservation",
    "PACKAGE_CONFIRMED",
    "PACKAGE_REMOVED",
    "PACKAGE_STATUS_AVAILABLE",
    "PACKAGE_STATUS_INSUFFICIENT",
    "PACKAGE_STATUS_UNSUPPORTED",
    "PACKAGE_TENTATIVE",
    "PackageState",
    "PackageStateManager",
    "PersonActivityManager",
    "PersonPresence",
    "PrivacyContext",
    "SensorContext",
    "SupportingContext",
    "observation_from_detection",
    "observations_from_detection_result",
    "observations_from_tracking_payload",
    "observations_from_tracking_result",
    "privacy_context_from_result",
    "sensor_context_from_decision",
    "write_event_json",
]
