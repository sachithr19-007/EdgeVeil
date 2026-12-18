"""EdgeVeil Module 7: Flask backend REST API.

The API stores and returns metadata only. It integrates with Module 5 event
records and Module 6 risk scoring. Raw camera frames are never accepted, stored
or sent.

Public interface::

    from api import create_app, EventStore
    from config import ApiConfig

    app = create_app(ApiConfig(host="127.0.0.1", port=5000))
    app.run(host=app.config["EDGEVEIL_API_CONFIG"].host, port=5000)

No database persistence and no MQTT are included here.
"""

from api.api_store import DuplicateEventError, EventStore
from api.api_validation import ApiValidationError, validate_event_payload
from api.app import create_app

__all__ = [
    "ApiValidationError",
    "DuplicateEventError",
    "EventStore",
    "create_app",
    "validate_event_payload",
]
