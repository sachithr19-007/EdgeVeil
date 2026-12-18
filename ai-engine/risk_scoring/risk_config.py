"""Configuration re-export for EdgeVeil Module 6 risk scoring.

``RiskScoringConfig`` lives in the project ``config.py`` with the other module
configurations, so there is one configuration system and no duplicate class.
This module keeps the documented import path stable::

    from risk_scoring.risk_config import RiskScoringConfig
"""

from __future__ import annotations

from config import (
    DEFAULT_RISK_EVENT_BASE_WEIGHTS,
    DEFAULT_RISK_LOITERING_BANDS,
    RISK_AWAY_MODES,
    RISK_DUPLICATE_POLICIES,
    RISK_EVENT_TYPE_NAMES,
    RISK_SCORING_OUTPUT_DIR,
    RISK_UNCERTAINTY_POLICIES,
    RiskScoringConfig,
)

__all__ = [
    "DEFAULT_RISK_EVENT_BASE_WEIGHTS",
    "DEFAULT_RISK_LOITERING_BANDS",
    "RISK_AWAY_MODES",
    "RISK_DUPLICATE_POLICIES",
    "RISK_EVENT_TYPE_NAMES",
    "RISK_SCORING_OUTPUT_DIR",
    "RISK_UNCERTAINTY_POLICIES",
    "RiskScoringConfig",
]
