"""Confidence tag engine implementing Spec Section 9.2 thresholds."""

from __future__ import annotations

from scout.config import (
    HIGH_SALARY_DISCLOSED_MIN,
    HIGH_SALARY_DISCLOSURE_RATE_MIN,
    HIGH_SALARY_SPREAD_MAX,
    HIGH_SKILL_SHARE_MIN,
    HIGH_VOLUME_MIN,
    MEDIUM_SALARY_DISCLOSED_MIN,
    MEDIUM_SALARY_DISCLOSURE_RATE_MIN,
    MEDIUM_SKILL_SHARE_MIN,
    MEDIUM_VOLUME_MIN,
)
from scout.schemas.brief import ConfidenceLevel


def demand_confidence(relevant_count: int) -> ConfidenceLevel:
    if relevant_count >= HIGH_VOLUME_MIN:
        return "High"
    if relevant_count >= MEDIUM_VOLUME_MIN:
        return "Medium"
    return "Low"


def compensation_confidence(
    disclosed_count: int,
    disclosure_rate: float,
    spread: float | None,
) -> ConfidenceLevel:
    """Lowest tier triggered by sample size, disclosure rate, or IQR/median spread."""
    if disclosed_count < MEDIUM_SALARY_DISCLOSED_MIN or disclosure_rate < MEDIUM_SALARY_DISCLOSURE_RATE_MIN:
        return "Low"
    if (
        disclosed_count >= HIGH_SALARY_DISCLOSED_MIN
        and disclosure_rate >= HIGH_SALARY_DISCLOSURE_RATE_MIN
        and (spread is None or spread <= HIGH_SALARY_SPREAD_MAX)
    ):
        return "High"
    return "Medium"


def skills_confidence(relevant_count: int, top_skill_share: float) -> ConfidenceLevel:
    if relevant_count < MEDIUM_VOLUME_MIN or top_skill_share < MEDIUM_SKILL_SHARE_MIN:
        return "Low"
    if relevant_count >= HIGH_VOLUME_MIN and top_skill_share >= HIGH_SKILL_SHARE_MIN:
        return "High"
    return "Medium"
