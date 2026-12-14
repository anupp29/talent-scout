"""Deterministic hiring outlook scoring (Spec Section 8.8)."""

from __future__ import annotations

from scout.config import (
    DEMAND_HIGH_MIN_EMPLOYERS,
    DEMAND_HIGH_MIN_POSTINGS,
    DEMAND_MED_MIN_EMPLOYERS,
    DEMAND_MED_MIN_POSTINGS,
    STRINGENCY_HIGH_MIN_SENIOR_SHARE,
    STRINGENCY_HIGH_MIN_SKILLS,
    STRINGENCY_LOW_MAX_SENIOR_SHARE,
    STRINGENCY_LOW_MAX_SKILLS,
)
from scout.schemas.brief import OutlookLabel


def score_hiring_outlook(
    relevant_count: int,
    distinct_employers: int,
    median_skills_per_posting: float,
    senior_share: float,
) -> tuple[int, int, OutlookLabel]:
    """Compute (demand_pressure_score, stringency_score, outlook_label) deterministically."""
    if relevant_count >= DEMAND_HIGH_MIN_POSTINGS and distinct_employers >= DEMAND_HIGH_MIN_EMPLOYERS:
        demand_score = 2
    elif relevant_count >= DEMAND_MED_MIN_POSTINGS and distinct_employers >= DEMAND_MED_MIN_EMPLOYERS:
        demand_score = 1
    else:
        demand_score = 0

    if median_skills_per_posting >= STRINGENCY_HIGH_MIN_SKILLS or senior_share >= STRINGENCY_HIGH_MIN_SENIOR_SHARE:
        stringency_score = 2
    elif median_skills_per_posting < STRINGENCY_LOW_MAX_SKILLS and senior_share < STRINGENCY_LOW_MAX_SENIOR_SHARE:
        stringency_score = 0
    else:
        stringency_score = 1

    total = demand_score + stringency_score
    if total >= 4:
        label: OutlookLabel = "Hard to fill"
    elif total >= 2:
        label = "Competitive"
    else:
        label = "Favourable"

    return demand_score, stringency_score, label
