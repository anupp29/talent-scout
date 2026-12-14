"""Demand, recency, and employer concentration analysis (pure code)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from statistics import median

from scout.schemas.brief import EmployerStat, Posting


@dataclass
class DemandStats:
    relevant_count: int
    within_7d_count: int
    within_7d_share: float
    within_14d_count: int
    within_14d_share: float
    within_30d_count: int
    within_30d_share: float
    median_age_days: float | None
    distinct_employers: int
    top_employers: list[EmployerStat]
    top_3_employer_share: float


def _parse_iso_datetime(raw: str | None) -> datetime | None:
    if not raw:
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def compute_demand_stats(
    relevant_postings: list[Posting],
    reference_now: datetime | None = None,
) -> DemandStats:
    """Compute posting recency and employer concentration from relevant postings."""
    n = len(relevant_postings)
    if n == 0:
        return DemandStats(
            relevant_count=0,
            within_7d_count=0,
            within_7d_share=0.0,
            within_14d_count=0,
            within_14d_share=0.0,
            within_30d_count=0,
            within_30d_share=0.0,
            median_age_days=None,
            distinct_employers=0,
            top_employers=[],
            top_3_employer_share=0.0,
        )

    now = reference_now or datetime.now(timezone.utc)
    ages_days: list[float] = []
    w7 = 0
    w14 = 0
    w30 = 0
    employer_counts: Counter[str] = Counter()

    for p in relevant_postings:
        dt = _parse_iso_datetime(p.created_at)
        if dt is not None:
            age = max(0.0, (now - dt).total_seconds() / 86400.0)
            ages_days.append(age)
            if age <= 7.0:
                w7 += 1
            if age <= 14.0:
                w14 += 1
            if age <= 30.0:
                w30 += 1

        comp = (p.company or "Unknown").strip() or "Unknown"
        employer_counts[comp] += 1

    # Exclude 'Unknown' from distinct employer count when measuring real employer diversity
    named_employers = {k: v for k, v in employer_counts.items() if k.lower() != "unknown"}
    distinct_employers = len(named_employers) if named_employers else len(employer_counts)

    ranked_employers = employer_counts.most_common(10)
    top_employers = [
        EmployerStat(name=name, count=cnt, share=round(cnt / n, 4))
        for name, cnt in ranked_employers
    ]
    top_3_count = sum(cnt for _, cnt in employer_counts.most_common(3))

    return DemandStats(
        relevant_count=n,
        within_7d_count=w7,
        within_7d_share=round(w7 / n, 4),
        within_14d_count=w14,
        within_14d_share=round(w14 / n, 4),
        within_30d_count=w30,
        within_30d_share=round(w30 / n, 4),
        median_age_days=round(float(median(ages_days)), 1) if ages_days else None,
        distinct_employers=distinct_employers,
        top_employers=top_employers,
        top_3_employer_share=round(top_3_count / n, 4),
    )
