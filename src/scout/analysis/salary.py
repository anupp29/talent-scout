"""Deterministic salary classification, normalisation, FX conversion, and quartile stats."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median
from typing import Sequence

from scout.config import (
    FX_AS_OF,
    FX_PER_USD,
    MARKETS,
    MarketConfig,
    SALARY_IQR_OUTLIER_FACTOR,
    SALARY_PERIOD_MULTIPLIERS,
)
from scout.schemas.brief import Posting


@dataclass
class SalaryStats:
    disclosed_count: int
    predicted_only_count: int
    unclassifiable_count: int
    outliers_excluded: int
    single_bound_count: int
    disclosure_rate: float
    currency: str
    period: str
    p25: float | None
    median: float | None
    p75: float | None
    spread: float | None
    fx_converted: bool
    fx_note: str | None
    salary_posting_ids: list[str]


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    """Linear-interpolation percentile matching numpy/statistics inclusive method."""
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("Cannot compute percentile of empty sequence")
    if n == 1:
        return float(sorted_vals[0])
    pos = (n - 1) * pct
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def classify_period(amount: float, market: MarketConfig) -> str | None:
    """Classify salary period from magnitude against per-market plausibility bands."""
    if amount <= 0:
        return None
    if amount <= market.hourly_max:
        return "hourly"
    if amount <= market.daily_max:
        return "daily"
    if amount <= market.weekly_max:
        return "weekly"
    if amount <= market.monthly_max:
        return "monthly"
    if market.annual_min <= amount <= market.annual_max:
        return "annual"
    return None


def convert_currency(amount: float, from_currency: str, to_currency: str) -> tuple[float, bool]:
    """Convert amount using the dated static FX table; returns (converted_amount, did_convert)."""
    src = from_currency.upper()
    dst = to_currency.upper()
    if src == dst:
        return amount, False
    if src not in FX_PER_USD or dst not in FX_PER_USD:
        return amount, False
    usd_val = amount / FX_PER_USD[src]
    return usd_val * FX_PER_USD[dst], True


def compute_salary_stats(
    relevant_postings: list[Posting],
    country_code: str,
    target_currency: str | None = None,
) -> SalaryStats:
    """Compute compensation metrics strictly from real, employer-disclosed salaries."""
    market = MARKETS.get(country_code.lower(), MARKETS["us"])
    out_currency = (target_currency or market.currency).upper()

    if not relevant_postings:
        return SalaryStats(
            disclosed_count=0,
            predicted_only_count=0,
            unclassifiable_count=0,
            outliers_excluded=0,
            single_bound_count=0,
            disclosure_rate=0.0,
            currency=out_currency,
            period="annual",
            p25=None,
            median=None,
            p75=None,
            spread=None,
            fx_converted=False,
            fx_note=None,
            salary_posting_ids=[],
        )

    predicted_only = 0
    unclassifiable = 0
    single_bound = 0
    annual_pairs: list[tuple[str, float]] = []
    did_fx = False

    for p in relevant_postings:
        has_min = p.salary_min is not None and p.salary_min > 0
        has_max = p.salary_max is not None and p.salary_max > 0
        if not has_min and not has_max:
            continue
        if p.salary_is_predicted:
            predicted_only += 1
            continue

        if has_min and has_max:
            raw_mid = (float(p.salary_min) + float(p.salary_max)) / 2.0  # type: ignore[arg-type]
        else:
            single_bound += 1
            raw_mid = float(p.salary_min if has_min else p.salary_max)  # type: ignore[arg-type]

        src_curr = (p.salary_currency or market.currency).upper()
        src_market = next((m for m in MARKETS.values() if m.currency == src_curr), market)
        period = classify_period(raw_mid, src_market)
        if period is None:
            unclassifiable += 1
            continue

        annual_local = raw_mid * SALARY_PERIOD_MULTIPLIERS[period]
        annual_target, converted = convert_currency(annual_local, src_curr, out_currency)
        if converted:
            did_fx = True
        annual_pairs.append((p.id, annual_target))

    disclosed_count = len(annual_pairs)
    disclosure_rate = round(disclosed_count / len(relevant_postings), 4)

    fx_note = None
    if did_fx:
        fx_note = (
            f"Converted from {market.currency} to {out_currency} using static FX table "
            f"(as of {FX_AS_OF}; approximate)."
        )
    elif out_currency != market.currency and disclosed_count == 0:
        out_currency = market.currency

    if disclosed_count == 0:
        return SalaryStats(
            disclosed_count=0,
            predicted_only_count=predicted_only,
            unclassifiable_count=unclassifiable,
            outliers_excluded=0,
            single_bound_count=single_bound,
            disclosure_rate=0.0,
            currency=out_currency,
            period="annual",
            p25=None,
            median=None,
            p75=None,
            spread=None,
            fx_converted=did_fx,
            fx_note=fx_note,
            salary_posting_ids=[],
        )

    # Sort values and apply Tukey 1.5*IQR outlier fence when sample >= 4
    annual_pairs.sort(key=lambda pair: pair[1])
    vals = [v for _, v in annual_pairs]
    outliers_excluded = 0

    if len(vals) >= 4:
        q1_raw = _percentile(vals, 0.25)
        q3_raw = _percentile(vals, 0.75)
        iqr_raw = q3_raw - q1_raw
        if iqr_raw > 0:
            low_fence = q1_raw - SALARY_IQR_OUTLIER_FACTOR * iqr_raw
            high_fence = q3_raw + SALARY_IQR_OUTLIER_FACTOR * iqr_raw
            filtered = [(pid, v) for pid, v in annual_pairs if low_fence <= v <= high_fence]
            if filtered:
                outliers_excluded = len(annual_pairs) - len(filtered)
                annual_pairs = filtered
                vals = [v for _, v in annual_pairs]

    p25 = round(_percentile(vals, 0.25), 0)
    med = round(float(median(vals)), 0)
    p75 = round(_percentile(vals, 0.75), 0)
    spread = round((p75 - p25) / med, 4) if med > 0 else None

    return SalaryStats(
        disclosed_count=disclosed_count,
        predicted_only_count=predicted_only,
        unclassifiable_count=unclassifiable,
        outliers_excluded=outliers_excluded,
        single_bound_count=single_bound,
        disclosure_rate=disclosure_rate,
        currency=out_currency,
        period="annual",
        p25=p25,
        median=med,
        p75=p75,
        spread=spread,
        fx_converted=did_fx,
        fx_note=fx_note,
        salary_posting_ids=[pid for pid, _ in annual_pairs],
    )
