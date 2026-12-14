"""Node 13: compute_metrics — pure-code aggregation across all dimensions."""

from __future__ import annotations

from typing import Any

from scout.analysis.confidence import compensation_confidence, demand_confidence, skills_confidence
from scout.analysis.csm import compute_title_and_csm_signals
from scout.analysis.demand import compute_demand_stats
from scout.analysis.outlook import score_hiring_outlook
from scout.analysis.salary import compute_salary_stats
from scout.analysis.skills import compute_skill_stats
from scout.schemas.brief import Metrics
from scout.state.models import ScoutState


def compute_metrics_node(state: ScoutState) -> dict[str, Any]:
    """Compute all statistics purely in Python from deduplicated, relevant postings."""
    postings = state.get("postings") or []
    extractions = state.get("extractions") or {}
    dedupe_stats = state.get("dedupe_stats")
    market = state["market"]
    resolved = state["resolved_request"]

    relevant_postings = [p for p in postings if p.id in extractions and extractions[p.id].relevant]
    relevant_extractions = [extractions[p.id] for p in relevant_postings]

    demand = compute_demand_stats(relevant_postings)
    salary = compute_salary_stats(
        relevant_postings,
        country_code=market.country_code,
        target_currency=resolved.currency,
    )
    top_skills, med_skills, senior_share = compute_skill_stats(relevant_extractions)
    top_titles, suggested_title, suggested_title_count, csm_signals = compute_title_and_csm_signals(
        relevant_postings,
        disclosure_rate=salary.disclosure_rate,
        top_3_employer_share=demand.top_3_employer_share,
        within_7d_share=demand.within_7d_share,
    )

    top_skill_share = top_skills[0].share if top_skills else 0.0
    d_conf = demand_confidence(demand.relevant_count)
    c_conf = compensation_confidence(salary.disclosed_count, salary.disclosure_rate, salary.spread)
    s_conf = skills_confidence(demand.relevant_count, top_skill_share)

    demand_score, stringency_score, outlook_label = score_hiring_outlook(
        relevant_count=demand.relevant_count,
        distinct_employers=demand.distinct_employers,
        median_skills_per_posting=med_skills,
        senior_share=senior_share,
    )

    conversions: list[str] = []
    if salary.fx_note:
        conversions.append(salary.fx_note)
    if salary.disclosed_count > 0:
        conversions.append("All disclosed salaries normalised to annual figures (hourly*2080, daily*260, weekly*52, monthly*12).")

    analysed_count = len(extractions)
    metrics = Metrics(
        api_total_matches=state.get("api_total_matches"),
        postings_fetched=dedupe_stats.total_raw if dedupe_stats else len(postings),
        postings_deduped=dedupe_stats.unique_count if dedupe_stats else len(postings),
        postings_analysed=analysed_count,
        relevant_count=demand.relevant_count,
        duplicate_rate=dedupe_stats.duplicate_rate if dedupe_stats else 0.0,
        within_7d_count=demand.within_7d_count,
        within_7d_share=demand.within_7d_share,
        within_14d_count=demand.within_14d_count,
        within_14d_share=demand.within_14d_share,
        within_30d_count=demand.within_30d_count,
        within_30d_share=demand.within_30d_share,
        median_age_days=demand.median_age_days,
        distinct_employers=demand.distinct_employers,
        top_employers=demand.top_employers,
        top_3_employer_share=demand.top_3_employer_share,
        disclosed_salary_count=salary.disclosed_count,
        predicted_only_salary_count=salary.predicted_only_count,
        unclassifiable_salary_count=salary.unclassifiable_count,
        salary_outliers_excluded=salary.outliers_excluded,
        salary_disclosure_rate=salary.disclosure_rate,
        salary_currency=salary.currency,
        salary_period=salary.period,
        salary_p25=salary.p25,
        salary_median=salary.median,
        salary_p75=salary.p75,
        salary_spread=salary.spread,
        fx_converted=salary.fx_converted,
        fx_note=salary.fx_note,
        top_skills=top_skills,
        median_skills_per_posting=med_skills,
        senior_share=senior_share,
        top_titles=top_titles,
        suggested_title=suggested_title or resolved.role,
        suggested_title_count=suggested_title_count,
        csm_signals=csm_signals,
        demand_pressure_score=demand_score,
        stringency_score=stringency_score,
        outlook_label=outlook_label,
        demand_confidence=d_conf,
        compensation_confidence=c_conf,
        skills_confidence=s_conf,
        data_source=state.get("data_source") or "adzuna",
        relevant_posting_ids=[p.id for p in relevant_postings],
        salary_posting_ids=salary.salary_posting_ids,
    )

    note = (
        f"compute_metrics: relevant={metrics.relevant_count}/{metrics.postings_analysed}, "
        f"disclosed_pay={metrics.disclosed_salary_count} ({round(metrics.salary_disclosure_rate * 100, 1)}%), "
        f"outlook={metrics.outlook_label} ({demand_score}+{stringency_score})."
    )
    return {
        "metrics": metrics,
        "conversions_applied": conversions,
        "nodes_visited": ["compute_metrics"],
        "run_notes": [note],
    }
