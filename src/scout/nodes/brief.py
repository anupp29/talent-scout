"""Nodes 14 & 15: write_brief + validate_brief (placeholder-verified, zero hallucinated stats)."""

from __future__ import annotations

import json
import re
from typing import Any

from scout.config import ALLOWED_ALPHA_DIGIT_TOKENS
from scout.nodes.llm_client import invoke_structured_with_fallback
from scout.prompts.templates import BRIEF_WRITER_SYSTEM_PROMPT
from scout.schemas.brief import (
    HiringOutlook,
    Insight,
    MarketBrief,
    Metrics,
    Recommendation,
    RunNotes,
)
from scout.schemas.llm import BriefDraft, BriefInsightDraft
from scout.state.models import ScoutState

_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z0-9_]+)\}")
_DIGIT_TOKEN_RE = re.compile(r"\b[\w./+-]*\d[\w./+-]*%?")


def _format_money(val: float | None, currency: str) -> str:
    if val is None:
        return "Unavailable"
    if currency == "INR" and val >= 100_000:
        return f"INR {val:,.0f} ({val / 100_000:.1f} LPA)"
    return f"{currency} {val:,.0f}"


def build_placeholder_map(metrics: Metrics, role: str, location: str) -> dict[str, str]:
    """Build exact string values keyed by placeholder names for write_brief substitution."""
    if metrics.salary_p25 is not None and metrics.salary_p75 is not None:
        band = (
            f"{_format_money(metrics.salary_p25, metrics.salary_currency)} to "
            f"{_format_money(metrics.salary_p75, metrics.salary_currency)} / {metrics.salary_period}"
        )
    else:
        band = "Unavailable (insufficient disclosed salary data)"

    top_emp = metrics.top_employers[0] if metrics.top_employers else None
    top_skills_names = [s.name for s in metrics.top_skills]
    s1 = f"{metrics.top_skills[0].name} ({round(metrics.top_skills[0].share * 100)}%)" if len(metrics.top_skills) > 0 else "N/A"
    s2 = f"{metrics.top_skills[1].name} ({round(metrics.top_skills[1].share * 100)}%)" if len(metrics.top_skills) > 1 else "N/A"
    s3 = f"{metrics.top_skills[2].name} ({round(metrics.top_skills[2].share * 100)}%)" if len(metrics.top_skills) > 2 else "N/A"

    return {
        "role": role,
        "location": location,
        "api_total_matches": str(metrics.api_total_matches) if metrics.api_total_matches is not None else "not reported by source",
        "postings_fetched": str(metrics.postings_fetched),
        "postings_deduped": str(metrics.postings_deduped),
        "postings_analysed": str(metrics.postings_analysed),
        "relevant_count": str(metrics.relevant_count),
        "duplicate_rate_pct": f"{round(metrics.duplicate_rate * 100, 1)}%",
        "within_7d_pct": f"{round(metrics.within_7d_share * 100, 1)}%",
        "within_30d_pct": f"{round(metrics.within_30d_share * 100, 1)}%",
        "distinct_employers": str(metrics.distinct_employers),
        "top_employer_1": f"{top_emp.name} ({top_emp.count} postings)" if top_emp else "N/A",
        "top_3_employer_share_pct": f"{round(metrics.top_3_employer_share * 100, 1)}%",
        "disclosed_salary_count": str(metrics.disclosed_salary_count),
        "salary_disclosure_rate_pct": f"{round(metrics.salary_disclosure_rate * 100, 1)}%",
        "salary_median_text": _format_money(metrics.salary_median, metrics.salary_currency),
        "salary_band_text": band,
        "top_skill_1": s1,
        "top_skill_2": s2,
        "top_skill_3": s3,
        "top_skills_list": ", ".join(top_skills_names[:5]) or "None identified",
        "suggested_title": metrics.suggested_title or role,
        "suggested_title_count": str(metrics.suggested_title_count),
        "outlook_label": metrics.outlook_label,
        "data_source": metrics.data_source,
    }


def find_validation_errors(
    text: str,
    allowed_keys: set[str],
    extra_allowed_tokens: set[str] | None = None,
) -> list[str]:
    """Reject unknown placeholders and ungrounded digit-bearing tokens not in the allowlist."""
    errors: list[str] = []
    for key in _PLACEHOLDER_RE.findall(text):
        if key not in allowed_keys:
            errors.append(f"Unknown placeholder '{{{key}}}'")

    # Strip valid {placeholders} and allowlisted multi-word tokens (e.g. 'Python 3', 'AWS S3') before digit scan
    stripped = _PLACEHOLDER_RE.sub(" ", text)
    combined_allowed = set(ALLOWED_ALPHA_DIGIT_TOKENS) | set(extra_allowed_tokens or set())
    for phrase in sorted(combined_allowed, key=len, reverse=True):
        if any(c.isdigit() for c in phrase):
            stripped = re.sub(rf"(?<!\w){re.escape(phrase)}(?!\w)", " ", stripped, flags=re.IGNORECASE)

    for tok in _DIGIT_TOKEN_RE.findall(stripped):
        norm_tok = tok.strip(".,;:()[]'\"")
        if norm_tok in combined_allowed:
            continue
        errors.append(f"Ungrounded digit token '{tok}' (use a placeholder instead)")
    return errors


def validate_draft_against_metrics(draft: BriefDraft, placeholder_map: dict[str, str], metrics: Metrics) -> list[str]:
    allowed_keys = set(placeholder_map.keys())
    extra_tokens = {s.name for s in metrics.top_skills if s.name} | (
        {metrics.suggested_title} if metrics.suggested_title else set()
    )

    errors: list[str] = []
    errors.extend(find_validation_errors(draft.summary_template, allowed_keys, extra_tokens))
    errors.extend(find_validation_errors(draft.outlook_reason_template, allowed_keys, extra_tokens))
    errors.extend(find_validation_errors(draft.jd_next_step, allowed_keys, extra_tokens))
    errors.extend(find_validation_errors(draft.csm_campaign_note, allowed_keys, extra_tokens))
    for ins in draft.insights:
        errors.extend(find_validation_errors(ins.statement_template, allowed_keys, extra_tokens))
        if ins.caveat:
            errors.extend(find_validation_errors(ins.caveat, allowed_keys, extra_tokens))
    return errors


def _render_template(text: str, placeholder_map: dict[str, str]) -> str:
    return _PLACEHOLDER_RE.sub(lambda m: placeholder_map.get(m.group(1), m.group(0)), text)


def deterministic_fallback_draft(metrics: Metrics) -> BriefDraft:
    insights = [
        BriefInsightDraft(
            id="demand_volume",
            category="demand",
            metric_key="relevant_count",
            statement_template=(
                "Demand & volume: {relevant_count} relevant postings across {distinct_employers} distinct employers "
                "(API indicator: {api_total_matches}; {within_7d_pct} posted within 7 days; duplicate rate {duplicate_rate_pct})."
            ),
            caveat="Thin sample (<30 postings); treat volume as directional." if metrics.demand_confidence != "High" else None,
        ),
        BriefInsightDraft(
            id="compensation_band",
            category="compensation",
            metric_key="salary_band",
            statement_template=(
                "Compensation: {disclosed_salary_count} postings ({salary_disclosure_rate_pct}) disclosed stated pay, "
                "with median {salary_median_text} and middle 50% band {salary_band_text}."
            ),
            caveat="Low or sparse salary disclosure; predicted Adzuna estimates were excluded." if metrics.compensation_confidence != "High" else None,
        ),
        BriefInsightDraft(
            id="top_skills",
            category="skills",
            metric_key="top_skills",
            statement_template="Most-requested skills across snippets: {top_skill_1}, {top_skill_2}, and {top_skill_3}.",
            caveat="Derived from truncated 500-char snippets; counts are conservative lower bounds.",
        ),
        BriefInsightDraft(
            id="employer_competition",
            category="competition",
            metric_key="top_employers",
            statement_template=(
                "Employer concentration: top employer {top_employer_1}; top 3 employers account for {top_3_employer_share_pct} of postings."
            ),
        ),
    ]
    return BriefDraft(
        summary_template=(
            "Market analysis for {role} in {location} evaluated {relevant_count} deduplicated relevant postings "
            "from {distinct_employers} employers (source: {data_source}). Disclosed pay spans {salary_band_text} "
            "and top skills centre on {top_skills_list}."
        ),
        insights=insights,
        jd_next_step="Lead the job description with '{suggested_title}' and highlight {top_skills_list} in the first three bullets.",
        csm_campaign_note=(
            "Standardise title to '{suggested_title}', benchmark pay transparency ({salary_disclosure_rate_pct} disclosed), "
            "and calibrate publisher bids around {top_3_employer_share_pct} top-3 employer concentration."
        ),
        outlook_reason_template=(
            "Outlook is {outlook_label} based on {relevant_count} relevant postings across {distinct_employers} employers."
        ),
    )


def write_brief_node(state: ScoutState, *, llm_override: Any | None = None) -> dict[str, Any]:
    """Node 14: Draft MarketBrief using named placeholders from Metrics only."""
    metrics = state["metrics"]
    resolved = state["resolved_request"]
    placeholder_map = build_placeholder_map(metrics, resolved.role, resolved.location)
    prev_errors = list(state.get("brief_validation_errors") or [])
    rewrite_count = int(state.get("brief_rewrite_count", 0))
    notes: list[str] = []

    if metrics.relevant_count == 0:
        draft = deterministic_fallback_draft(metrics)
        draft.summary_template = (
            f"No relevant job postings were found for {resolved.role} in {resolved.location} "
            f"(source: {metrics.data_source}) after {state.get('retry_count', 0)} broadening retries. "
            "All figures below remain zero/unavailable with Low confidence."
        )
        draft.outlook_reason_template = (
            "Zero relevant postings were observed; broaden the role title or market before launching a campaign."
        )
        return {
            "brief_draft": draft,
            "nodes_visited": ["write_brief"],
            "run_notes": ["write_brief: zero relevant postings -> deterministic no-data draft."],
        }

    metrics_payload = metrics.model_dump(exclude={"relevant_posting_ids", "salary_posting_ids"})
    prompt = (
        f"Role: {resolved.role}\n"
        f"Location: {resolved.location}\n\n"
        f"COMPUTED METRICS (ground truth):\n{json.dumps(metrics_payload, indent=2)}\n\n"
        f"AVAILABLE_PLACEHOLDERS (use ONLY these keys inside curly braces):\n"
        f"{json.dumps(list(placeholder_map.keys()))}\n"
    )
    if prev_errors:
        rewrite_count += 1
        prompt += (
            f"\n[PREVIOUS DRAFT REJECTED BY VALIDATOR]: {'; '.join(prev_errors)}\n"
            "Rewrite strictly using AVAILABLE_PLACEHOLDERS and remove any ungrounded digits or numbers."
        )

    usage: dict[str, float | int] = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "estimated_cost_usd": 0.0, "llm_calls": 0}
    try:
        draft, usage, llm_notes = invoke_structured_with_fallback(
            BriefDraft,
            BRIEF_WRITER_SYSTEM_PROMPT,
            prompt,
            llm_override=llm_override,
        )
        notes.extend(llm_notes)
        notes.append(f"write_brief: generated BriefDraft (rewrite_count={rewrite_count}).")
    except Exception as exc:
        notes.append(f"write_brief: LLM failed ({str(exc)[:120]}); using deterministic template draft.")
        draft = deterministic_fallback_draft(metrics)

    return {
        "brief_draft": draft,
        "brief_rewrite_count": rewrite_count,
        "token_usage": usage,
        "nodes_visited": ["write_brief"],
        "run_notes": notes,
    }


def validate_brief_node(state: ScoutState) -> dict[str, Any]:
    """Node 15: Validate placeholders/digits, trigger 1 rewrite on error, or assemble final MarketBrief."""
    metrics = state["metrics"]
    resolved = state["resolved_request"]
    placeholder_map = build_placeholder_map(metrics, resolved.role, resolved.location)
    raw_draft = state["brief_draft"]
    draft = raw_draft if isinstance(raw_draft, BriefDraft) else BriefDraft.model_validate(raw_draft)
    rewrite_count = int(state.get("brief_rewrite_count", 0))
    notes: list[str] = []

    if metrics.relevant_count > 0:
        val_errors = validate_draft_against_metrics(draft, placeholder_map, metrics)
        if val_errors and rewrite_count < 1:
            notes.append(f"validate_brief: rejected draft ({'; '.join(val_errors[:3])}); requesting 1 rewrite.")
            return {
                "brief_validation_errors": val_errors,
                "brief_needs_rewrite": True,
                "nodes_visited": ["validate_brief"],
                "run_notes": notes,
            }
        if val_errors:
            notes.append(f"validate_brief: rewrite still failed ({'; '.join(val_errors[:2])}); falling back to deterministic templates.")
            draft = deterministic_fallback_draft(metrics)

    conf_map = {
        "demand": metrics.demand_confidence,
        "competition": metrics.demand_confidence,
        "compensation": metrics.compensation_confidence,
        "skills": metrics.skills_confidence,
    }
    count_map = {
        "demand": metrics.relevant_count,
        "competition": metrics.relevant_count,
        "compensation": len(metrics.salary_posting_ids),
        "skills": metrics.relevant_count,
    }
    ids_map = {
        "demand": metrics.relevant_posting_ids,
        "competition": metrics.relevant_posting_ids,
        "compensation": metrics.salary_posting_ids,
        "skills": metrics.relevant_posting_ids,
    }

    verified_insights = [
        Insight(
            id=ins.id,
            category=ins.category,
            statement=_render_template(ins.statement_template, placeholder_map),
            confidence=conf_map[ins.category],
            posting_count=count_map[ins.category],
            posting_ids=ids_map[ins.category],
            caveat=_render_template(ins.caveat, placeholder_map) if ins.caveat else None,
        )
        for ins in draft.insights
    ]

    rec = Recommendation(
        suggested_job_title=metrics.suggested_title or resolved.role,
        suggested_title_posting_count=metrics.suggested_title_count,
        salary_band_available=(metrics.salary_p25 is not None and metrics.salary_p75 is not None),
        salary_band_text=placeholder_map["salary_band_text"],
        salary_p25=metrics.salary_p25,
        salary_median=metrics.salary_median,
        salary_p75=metrics.salary_p75,
        salary_currency=metrics.salary_currency,
        salary_period=metrics.salary_period,
        top_skills_to_lead_with=[
            s.name for s in metrics.top_skills if s.category in ("technical", "tool")
        ][:5] or [s.name for s in metrics.top_skills[:5]],
        csm_campaign_takeaways=_render_template(draft.csm_campaign_note, placeholder_map),
        practical_next_step=_render_template(draft.jd_next_step, placeholder_map),
    )

    outlook = HiringOutlook(
        label=metrics.outlook_label,
        reason=_render_template(draft.outlook_reason_template, placeholder_map),
        demand_pressure_score=metrics.demand_pressure_score,
        stringency_score=metrics.stringency_score,
    )

    qa_log = state.get("qa_log") or []
    limitations = [
        "Job postings measure active ad demand, not candidate supply; hiring outlook is a heuristic.",
        "Adzuna descriptions are truncated (~500-char) snippets, so extracted skill counts are conservative lower bounds.",
        f"Sample analysed ({metrics.postings_analysed} postings) is a subset of total API matches ({metrics.api_total_matches}).",
    ]
    if metrics.data_source == "public_fallback":
        limitations.append("Powered by public fallback job feeds (Remotive/Arbeitnow); local market coverage and pay fields are limited.")
    if metrics.predicted_only_salary_count > 0:
        limitations.append(f"Excluded {metrics.predicted_only_salary_count} Adzuna-predicted salary estimates from compensation bands.")

    run_notes = RunNotes(
        questions_asked=[q["question"] for q in qa_log],
        answers_given=[q["answer"] for q in qa_log],
        preferences_applied=state.get("preferences_applied") or {},
        data_source=metrics.data_source,
        api_total_matches=metrics.api_total_matches,
        postings_fetched=metrics.postings_fetched,
        postings_deduplicated=metrics.postings_deduped,
        postings_analysed=metrics.postings_analysed,
        relevant_postings=metrics.relevant_count,
        batches_failed=len(state.get("failed_batches") or []),
        retries_used=int(state.get("retry_count", 0)),
        broadening_steps=list(state.get("broadening_steps") or []),
        assumptions=list(resolved.assumptions),
        tool_errors=list(state.get("fetch_errors") or []),
        conversions_applied=list(state.get("conversions_applied") or []),
        nodes_visited=list(state.get("nodes_visited") or []) + ["validate_brief"],
        token_usage=dict(state.get("token_usage") or {}),
        limitations=limitations,
    )

    brief = MarketBrief(
        role=resolved.role,
        location=resolved.location,
        summary=_render_template(draft.summary_template, placeholder_map),
        insights=verified_insights,
        recommendations=rec,
        hiring_outlook=outlook,
        metrics=metrics,
        run_notes=run_notes,
    )
    notes.append("validate_brief: verified MarketBrief assembled.")
    return {
        "brief": brief,
        "brief_needs_rewrite": False,
        "brief_validation_errors": [],
        "nodes_visited": ["validate_brief"],
        "run_notes": notes,
    }
