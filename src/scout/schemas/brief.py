"""Pydantic v2 schemas for normalised postings, computed metrics, and final MarketBrief."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field

ConfidenceLevel = Literal["High", "Medium", "Low"]
OutlookLabel = Literal["Favourable", "Competitive", "Hard to fill"]


class RawRequest(BaseModel):
    """Unmutated hiring request captured at intake."""

    role: str = Field(..., min_length=1)
    location: str = Field(..., min_length=1)
    seniority: str | None = Field(default=None)
    work_mode: Literal["remote", "hybrid", "onsite", "any"] = Field(default="any")
    currency: str | None = Field(default=None)
    target_postings: int | None = Field(default=None, ge=10, le=400)
    free_text: str | None = Field(default=None)


class MarketInfo(BaseModel):
    """Resolved target country and currencies."""

    country_code: str = Field(..., min_length=2, max_length=2)
    country_name: str
    market_currency: str
    reporting_currency: str
    is_supported: bool = True


class ResolvedRequest(BaseModel):
    """Single source of truth after clarity/answer resolution."""

    role: str = Field(..., min_length=1)
    location: str = Field(..., min_length=1)
    country_code: str = Field(..., min_length=2, max_length=2)
    seniority: str | None = None
    work_mode: Literal["remote", "hybrid", "onsite", "any"] = "any"
    currency: str = "USD"
    assumptions: list[str] = Field(default_factory=list)


class Posting(BaseModel):
    """Normalised job posting record from Adzuna or public fallback."""

    id: str = Field(..., min_length=1)
    source: Literal["adzuna", "public_fallback"] = "adzuna"
    title: str
    company: str = "Unknown"
    location: str = ""
    created_at: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_is_predicted: bool = False
    salary_currency: str | None = None
    description: str = ""
    url: str = ""
    contract_type: str | None = None
    contract_time: str | None = None
    category: str | None = None
    fetch_round: int = 1


class DedupeStats(BaseModel):
    """Deduplication summary across all fetch rounds."""

    total_raw: int = 0
    unique_count: int = 0
    duplicates_removed: int = 0
    duplicate_rate: float = 0.0


class EmployerStat(BaseModel):
    name: str
    count: int
    share: float


class SkillStat(BaseModel):
    name: str
    category: Literal["technical", "tool", "domain", "soft"] = "technical"
    count: int
    share: float


class TitleStat(BaseModel):
    title: str
    count: int
    share: float


class CSMSignals(BaseModel):
    """Joveo CSM programmatic job advertising signals derived from postings."""

    title_standardisation_share: float = 0.0
    title_standardisation_note: str = ""
    pay_transparency_note: str = ""
    competition_velocity_note: str = ""


class Metrics(BaseModel):
    """All deterministic statistics computed purely in Python from real postings."""

    api_total_matches: int | None = None
    postings_fetched: int = 0
    postings_deduped: int = 0
    postings_analysed: int = 0
    relevant_count: int = 0
    duplicate_rate: float = 0.0
    within_7d_count: int = 0
    within_7d_share: float = 0.0
    within_14d_count: int = 0
    within_14d_share: float = 0.0
    within_30d_count: int = 0
    within_30d_share: float = 0.0
    median_age_days: float | None = None
    distinct_employers: int = 0
    top_employers: list[EmployerStat] = Field(default_factory=list)
    top_3_employer_share: float = 0.0
    disclosed_salary_count: int = 0
    predicted_only_salary_count: int = 0
    unclassifiable_salary_count: int = 0
    salary_outliers_excluded: int = 0
    salary_disclosure_rate: float = 0.0
    salary_currency: str = "USD"
    salary_period: str = "annual"
    salary_p25: float | None = None
    salary_median: float | None = None
    salary_p75: float | None = None
    salary_spread: float | None = None
    fx_converted: bool = False
    fx_note: str | None = None
    top_skills: list[SkillStat] = Field(default_factory=list)
    median_skills_per_posting: float = 0.0
    senior_share: float = 0.0
    top_titles: list[TitleStat] = Field(default_factory=list)
    suggested_title: str | None = None
    suggested_title_count: int = 0
    csm_signals: CSMSignals = Field(default_factory=CSMSignals)
    demand_pressure_score: int = 0
    stringency_score: int = 0
    outlook_label: OutlookLabel = "Favourable"
    demand_confidence: ConfidenceLevel = "Low"
    compensation_confidence: ConfidenceLevel = "Low"
    skills_confidence: ConfidenceLevel = "Low"
    data_source: str = "adzuna"
    relevant_posting_ids: list[str] = Field(default_factory=list)
    salary_posting_ids: list[str] = Field(default_factory=list)


class Insight(BaseModel):
    """Verified market insight backed by posting counts and posting IDs."""

    id: str
    category: Literal["demand", "compensation", "skills", "competition"]
    statement: str
    confidence: ConfidenceLevel
    posting_count: int
    posting_ids: list[str] = Field(default_factory=list)
    caveat: str | None = None


class Recommendation(BaseModel):
    """Actionable hiring and Joveo campaign recommendations."""

    suggested_job_title: str
    suggested_title_posting_count: int = 0
    salary_band_available: bool = False
    salary_band_text: str
    salary_p25: float | None = None
    salary_median: float | None = None
    salary_p75: float | None = None
    salary_currency: str = "USD"
    salary_period: str = "annual"
    top_skills_to_lead_with: list[str] = Field(default_factory=list)
    csm_campaign_takeaways: str = ""
    practical_next_step: str = ""


class HiringOutlook(BaseModel):
    """Single brief-level hiring difficulty verdict with a one-line reason."""

    label: OutlookLabel
    reason: str
    demand_pressure_score: int
    stringency_score: int


class RunNotes(BaseModel):
    """Complete audit trail for transparency and live interview explainability."""

    questions_asked: list[str] = Field(default_factory=list)
    answers_given: list[str] = Field(default_factory=list)
    preferences_applied: dict[str, str] = Field(default_factory=dict)
    data_source: str = "adzuna"
    api_total_matches: int | None = None
    postings_fetched: int = 0
    postings_deduplicated: int = 0
    postings_analysed: int = 0
    relevant_postings: int = 0
    batches_failed: int = 0
    retries_used: int = 0
    broadening_steps: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    tool_errors: list[str] = Field(default_factory=list)
    conversions_applied: list[str] = Field(default_factory=list)
    nodes_visited: list[str] = Field(default_factory=list)
    token_usage: dict[str, float | int] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Final structured MarketBrief artifact (rendered to brief.json and brief.md)."""

    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendation
    hiring_outlook: HiringOutlook
    metrics: Metrics
    run_notes: RunNotes
