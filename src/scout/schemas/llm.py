"""Pydantic v2 schemas used for LLM structured output (with_structured_output)."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field, field_validator


class ClarifyingQuestion(BaseModel):
    """Single clarifying question presented during the Step 2 HITL pause."""

    id: str = Field(..., description="Short snake_case ID such as 'role_discipline' or 'city_scope'")
    question: str = Field(..., min_length=5, description="Targeted question for the user")
    options: list[str] = Field(
        default_factory=list,
        description="Up to 4 concise suggested options when helpful",
    )


class ClarityVerdict(BaseModel):
    """Structured output of assess_clarity node."""

    is_clear: bool = Field(
        ...,
        description="True when role and location are specific enough to search without guessing",
    )
    unsupported_location: bool = Field(
        default=False,
        description="True only if the location clearly falls outside supported hiring markets and cannot be mapped",
    )
    ambiguities: list[str] = Field(
        default_factory=list,
        description="Specific ambiguities detected in role or location",
    )
    questions: list[ClarifyingQuestion] = Field(
        default_factory=list,
        max_length=3,
        description="1 to 3 targeted questions when is_clear is False; empty when True",
    )
    reason: str = Field(..., description="Brief explanation for the clarity judgement")

    @field_validator("questions")
    @classmethod
    def check_question_count(cls, v: list[ClarifyingQuestion]) -> list[ClarifyingQuestion]:
        if len(v) > 3:
            raise ValueError("At most 3 clarifying questions may be asked.")
        return v


class AnswerMergeOutput(BaseModel):
    """Structured output of apply_answers node."""

    resolved_role: str = Field(..., min_length=2)
    resolved_location: str = Field(..., min_length=2)
    seniority: str | None = Field(default=None)
    work_mode: Literal["remote", "hybrid", "onsite", "any"] = Field(default="any")
    is_vague_answer: bool = Field(
        default=False,
        description="True if user answers did not meaningfully narrow the ambiguous role or location",
    )
    follow_up_hint: str | None = Field(
        default=None,
        description="Narrower clarification guidance if is_vague_answer is True",
    )
    assumptions: list[str] = Field(
        default_factory=list,
        description="Explicit assumptions adopted when interpreting the user's answers",
    )


class SearchPlan(BaseModel):
    """Search strategy drafted by plan_search and adjusted by broaden_search."""

    title_variants: list[str] = Field(
        ...,
        min_length=1,
        max_length=6,
        description="3 to 6 job title search variants within the same occupation",
    )
    location: str = Field(..., min_length=2)
    location_aliases: list[str] = Field(
        default_factory=list,
        description="Known city/region aliases (e.g. Bangalore / Bengaluru)",
    )
    country_code: str = Field(..., min_length=2, max_length=2)
    date_window_days: int = Field(default=30, ge=1, le=365)
    target_postings: int = Field(default=200, ge=10, le=400)
    seniority: str | None = Field(default=None)
    work_mode: Literal["remote", "hybrid", "onsite", "any"] = Field(default="any")
    broaden_level: int = Field(default=0, ge=0, le=2)
    rationale: str = Field(default="")


class Extraction(BaseModel):
    """Per-posting semantic extraction produced inside parallel Send batches."""

    posting_id: str = Field(..., min_length=1)
    relevant: bool = Field(..., description="True only if posting matches the resolved target role")
    reason: str = Field(..., description="Short 1-sentence justification for relevance decision")
    skills: list[str] = Field(
        default_factory=list,
        description="Canonical skill names explicitly mentioned in the posting snippet",
    )
    seniority: Literal["junior", "mid", "senior", "lead", "unknown"] = Field(default="unknown")
    work_mode: Literal["remote", "hybrid", "onsite", "unknown"] = Field(default="unknown")


class BatchExtractionOutput(BaseModel):
    """Batch wrapper returned by the batch-extraction LLM call."""

    items: list[Extraction] = Field(default_factory=list)


class SufficiencyResult(BaseModel):
    """Result of check_sufficiency routing node."""

    enough: bool
    relevant_count: int = Field(ge=0)
    partial_evidence: bool = Field(default=False)
    reason: str


class BriefInsightDraft(BaseModel):
    """Single insight drafted by write_brief using named metric placeholders."""

    id: str = Field(..., description="Unique insight ID e.g. 'demand_volume', 'compensation_band', 'top_skills'")
    category: Literal["demand", "compensation", "skills", "competition"]
    metric_key: str = Field(..., description="Metric group key backing this insight")
    statement_template: str = Field(
        ...,
        description="Client-ready sentence using {placeholder} keys from metrics, no invented figures",
    )
    caveat: str | None = Field(default=None, description="Optional methodological caveat when confidence is not High")


class BriefDraft(BaseModel):
    """Structured LLM draft prior to code validation, placeholder substitution, and ID attachment."""

    summary_template: str = Field(
        ...,
        description="2 to 3 sentences summarising the market using named placeholders for figures",
    )
    insights: list[BriefInsightDraft] = Field(..., min_length=3, max_length=6)
    jd_next_step: str = Field(
        ...,
        description="One practical JD/campaign recommendation grounded in the observed signals",
    )
    csm_campaign_note: str = Field(
        ...,
        description="Concise Joveo CSM takeaway covering title clarity, pay transparency, and competition",
    )
    outlook_reason_template: str = Field(
        ...,
        description="One-line reason explaining the code-selected hiring outlook",
    )
