"""Unit tests for typed state reducers and Pydantic sub-models (T2.1, T2.2)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from scout.schemas import (
    ClarifyingQuestion,
    ClarityVerdict,
    Extraction,
    MarketBrief,
    Posting,
    RawRequest,
    SearchPlan,
)
from scout.state.models import merge_dicts, merge_token_usage, replace_or_append_messages


def test_merge_dicts_merges_partial_extractions():
    e1 = Extraction(posting_id="1", relevant=True, reason="match", skills=["SQL"])
    e2 = Extraction(posting_id="2", relevant=False, reason="off-role", skills=[])
    merged = merge_dicts({"1": e1}, {"2": e2})
    assert set(merged.keys()) == {"1", "2"}
    assert merged["1"].relevant is True
    assert merged["2"].relevant is False


def test_merge_token_usage_sums_fields():
    a = {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150, "estimated_cost_usd": 0.001, "llm_calls": 1}
    b = {"input_tokens": 200, "output_tokens": 25, "total_tokens": 225, "estimated_cost_usd": 0.002, "llm_calls": 2}
    res = merge_token_usage(a, b)
    assert res["input_tokens"] == 300
    assert res["output_tokens"] == 75
    assert res["llm_calls"] == 3
    assert res["estimated_cost_usd"] == pytest.approx(0.003)


def test_replace_or_append_messages_resets_on_sentinel():
    res = replace_or_append_messages(["old1", "old2"], [{"__reset__": True}, "fresh"])
    assert res == ["fresh"]


def test_raw_request_validation():
    req = RawRequest(role="Data Analyst", location="Bangalore")
    assert req.work_mode == "any"
    with pytest.raises(ValidationError):
        RawRequest(role="", location="Bangalore")


def test_clarity_verdict_max_3_questions():
    qs = [ClarifyingQuestion(id=f"q{i}", question="Which specialisation?") for i in range(4)]
    with pytest.raises(ValidationError):
        ClarityVerdict(is_clear=False, questions=qs, reason="ambiguous")


def test_search_plan_bounds():
    plan = SearchPlan(title_variants=["Data Analyst"], location="Bangalore", country_code="in", target_postings=200)
    assert plan.date_window_days == 30
    with pytest.raises(ValidationError):
        SearchPlan(title_variants=[], location="Bangalore", country_code="in")


def test_posting_schema_accepts_minimal_and_rejects_empty_id():
    p = Posting(id="123", title="Data Analyst")
    assert p.company == "Unknown"
    with pytest.raises(ValidationError):
        Posting(id="", title="Data Analyst")
