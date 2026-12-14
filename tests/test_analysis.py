"""Unit tests for pure-code analysis modules (T5.2, T7.1-T7.7)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import pytest

from scout.analysis.confidence import compensation_confidence, demand_confidence, skills_confidence
from scout.analysis.csm import compute_title_and_csm_signals
from scout.analysis.demand import compute_demand_stats
from scout.analysis.normalise import dedupe_postings, normalise_company, normalise_location
from scout.analysis.outlook import score_hiring_outlook
from scout.analysis.salary import compute_salary_stats
from scout.analysis.skills import canonicalise_skill, compute_skill_stats
from scout.schemas import Extraction, Posting


def test_dedupe_postings_removes_exact_url_and_composite_duplicates():
    p1 = Posting(
        id="1",
        title="Data Analyst (Remote)",
        company="Acme Solutions Pvt. Ltd.",
        location="Bengaluru, Karnataka",
        url="https://jobs.example.com/job/1?utm_source=a",
        description="short",
    )
    p2 = Posting(
        id="2",
        title="Data Analyst",
        company="Acme Solutions",
        location="Bangalore, Karnataka",
        url="https://jobs.example.com/job/99",
        description="much longer description with SQL and Python details",
        salary_min=800000,
        salary_max=1000000,
    )
    p3 = Posting(
        id="3",
        title="Data Analyst",
        company="Beta Corp",
        location="Bangalore",
        url="https://jobs.example.com/job/1?utm_source=b",
        description="duplicate url",
    )
    p4 = Posting(
        id="4",
        title="Senior Data Analyst",
        company="Gamma Inc.",
        location="Bangalore",
        url="https://jobs.example.com/job/4",
        description="distinct role",
    )

    unique, stats = dedupe_postings([p1, p2, p3, p4])
    assert stats.total_raw == 4
    assert stats.unique_count == 2
    assert stats.duplicates_removed == 2
    assert stats.duplicate_rate == 0.5
    # Kept the richer record p2 over p1
    assert any(p.id == "2" for p in unique)
    assert normalise_company("Acme Solutions Pvt. Ltd.") == "acme solutions"
    assert normalise_location("Bengaluru, Karnataka") == "bangalore karnataka"


def test_salary_stats_excludes_predicted_normalises_periods_and_outliers():
    postings = [
        # Predicted -> must be excluded
        Posting(id="p1", title="DA", salary_min=100000, salary_max=120000, salary_is_predicted=True),
        # Hourly US -> 50/hr * 2080 = 104,000
        Posting(id="p2", title="DA", salary_min=50, salary_max=50, salary_is_predicted=False),
        # Monthly US -> 8,000/mo * 12 = 96,000
        Posting(id="p3", title="DA", salary_min=8000, salary_max=8000, salary_is_predicted=False),
        # Annual single bound -> 100,000
        Posting(id="p4", title="DA", salary_min=100000, salary_max=None, salary_is_predicted=False),
        # Annual midpoint -> 110,000
        Posting(id="p5", title="DA", salary_min=100000, salary_max=120000, salary_is_predicted=False),
        # Extreme outlier -> 900,000 (excluded by 1.5*IQR)
        Posting(id="p6", title="DA", salary_min=900000, salary_max=900000, salary_is_predicted=False),
    ]
    res = compute_salary_stats(postings, country_code="us", target_currency="USD")
    assert res.predicted_only_count == 1
    assert res.disclosed_count == 5
    assert res.single_bound_count == 1
    assert res.outliers_excluded == 1
    assert res.disclosure_rate == pytest.approx(5 / 6, abs=1e-4)
    # Remaining: 96k, 100k, 104k, 110k -> median 102,000
    assert res.median == 102000.0
    assert res.p25 is not None and res.p75 is not None
    assert res.fx_converted is False


def test_salary_stats_zero_disclosed_and_fx_conversion():
    no_sal = [Posting(id="1", title="DA")]
    empty_res = compute_salary_stats(no_sal, country_code="in")
    assert empty_res.disclosed_count == 0
    assert empty_res.median is None
    assert empty_res.disclosure_rate == 0.0

    inr_postings = [Posting(id="2", title="DA", salary_min=848000, salary_max=848000)]
    fx_res = compute_salary_stats(inr_postings, country_code="in", target_currency="USD")
    assert fx_res.fx_converted is True
    assert fx_res.currency == "USD"
    assert fx_res.median == pytest.approx(10000.0, abs=10.0)
    assert fx_res.fx_note is not None


def test_skills_alias_merge_and_once_per_posting():
    exts = [
        Extraction(posting_id="1", relevant=True, reason="ok", skills=["Postgres", "PostgreSQL", "MS Excel", "py"], seniority="mid"),
        Extraction(posting_id="2", relevant=True, reason="ok", skills=["postgres", "Excel", "PowerBI"], seniority="senior"),
    ]
    stats, med_skills, senior_share = compute_skill_stats(exts)
    by_name = {s.name: s for s in stats}
    assert by_name["PostgreSQL"].count == 2
    assert by_name["PostgreSQL"].share == 1.0
    assert by_name["Excel"].count == 2
    assert by_name["Python"].count == 1
    assert by_name["Power BI"].count == 1
    assert canonicalise_skill("js") == "JavaScript"
    assert senior_share == 0.5
    assert med_skills == 3.0


def test_demand_stats_recency_and_employers():
    now = datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc)
    postings = [
        Posting(id="1", title="DA", company="Alpha", created_at=(now - timedelta(days=2)).isoformat()),
        Posting(id="2", title="DA", company="Alpha", created_at=(now - timedelta(days=10)).isoformat()),
        Posting(id="3", title="DA", company="Beta", created_at=(now - timedelta(days=20)).isoformat()),
        Posting(id="4", title="DA", company="Gamma", created_at=(now - timedelta(days=40)).isoformat()),
    ]
    d = compute_demand_stats(postings, reference_now=now)
    assert d.relevant_count == 4
    assert d.within_7d_count == 1
    assert d.within_14d_count == 2
    assert d.within_30d_count == 3
    assert d.distinct_employers == 3
    assert d.top_employers[0].name == "Alpha"
    assert d.top_employers[0].count == 2
    assert d.top_3_employer_share == 1.0


def test_csm_signals_and_title_ranking():
    postings = [
        Posting(id="1", title="Data Analyst - Remote"),
        Posting(id="2", title="Data Analyst"),
        Posting(id="3", title="Senior Data Analyst"),
    ]
    titles, suggested, count, csm = compute_title_and_csm_signals(
        postings, disclosure_rate=0.15, top_3_employer_share=0.5, within_7d_share=0.4
    )
    assert suggested == "Data Analyst"
    assert count == 2
    assert len(titles) == 2
    assert "Low pay transparency" in csm.pay_transparency_note
    assert "Concentrated publisher competition" in csm.competition_velocity_note


@pytest.mark.parametrize(
    "count,expected",
    [(9, "Low"), (10, "Medium"), (29, "Medium"), (30, "High")],
)
def test_demand_confidence_boundaries(count, expected):
    assert demand_confidence(count) == expected


@pytest.mark.parametrize(
    "disclosed,rate,spread,expected",
    [
        (9, 0.50, 0.2, "Low"),
        (30, 0.09, 0.2, "Low"),
        (10, 0.10, 0.2, "Medium"),
        (29, 0.50, 0.2, "Medium"),
        (30, 0.29, 0.2, "Medium"),
        (30, 0.40, 0.51, "Medium"),
        (30, 0.30, 0.50, "High"),
    ],
)
def test_compensation_confidence_boundaries(disclosed, rate, spread, expected):
    assert compensation_confidence(disclosed, rate, spread) == expected


@pytest.mark.parametrize(
    "count,share,expected",
    [(9, 0.5, "Low"), (30, 0.09, "Low"), (10, 0.10, "Medium"), (30, 0.24, "Medium"), (30, 0.25, "High")],
)
def test_skills_confidence_boundaries(count, share, expected):
    assert skills_confidence(count, share) == expected


@pytest.mark.parametrize(
    "rel_count,employers,med_skills,senior_share,exp_demand,exp_str,exp_label",
    [
        (20, 5, 2.0, 0.10, 0, 0, "Favourable"),     # sum 0
        (20, 5, 3.5, 0.25, 0, 1, "Favourable"),     # sum 1
        (50, 12, 3.5, 0.25, 1, 1, "Competitive"),   # sum 2
        (15, 5, 6.0, 0.60, 0, 2, "Competitive"),    # niche with heavy requirements -> sum 2 = Competitive!
        (130, 20, 3.5, 0.25, 2, 1, "Competitive"),  # sum 3
        (130, 20, 5.5, 0.45, 2, 2, "Hard to fill"), # sum 4
    ],
)
def test_outlook_all_five_sums(rel_count, employers, med_skills, senior_share, exp_demand, exp_str, exp_label):
    d, s, label = score_hiring_outlook(rel_count, employers, med_skills, senior_share)
    assert d == exp_demand
    assert s == exp_str
    assert label == exp_label
