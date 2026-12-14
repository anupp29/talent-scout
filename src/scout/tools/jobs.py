"""LangChain @tool definitions for Adzuna (primary) and public no-key fallback APIs."""

from __future__ import annotations

import json
import os
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import httpx
from langchain_core.tools import tool

from scout.config import (
    ADZUNA_RESULTS_PER_PAGE,
    ADZUNA_TIMEOUT_SECONDS,
    FIXTURES_DIR,
    MARKETS,
)
from scout.schemas.brief import Posting
from scout.tools.retry import (
    AuthConfigurationError,
    NonRetryableAPIError,
    RetryExhaustedError,
    request_with_retry,
)

# ContextVar controls replay/record mode cleanly per run without mutating global module flags permanently
_REPLAY_MODE: ContextVar[bool] = ContextVar("scout_replay_mode", default=False)
_RECORD_FIXTURES: ContextVar[bool] = ContextVar("scout_record_fixtures", default=False)
_HTTP_CLIENT_OVERRIDE: ContextVar[httpx.Client | None] = ContextVar("scout_http_client", default=None)


def set_replay_override(
    replay: bool = False,
    record: bool = False,
    client: httpx.Client | None = None,
) -> tuple[Any, Any, Any]:
    return (
        _REPLAY_MODE.set(replay),
        _RECORD_FIXTURES.set(record),
        _HTTP_CLIENT_OVERRIDE.set(client),
    )


def clear_replay_override(tokens: tuple[Any, Any, Any]) -> None:
    t_replay, t_record, t_client = tokens
    _REPLAY_MODE.reset(t_replay)
    _RECORD_FIXTURES.reset(t_record)
    _HTTP_CLIENT_OVERRIDE.reset(t_client)


def _is_replay_enabled() -> bool:
    return _REPLAY_MODE.get() or os.getenv("SCOUT_REPLAY_MODE", "").lower() in ("1", "true", "yes")


def _slug(text: str) -> str:
    return "_".join("".join(ch.lower() if ch.isalnum() else " " for ch in (text or "")).split())


def _find_replay_fixture(country: str, query: str, location: str, page: int) -> Path | None:
    if not FIXTURES_DIR.exists():
        return None
    exact = FIXTURES_DIR / f"adzuna_{country.lower()}_{_slug(query)}_{_slug(location)}_p{page}.json"
    if exact.exists():
        return exact
    no_page = FIXTURES_DIR / f"adzuna_{country.lower()}_{_slug(query)}_{_slug(location)}.json"
    if no_page.exists():
        return no_page
    by_country = sorted(FIXTURES_DIR.glob(f"adzuna_{country.lower()}_*.json"))
    if by_country:
        return by_country[0]
    any_adzuna = sorted(FIXTURES_DIR.glob("adzuna_*.json"))
    return any_adzuna[0] if any_adzuna else None


def parse_adzuna_response(data: dict[str, Any], country: str, fetch_round: int = 1) -> tuple[list[Posting], int | None]:
    """Convert raw Adzuna search JSON into normalised Posting models + api_total_matches."""
    market = MARKETS.get(country.lower(), MARKETS["us"])
    raw_count = data.get("count")
    api_total_matches = int(raw_count) if isinstance(raw_count, (int, float)) else None
    postings: list[Posting] = []

    for idx, item in enumerate(data.get("results") or []):
        pid = str(item.get("id") or f"adzuna_{fetch_round}_{idx}")
        comp_obj = item.get("company") or {}
        company = comp_obj.get("display_name") if isinstance(comp_obj, dict) else str(comp_obj or "Unknown")
        loc_obj = item.get("location") or {}
        location = loc_obj.get("display_name") if isinstance(loc_obj, dict) else str(loc_obj or "")
        cat_obj = item.get("category") or {}
        category = cat_obj.get("label") if isinstance(cat_obj, dict) else None

        sal_min = item.get("salary_min")
        sal_max = item.get("salary_max")
        pred_raw = item.get("salary_is_predicted")
        is_predicted = str(pred_raw).strip().lower() in ("1", "true", "yes")

        postings.append(
            Posting(
                id=pid,
                source="adzuna",
                title=str(item.get("title") or "Untitled Role"),
                company=str(company or "Unknown"),
                location=str(location or ""),
                created_at=item.get("created"),
                salary_min=float(sal_min) if sal_min is not None else None,
                salary_max=float(sal_max) if sal_max is not None else None,
                salary_is_predicted=is_predicted,
                salary_currency=market.currency,
                description=str(item.get("description") or ""),
                url=str(item.get("redirect_url") or ""),
                contract_type=item.get("contract_type"),
                contract_time=item.get("contract_time"),
                category=category,
                fetch_round=fetch_round,
            )
        )
    return postings, api_total_matches


def _make_tool_result(
    status: str,
    source: str,
    postings: list[Posting],
    api_total_matches: int | None = None,
    error: str | None = None,
    note: str | None = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "source": source,
        "count_returned": len(postings),
        "api_total_matches": api_total_matches,
        "sample_titles": [p.title for p in postings[:5]],
        "postings": [p.model_dump() for p in postings],
        "error": error,
        "note": note,
    }


@tool
def search_adzuna_jobs(
    country: str,
    what: str,
    where: str = "",
    page: int = 1,
    results_per_page: int = ADZUNA_RESULTS_PER_PAGE,
    max_days_old: int = 30,
    full_time: bool = False,
) -> str:
    """Search real job postings via the Adzuna Jobs API (or local fixture replay).

    Args:
        country: Two-letter Adzuna country code (e.g., 'in', 'us', 'gb', 'ca', 'au', 'de').
        what: Job title or role keywords (e.g., 'Data Analyst', 'Software Engineer').
        where: City, state, or region name (e.g., 'Bangalore', 'Austin, TX').
        page: 1-based result page number.
        results_per_page: Number of results per page (1 to 50).
        max_days_old: Maximum posting age in days.
        full_time: Set True to restrict to full-time roles.
    """
    country_code = (country or "us").strip().lower()
    if country_code not in MARKETS:
        return json.dumps(
            _make_tool_result(
                status="unsupported_country",
                source="adzuna",
                postings=[],
                error=f"Unsupported Adzuna country '{country_code}'. Supported: {', '.join(sorted(MARKETS))}.",
            )
        )

    per_page = max(1, min(int(results_per_page), ADZUNA_RESULTS_PER_PAGE))
    page_num = max(1, int(page))

    if _is_replay_enabled():
        fixture_path = _find_replay_fixture(country_code, what, where, page_num)
        if fixture_path is None:
            return json.dumps(
                _make_tool_result(
                    status="replay_missing",
                    source="adzuna",
                    postings=[],
                    error=f"Replay mode enabled but no matching fixture found in {FIXTURES_DIR}.",
                )
            )
        raw_data = json.loads(fixture_path.read_text(encoding="utf-8"))
        postings, total_matches = parse_adzuna_response(raw_data, country_code)
        return json.dumps(
            _make_tool_result(
                status="ok",
                source="adzuna",
                postings=postings,
                api_total_matches=total_matches,
                note=f"Replayed offline from {fixture_path.name}",
            )
        )

    app_id = os.getenv("ADZUNA_APP_ID", "").strip()
    app_key = os.getenv("ADZUNA_APP_KEY", "").strip()
    if not app_id or not app_key:
        return json.dumps(
            _make_tool_result(
                status="auth_error",
                source="adzuna",
                postings=[],
                error="Missing ADZUNA_APP_ID or ADZUNA_APP_KEY in .env (see README).",
            )
        )

    params: dict[str, Any] = {
        "app_id": app_id,
        "app_key": app_key,
        "what": what,
        "results_per_page": per_page,
        "max_days_old": max(1, int(max_days_old)),
        "sort_by": "date",
        "content-type": "application/json",
    }
    if where:
        params["where"] = where
    if full_time:
        params["full_time"] = 1

    url = f"https://api.adzuna.com/v1/api/jobs/{country_code}/search/{page_num}"
    client_override = _HTTP_CLIENT_OVERRIDE.get()

    try:
        if client_override is not None:
            resp = request_with_retry(
                lambda: client_override.get(url, params=params, timeout=ADZUNA_TIMEOUT_SECONDS)
            )
        else:
            with httpx.Client(timeout=ADZUNA_TIMEOUT_SECONDS) as client:
                resp = request_with_retry(lambda: client.get(url, params=params))

        raw_data = resp.json()
        if _RECORD_FIXTURES.get():
            FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
            out = FIXTURES_DIR / f"adzuna_{country_code}_{_slug(what)}_{_slug(where)}_p{page_num}.json"
            out.write_text(json.dumps(raw_data, indent=2), encoding="utf-8")

        postings, total_matches = parse_adzuna_response(raw_data, country_code)
        return json.dumps(
            _make_tool_result(
                status="ok",
                source="adzuna",
                postings=postings,
                api_total_matches=total_matches,
            )
        )
    except AuthConfigurationError as exc:
        return json.dumps(_make_tool_result(status="auth_error", source="adzuna", postings=[], error=str(exc)))
    except (RetryExhaustedError, NonRetryableAPIError, ValueError) as exc:
        return json.dumps(_make_tool_result(status="error", source="adzuna", postings=[], error=str(exc)))


@tool
def search_public_jobs(query: str, location: str = "", limit: int = 50) -> str:
    """Fallback no-key public jobs API (Remotive / Arbeitnow) used only if Adzuna fails or lacks keys.

    Results from this fallback are labelled 'public_fallback' and never mixed with Adzuna data.

    Args:
        query: Role keyword filter (e.g., 'data analyst', 'software engineer').
        location: Optional location filter substring.
        limit: Max postings to return (up to 50).
    """
    if _is_replay_enabled():
        fallback_fixture = FIXTURES_DIR / "public_fallback_sample.json"
        if fallback_fixture.exists():
            items = json.loads(fallback_fixture.read_text(encoding="utf-8"))
            postings = [Posting(**item, source="public_fallback") for item in items[:limit]]
            return json.dumps(
                _make_tool_result(
                    status="ok",
                    source="public_fallback",
                    postings=postings,
                    note="Replayed offline from public_fallback_sample.json",
                )
            )

    max_items = max(1, min(int(limit), 50))
    q_low = (query or "").lower()
    loc_low = (location or "").lower()
    client_override = _HTTP_CLIENT_OVERRIDE.get()
    collected: list[Posting] = []
    errors: list[str] = []

    def _get(url: str, params: dict[str, Any] | None = None) -> httpx.Response:
        if client_override is not None:
            return request_with_retry(lambda: client_override.get(url, params=params, timeout=ADZUNA_TIMEOUT_SECONDS))
        with httpx.Client(timeout=ADZUNA_TIMEOUT_SECONDS) as client:
            return request_with_retry(lambda: client.get(url, params=params))

    # 1. Try Remotive (remote tech jobs, supports search param)
    try:
        resp = _get("https://remotive.com/api/remote-jobs", params={"search": query, "limit": max_items})
        for job in (resp.json().get("jobs") or [])[:max_items]:
            loc = str(job.get("candidate_required_location") or "Worldwide")
            if loc_low and loc_low not in loc.lower() and "worldwide" not in loc.lower() and "anywhere" not in loc.lower():
                continue
            collected.append(
                Posting(
                    id=f"remotive_{job.get('id')}",
                    source="public_fallback",
                    title=str(job.get("title") or ""),
                    company=str(job.get("company_name") or "Unknown"),
                    location=loc,
                    created_at=job.get("publication_date"),
                    description=str(job.get("description") or "")[:600],
                    url=str(job.get("url") or ""),
                    contract_type=job.get("job_type"),
                )
            )
    except Exception as exc:  # pragma: no cover - defensive fallback
        errors.append(f"Remotive: {exc}")

    # 2. Supplement with Arbeitnow if still sparse
    if len(collected) < max_items:
        try:
            resp = _get("https://www.arbeitnow.com/api/job-board-api")
            for idx, job in enumerate(resp.json().get("data") or []):
                title = str(job.get("title") or "")
                desc = str(job.get("description") or "")
                loc = str(job.get("location") or "")
                if q_low and q_low not in title.lower() and q_low not in desc.lower():
                    continue
                if loc_low and loc_low not in loc.lower() and not job.get("remote"):
                    continue
                collected.append(
                    Posting(
                        id=f"arbeitnow_{job.get('slug') or idx}",
                        source="public_fallback",
                        title=title,
                        company=str(job.get("company_name") or "Unknown"),
                        location=loc or ("Remote" if job.get("remote") else ""),
                        description=desc[:600],
                        url=str(job.get("url") or ""),
                    )
                )
                if len(collected) >= max_items:
                    break
        except Exception as exc:  # pragma: no cover - defensive fallback
            errors.append(f"Arbeitnow: {exc}")

    if not collected and errors:
        return json.dumps(
            _make_tool_result(status="error", source="public_fallback", postings=[], error="; ".join(errors))
        )

    return json.dumps(
        _make_tool_result(
            status="ok",
            source="public_fallback",
            postings=collected[:max_items],
            api_total_matches=None,
            note="Fallback public API (no total market count or structured salary guarantees).",
        )
    )


ALL_JOB_TOOLS = [search_adzuna_jobs, search_public_jobs]
