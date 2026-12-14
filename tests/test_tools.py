"""Unit tests for retry logic, Adzuna fixture replay, and fallback tool behaviour (T3.1-T3.4)."""

from __future__ import annotations

import json
import httpx
import pytest

from scout.tools import (
    RetryExhaustedError,
    clear_replay_override,
    request_with_retry,
    search_adzuna_jobs,
    search_public_jobs,
    set_replay_override,
)
from scout.tools.retry import AuthConfigurationError, NonRetryableAPIError


def test_retry_succeeds_after_429_and_503():
    calls = {"n": 0}
    sleeps: list[float] = []

    def fake_req() -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, text="rate limited")
        if calls["n"] == 2:
            return httpx.Response(503, text="upstream down")
        return httpx.Response(200, json={"ok": True})

    resp = request_with_retry(fake_req, max_retries=3, base_delay=0.01, sleep_fn=sleeps.append)
    assert resp.status_code == 200
    assert calls["n"] == 3
    assert len(sleeps) == 2


def test_retry_fails_fast_on_401_and_400():
    calls = {"n": 0}

    def auth_fail() -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(401, text="bad key")

    with pytest.raises(AuthConfigurationError):
        request_with_retry(auth_fail, max_retries=3, sleep_fn=lambda _: None)
    assert calls["n"] == 1

    calls["n"] = 0

    def client_fail() -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(400, text="bad query")

    with pytest.raises(NonRetryableAPIError):
        request_with_retry(client_fail, max_retries=3, sleep_fn=lambda _: None)
    assert calls["n"] == 1


def test_retry_exhausts_on_timeout():
    def timeout_fn() -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    with pytest.raises(RetryExhaustedError):
        request_with_retry(timeout_fn, max_retries=2, base_delay=0.0, sleep_fn=lambda _: None)


def test_adzuna_replay_reads_saved_fixture_offline():
    tokens = set_replay_override(replay=True)
    try:
        out = json.loads(
            search_adzuna_jobs.invoke(
                {"country": "in", "what": "Data Analyst", "where": "Bangalore", "page": 1}
            )
        )
    finally:
        clear_replay_override(tokens)

    assert out["status"] == "ok"
    assert out["source"] == "adzuna"
    assert out["count_returned"] == 50
    assert out["api_total_matches"] == 639
    assert len(out["postings"]) == 50
    assert out["postings"][0]["salary_is_predicted"] is False


def test_adzuna_mock_429_returns_structured_error_without_raising(monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "dummy")
    monkeypatch.setenv("ADZUNA_APP_KEY", "dummy")

    transport = httpx.MockTransport(lambda req: httpx.Response(429, text="limit"))
    client = httpx.Client(transport=transport)
    tokens = set_replay_override(replay=False, client=client)
    try:
        # Patch sleep so test runs instantaneously
        import scout.tools.retry as retry_mod

        monkeypatch.setattr(retry_mod.time, "sleep", lambda _: None)
        out = json.loads(search_adzuna_jobs.invoke({"country": "us", "what": "Engineer", "where": "Austin"}))
    finally:
        clear_replay_override(tokens)
        client.close()

    assert out["status"] == "error"
    assert out["postings"] == []
    assert "429" in out["error"]


def test_public_fallback_mock_returns_labelled_postings():
    def handler(req: httpx.Request) -> httpx.Response:
        if "remotive.com" in str(req.url):
            return httpx.Response(
                200,
                json={
                    "jobs": [
                        {
                            "id": 101,
                            "title": "Data Analyst",
                            "company_name": "RemoteCo",
                            "candidate_required_location": "Worldwide",
                            "publication_date": "2026-12-10T00:00:00",
                            "description": "SQL and Python required",
                            "url": "https://remotive.com/jobs/101",
                            "job_type": "full_time",
                        }
                    ]
                },
            )
        return httpx.Response(200, json={"data": []})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    tokens = set_replay_override(replay=False, client=client)
    try:
        out = json.loads(search_public_jobs.invoke({"query": "Data Analyst", "location": ""}))
    finally:
        clear_replay_override(tokens)
        client.close()

    assert out["status"] == "ok"
    assert out["source"] == "public_fallback"
    assert out["count_returned"] == 1
    assert out["postings"][0]["source"] == "public_fallback"
