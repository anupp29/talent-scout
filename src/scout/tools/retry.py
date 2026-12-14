"""HTTP retry helper with exponential backoff, jitter, and fast auth failure."""

from __future__ import annotations

import random
import time
from typing import Callable

import httpx

from scout.config import API_MAX_RETRIES


class AuthConfigurationError(RuntimeError):
    """Raised immediately on 401/403 or missing credentials."""


class NonRetryableAPIError(RuntimeError):
    """Raised immediately on 4xx client errors (other than 429)."""


class RetryExhaustedError(RuntimeError):
    """Raised after timeouts, 429, or 5xx persist across all retry attempts."""


def request_with_retry(
    fn: Callable[[], httpx.Response],
    max_retries: int = API_MAX_RETRIES,
    base_delay: float = 0.75,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> httpx.Response:
    """Execute an HTTP call with backoff + jitter on timeouts, 429, and 5xx.

    Never retries 401/403 (authentication) or other 4xx client errors.
    """
    last_exc: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            resp = fn()
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_exc = exc
            if attempt >= max_retries:
                raise RetryExhaustedError(f"Network/timeout error after {max_retries + 1} attempts: {exc}") from exc
            delay = base_delay * (2**attempt) + random.uniform(0.0, 0.25)
            sleep_fn(delay)
            continue

        status = resp.status_code
        if 200 <= status < 300:
            return resp

        if status in (401, 403):
            raise AuthConfigurationError(
                f"Authentication failed (HTTP {status}). Check ADZUNA_APP_ID / ADZUNA_APP_KEY in .env (see README)."
            )

        if status == 429 or status >= 500:
            last_exc = RuntimeError(f"HTTP {status}: {resp.text[:200]}")
            if attempt >= max_retries:
                raise RetryExhaustedError(
                    f"API returned HTTP {status} after {max_retries + 1} attempts."
                ) from last_exc
            retry_after = resp.headers.get("Retry-After")
            if retry_after and retry_after.isdigit():
                delay = min(float(retry_after), 10.0)
            else:
                delay = base_delay * (2**attempt) + random.uniform(0.0, 0.25)
            sleep_fn(delay)
            continue

        raise NonRetryableAPIError(f"Client error HTTP {status}: {resp.text[:200]}")

    raise RetryExhaustedError(f"Request failed: {last_exc}")
