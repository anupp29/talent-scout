"""Posting normalisation and cross-round global deduplication."""

from __future__ import annotations

import re
from urllib.parse import urlparse, urlunparse

from scout.schemas.brief import DedupeStats, Posting

_COMPANY_SUFFIX_RE = re.compile(
    r"\b(?:private limited|pvt\.?\s*ltd|limited|ltd|incorporated|inc|"
    r"llc|llp|corp|corporation|gmbh|plc|co)\b\.?",
    flags=re.IGNORECASE,
)
_TITLE_NOISE_RE = re.compile(
    r"(\[(?:urgent|hiring|remote|hybrid|onsite)\]|"
    r"\((?:remote|hybrid|onsite|wfh|contract|full[- ]time|part[- ]time)\))",
    flags=re.IGNORECASE,
)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_WS_RE = re.compile(r"\s+")

CITY_SYNONYMS: dict[str, str] = {
    "bengaluru": "bangalore",
    "bombay": "mumbai",
    "gurugram": "gurgaon",
    "madras": "chennai",
    "calcutta": "kolkata",
    "nyc": "new york",
    "new york city": "new york",
    "sf": "san francisco",
}


def normalise_whitespace(text: str) -> str:
    return _WS_RE.sub(" ", (text or "").strip())


def normalise_company(name: str) -> str:
    cleaned = normalise_whitespace(name).lower()
    cleaned = _COMPANY_SUFFIX_RE.sub(" ", cleaned)
    cleaned = _NON_ALNUM_RE.sub(" ", cleaned)
    return normalise_whitespace(cleaned) or "unknown"


def normalise_location(loc: str) -> str:
    cleaned = normalise_whitespace(loc).lower()
    # Keep city/primary part before state/country if comma-separated, while preserving key tokens
    parts = [normalise_whitespace(p) for p in cleaned.split(",") if normalise_whitespace(p)]
    if parts:
        city = CITY_SYNONYMS.get(parts[0], parts[0])
        parts[0] = city
        cleaned = ", ".join(parts[:2])
    cleaned = _NON_ALNUM_RE.sub(" ", cleaned)
    return normalise_whitespace(cleaned)


def normalise_title_key(title: str) -> str:
    cleaned = _TITLE_NOISE_RE.sub(" ", title or "").lower()
    cleaned = _NON_ALNUM_RE.sub(" ", cleaned)
    return normalise_whitespace(cleaned)


def clean_display_title(title: str) -> str:
    """Clean display title while preserving human casing for title frequency ranking."""
    cleaned = _TITLE_NOISE_RE.sub(" ", title or "")
    cleaned = re.sub(r"\s*[-|–]\s*(remote|hybrid|wfh|bangalore|bengaluru|india|usa|tx).*$", "", cleaned, flags=re.IGNORECASE)
    return normalise_whitespace(cleaned)


def canonical_url(url: str) -> str:
    if not url:
        return ""
    parsed = urlparse(url.strip())
    return urlunparse((parsed.scheme.lower(), parsed.netloc.lower(), parsed.path.rstrip("/"), "", "", ""))


def _completeness_score(posting: Posting) -> tuple[int, int, int]:
    """Higher tuple wins when picking the canonical copy among duplicates."""
    has_real_salary = 1 if ((posting.salary_min is not None or posting.salary_max is not None) and not posting.salary_is_predicted) else 0
    has_company = 1 if posting.company and posting.company.lower() != "unknown" else 0
    return (has_real_salary, has_company, len(posting.description or ""))


def dedupe_postings(raw_postings: list[Posting]) -> tuple[list[Posting], DedupeStats]:
    """Deduplicate postings across all fetch rounds without double-counting prior rounds.

    Duplicate detection matches on:
    1) identical (source, id)
    2) identical canonical URL (ignoring tracking query parameters)
    3) identical normalised (title, company, location) composite key
    """
    if not raw_postings:
        return [], DedupeStats(total_raw=0, unique_count=0, duplicates_removed=0, duplicate_rate=0.0)

    seen_ids: dict[tuple[str, str], int] = {}
    seen_urls: dict[str, int] = {}
    seen_composites: dict[tuple[str, str, str], int] = {}
    kept: list[Posting] = []

    for posting in raw_postings:
        id_key = (posting.source, str(posting.id))
        url_key = canonical_url(posting.url)
        comp_key = (
            normalise_title_key(posting.title),
            normalise_company(posting.company),
            normalise_location(posting.location),
        )

        match_idx: int | None = None
        if id_key in seen_ids:
            match_idx = seen_ids[id_key]
        elif url_key and url_key in seen_urls:
            match_idx = seen_urls[url_key]
        elif comp_key[0] and comp_key in seen_composites:
            match_idx = seen_composites[comp_key]

        if match_idx is not None:
            if _completeness_score(posting) > _completeness_score(kept[match_idx]):
                kept[match_idx] = posting
            continue

        idx = len(kept)
        kept.append(posting)
        seen_ids[id_key] = idx
        if url_key:
            seen_urls[url_key] = idx
        if comp_key[0]:
            seen_composites[comp_key] = idx

    total_raw = len(raw_postings)
    unique_count = len(kept)
    dupes = total_raw - unique_count
    rate = round(dupes / total_raw, 4) if total_raw > 0 else 0.0
    return kept, DedupeStats(
        total_raw=total_raw,
        unique_count=unique_count,
        duplicates_removed=dupes,
        duplicate_rate=rate,
    )
