"""Node 1: intake — normalises raw input, maps market, loads LangGraph Store preferences."""

from __future__ import annotations

from typing import Any

from langgraph.store.base import BaseStore

from scout.config import MARKETS
from scout.schemas.brief import MarketInfo, RawRequest, ResolvedRequest
from scout.state.models import ScoutState

LOCATION_TO_COUNTRY: dict[str, str] = {
    # India
    "india": "in", "bangalore": "in", "bengaluru": "in", "mumbai": "in", "bombay": "in",
    "delhi": "in", "new delhi": "in", "ncr": "in", "gurgaon": "in", "gurugram": "in",
    "noida": "in", "hyderabad": "in", "pune": "in", "chennai": "in", "kolkata": "in",
    "ahmedabad": "in", "jaipur": "in", "kochi": "in", "karnataka": "in", "maharashtra": "in",
    # United States (all 50 states + major tech/hiring hubs; avoid ambiguous 2-letter codes like 'in', 'or', 'me', 'hi', 'id', 'ok')
    "us": "us", "usa": "us", "united states": "us", "america": "us", "remote us": "us",
    "alabama": "us", "alaska": "us", "arizona": "us", "arkansas": "us", "california": "us",
    "colorado": "us", "connecticut": "us", "delaware": "us", "florida": "us", "georgia": "us",
    "hawaii": "us", "idaho": "us", "illinois": "us", "indiana": "us", "iowa": "us",
    "kansas": "us", "kentucky": "us", "louisiana": "us", "maine": "us", "maryland": "us",
    "massachusetts": "us", "michigan": "us", "minnesota": "us", "mississippi": "us", "missouri": "us",
    "montana": "us", "nebraska": "us", "nevada": "us", "new hampshire": "us", "new jersey": "us",
    "new mexico": "us", "new york": "us", "north carolina": "us", "north dakota": "us", "ohio": "us",
    "oklahoma": "us", "oregon": "us", "pennsylvania": "us", "rhode island": "us", "south carolina": "us",
    "south dakota": "us", "tennessee": "us", "texas": "us", "utah": "us", "vermont": "us",
    "virginia": "us", "washington": "us", "west virginia": "us", "wisconsin": "us", "wyoming": "us",
    "tx": "us", "ca": "us", "ny": "us", "nj": "us", "ma": "us", "il": "us", "wa": "us", "ga": "us",
    "nc": "us", "va": "us", "co": "us", "az": "us", "mi": "us", "mn": "us", "tn": "us", "ut": "us",
    "austin": "us", "dallas": "us", "houston": "us", "san antonio": "us", "nyc": "us",
    "san francisco": "us", "sf": "us", "los angeles": "us", "san diego": "us", "san jose": "us",
    "seattle": "us", "chicago": "us", "boston": "us", "atlanta": "us", "denver": "us",
    "miami": "us", "phoenix": "us", "charlotte": "us", "raleigh": "us", "detroit": "us",
    "minneapolis": "us", "philadelphia": "us", "portland": "us", "salt lake city": "us", "nashville": "us",
    # United Kingdom
    "uk": "gb", "gb": "gb", "united kingdom": "gb", "england": "gb", "britain": "gb",
    "london": "gb", "manchester": "gb", "birmingham": "gb", "edinburgh": "gb", "bristol": "gb",
    # Canada
    "canada": "ca", "toronto": "ca", "vancouver": "ca", "montreal": "ca", "ottawa": "ca", "calgary": "ca",
    # Australia
    "australia": "au", "sydney": "au", "melbourne": "au", "brisbane": "au", "perth": "au",
    # Europe & others supported by Adzuna
    "germany": "de", "berlin": "de", "munich": "de", "frankfurt": "de", "hamburg": "de",
    "france": "fr", "paris": "fr", "lyon": "fr",
    "netherlands": "nl", "amsterdam": "nl", "rotterdam": "nl",
    "singapore": "sg",
    "south africa": "za", "johannesburg": "za", "cape town": "za",
    "brazil": "br", "sao paulo": "br",
    "poland": "pl", "warsaw": "pl", "krakow": "pl",
}


def infer_market(location: str, requested_currency: str | None = None) -> MarketInfo:
    """Map a free-text location string to an Adzuna market config."""
    loc_low = " ".join((location or "").lower().replace(",", " ").split())
    country_code: str | None = None

    if loc_low in LOCATION_TO_COUNTRY:
        country_code = LOCATION_TO_COUNTRY[loc_low]
    else:
        # Token/phrase scan longest-first
        for key in sorted(LOCATION_TO_COUNTRY.keys(), key=len, reverse=True):
            if f" {key} " in f" {loc_low} ":
                country_code = LOCATION_TO_COUNTRY[key]
                break

    if country_code and country_code in MARKETS:
        m = MARKETS[country_code]
        rep_curr = (requested_currency or m.currency).upper()
        return MarketInfo(
            country_code=m.country_code,
            country_name=m.country_name,
            market_currency=m.currency,
            reporting_currency=rep_curr,
            is_supported=True,
        )

    return MarketInfo(
        country_code="us",
        country_name="Unsupported",
        market_currency="USD",
        reporting_currency=(requested_currency or "USD").upper(),
        is_supported=False,
    )


def intake_node(state: ScoutState, *, store: BaseStore | None = None) -> dict[str, Any]:
    """Validate raw request, infer market, and load user preferences from LangGraph Store."""
    raw = state["request"]
    if isinstance(raw, dict):
        raw = RawRequest.model_validate(raw)

    user_id = state.get("user_id") or "default_csm"
    prefs_applied: dict[str, str] = {}
    notes: list[str] = []

    stored_currency: str | None = None
    stored_work_mode: str | None = None

    if store is not None:
        item = store.get(("preferences", user_id), "user_prefs")
        if item and isinstance(item.value, dict):
            stored_currency = item.value.get("preferred_currency")
            stored_work_mode = item.value.get("default_work_mode")

    effective_currency = raw.currency or stored_currency
    if not raw.currency and stored_currency:
        prefs_applied["currency"] = stored_currency
        notes.append(f"intake: recalled preferred_currency={stored_currency} from Store for user_id='{user_id}'.")

    effective_work_mode = raw.work_mode
    if raw.work_mode == "any" and stored_work_mode and stored_work_mode in ("remote", "hybrid", "onsite"):
        effective_work_mode = stored_work_mode  # type: ignore[assignment]
        prefs_applied["work_mode"] = stored_work_mode
        notes.append(f"intake: recalled default_work_mode={stored_work_mode} from Store.")

    market = infer_market(raw.location, effective_currency)
    notes.append(
        f"intake: role='{raw.role}', location='{raw.location}' -> "
        f"market={market.country_code if market.is_supported else 'UNSUPPORTED'} ({market.reporting_currency})."
    )

    resolved = ResolvedRequest(
        role=raw.role.strip(),
        location=raw.location.strip(),
        country_code=market.country_code,
        seniority=raw.seniority,
        work_mode=effective_work_mode,
        currency=market.reporting_currency,
        assumptions=[],
    )

    return {
        "user_id": user_id,
        "request": raw,
        "market": market,
        "preferences_applied": prefs_applied,
        "resolved_request": resolved,
        "clarification_round": 0,
        "retry_count": 0,
        "tool_calls_in_round": 0,
        "status": "running",
        "nodes_visited": ["intake"],
        "run_notes": notes,
    }
