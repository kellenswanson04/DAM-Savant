"""Build roster and stats URLs from the school index ``baseball_link`` values."""

from __future__ import annotations

import re


def absolute_baseball_url(link: str | None) -> str | None:
    """Turn an index link such as ``utsports.com/sports/baseball`` into https URL."""
    text = str(link or "").strip()
    if not text or text.casefold() in {"nan", "none"}:
        return None
    if not re.match(r"^https?://", text, re.I):
        text = "https://" + text.lstrip("/")
    return text.rstrip("/")


def roster_url(link: str | None, override: str | None = None) -> str | None:
    """Roster URL is the baseball link plus ``/roster``, unless overridden."""
    if override:
        return absolute_baseball_url(override)
    base = absolute_baseball_url(link)
    if not base:
        return None
    if base.lower().endswith("/roster"):
        return base
    return f"{base}/roster"


def stats_url(link: str | None, season: int = 2026, override: str | None = None) -> str | None:
    """Season stats URL, defaulting to ``{baseball_link}/stats/{season}``."""
    if override:
        return absolute_baseball_url(override)
    base = absolute_baseball_url(link)
    if not base:
        return None
    return f"{base}/stats/{season}"


def roster_season_urls(link: str | None, season: int = 2026) -> list[str]:
    """Candidate roster URLs for a specific season, Sidearm and WMT styles."""
    base = absolute_baseball_url(link)
    if not base:
        return []
    if base.lower().endswith("/roster"):
        base = base[: -len("/roster")]
    return [
        f"{base}/roster/{season}",
        f"{base}/roster/season/{season}",
    ]


def stats_fallback_urls(link: str | None, season: int = 2026) -> list[str]:
    """Alternate stats URLs used when ``/stats/{season}`` has no tables."""
    base = absolute_baseball_url(link)
    if not base:
        return []
    return [
        f"{base}/stats/{season}",
        f"{base}/stats",
        f"{base}/stats/season/{season}",
        f"{base}/cumestats",
    ]
