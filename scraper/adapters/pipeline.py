"""Run roster adapters and keep the richest non-invented result."""

from __future__ import annotations

import pandas as pd

from scraper.adapters.embedded import scrape_embedded_players, scrape_jsonld
from scraper.adapters.nuxt_adapter import scrape_nuxt
from scraper.adapters.sidearm import scrape_sidearm_cards, scrape_sidearm_list
from scraper.adapters.tables import scrape_tables
from bs4 import BeautifulSoup

from scraper.schema import PLAYER_COLUMNS, empty_player_frame, filled_ratio, normalize_person_name, pick_image_url

# Reliability order from the task: embedded JSON, then cards/list, then tables.
ADAPTERS = (
    ("nuxt", scrape_nuxt),
    ("embedded_json", scrape_embedded_players),
    ("sidearm_list", scrape_sidearm_list),
    ("sidearm_cards", scrape_sidearm_cards),
    ("table", scrape_tables),
    ("jsonld", scrape_jsonld),
)

_FILL_FIELDS = (
    "jersey",
    "position",
    "height",
    "weight",
    "bats",
    "throws",
    "class",
    "hometown",
    "headshot_url",
    "bio_url",
)


def _score(frame: pd.DataFrame) -> tuple[float, int]:
    """Prefer the adapter that fills more real fields, then the larger roster."""
    if frame is None or frame.empty:
        return (0.0, 0)
    filled = sum(filled_ratio(frame, field) for field in _FILL_FIELDS) / len(_FILL_FIELDS)
    return (len(frame) * (0.35 + filled), len(frame))


def _merge_missing(primary: pd.DataFrame, secondary: pd.DataFrame) -> pd.DataFrame:
    """Fill null primary fields from another adapter when the same player matches."""
    if primary.empty or secondary.empty:
        return primary
    lookup: dict[str, pd.Series] = {}
    for _, row in secondary.iterrows():
        key = normalize_person_name(row.get("player"))
        if key and key not in lookup:
            lookup[key] = row
    rows = []
    for _, row in primary.iterrows():
        other = lookup.get(normalize_person_name(row.get("player")))
        updated = row.to_dict()
        if other is not None:
            for field in list(_FILL_FIELDS) + ["height_in"]:
                current = updated.get(field)
                missing = current is None or (isinstance(current, float) and pd.isna(current)) or str(current).strip() == ""
                if missing and field in other and pd.notna(other[field]) and str(other[field]).strip():
                    updated[field] = other[field]
        rows.append(updated)
    return pd.DataFrame(rows)[PLAYER_COLUMNS]


def _looks_like_players(frame: pd.DataFrame) -> bool:
    """Reject staff-only parses that have names but no player bio fields."""
    if frame.empty:
        return False
    bios = frame["bio_url"].fillna("").astype(str).str.casefold() if "bio_url" in frame.columns else pd.Series(dtype=str)
    if len(bios) and bios.str.contains("/coaches/|/staff/").mean() >= 0.6:
        return False
    playerish = 0
    for field in ("jersey", "height", "class", "position"):
        if field in frame.columns and filled_ratio(frame, field) >= 0.4:
            playerish += 1
    return playerish >= 1 or len(frame) >= 15


def fill_headshots_from_html(html: str, frame: pd.DataFrame, base_url: str) -> pd.DataFrame:
    """Fill missing headshots from images whose alt or title matches the player name."""
    if frame.empty or filled_ratio(frame, "headshot_url") >= 0.95:
        return frame
    soup = BeautifulSoup(html, "lxml")
    by_name: dict[str, str] = {}
    for img in soup.find_all("img"):
        label = img.get("alt") or img.get("title")
        key = normalize_person_name(label)
        url = pick_image_url(img, base_url)
        if key and url and key not in by_name:
            by_name[key] = url
    if not by_name:
        return frame
    updated = frame.copy()
    for idx, row in updated.iterrows():
        current = row.get("headshot_url")
        if current is not None and str(current).startswith("http"):
            continue
        url = by_name.get(normalize_person_name(row.get("player")))
        if url:
            updated.at[idx, "headshot_url"] = url
    return updated


def scrape_roster_html(
    html: str,
    *,
    base_url: str,
    trackman_code: str,
) -> tuple[pd.DataFrame, str]:
    """Return the best roster frame and the adapter name that produced it."""
    results: list[tuple[str, pd.DataFrame]] = []
    for name, adapter in ADAPTERS:
        try:
            frame = adapter(html, base_url=base_url, trackman_code=trackman_code)
        except Exception:
            continue
        if frame is not None and not frame.empty and _looks_like_players(frame):
            results.append((name, frame))
    if not results:
        return empty_player_frame(), "none"
    results.sort(key=lambda item: _score(item[1]), reverse=True)
    # Visible HTML cards/lists/tables outrank a Nuxt payload when both have the roster,
    # because some WMT payloads keep an older player profile beside the current roster.
    visible = [item for item in results if item[0] in {"sidearm_list", "sidearm_cards", "table", "embedded_json"}]
    if visible:
        visible.sort(key=lambda item: _score(item[1]), reverse=True)
        best_name, best = visible[0]
        for name, other in results:
            if name != best_name:
                best = _merge_missing(best, other)
        best = fill_headshots_from_html(html, best, base_url)
        return best.reset_index(drop=True), best_name
    best_name, best = results[0]
    for _, other in results[1:]:
        best = _merge_missing(best, other)
    best = fill_headshots_from_html(html, best, base_url)
    return best.reset_index(drop=True), best_name
