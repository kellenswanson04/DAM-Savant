"""Sidearm card and list roster layouts."""

from __future__ import annotations

from typing import Any

import pandas as pd
from bs4 import BeautifulSoup, Tag

from scraper.schema import (
    absolute_url,
    empty_to_none,
    finalize_players,
    height_to_inches,
    parse_bats_throws,
    parse_weight_lbs,
    pick_image_url,
)

_SKIP_NAMES = {"full bio", "bio", "stats", "media"}
_STAFF_MARKERS = ("/coach", "/staff", "coach", "trainer", "director", "staff")


def _is_staff(bio: str | None, position: str | None) -> bool:
    blob = f"{bio or ''} {position or ''}".casefold()
    return any(marker in blob for marker in ("/coaches/", "/staff/", "/coach")) or any(
        word in (position or "").casefold() for word in ("coach", "trainer", "director", "staff")
    )


def _text(node: Tag | None) -> str | None:
    if node is None:
        return None
    return empty_to_none(node.get_text(" ", strip=True))


def _name_from_links(item: Tag) -> str | None:
    for anchor in item.select("a[href*='/roster/']"):
        text = empty_to_none(anchor.get_text(" ", strip=True))
        if text and text.casefold() not in _SKIP_NAMES:
            return text
    return None


def scrape_sidearm_list(html: str, *, base_url: str, trackman_code: str) -> pd.DataFrame:
    """Parse ``li.sidearm-roster-player`` list templates."""
    soup = BeautifulSoup(html, "lxml")
    rows: list[dict[str, Any]] = []
    for item in soup.select("li.sidearm-roster-player"):
        name = _text(item.select_one(".sidearm-roster-player-name a")) or _name_from_links(item)
        if not name:
            continue
        height = _text(item.select_one(".sidearm-roster-player-height"))
        bats, throws = parse_bats_throws(_text(item.select_one(".sidearm-roster-player-custom1")))
        bio = item.get("data-player-url") or None
        if not bio:
            link = item.select_one("a[href*='/roster/']")
            bio = link.get("href") if link is not None else None
        hometown = _text(item.select_one(".sidearm-roster-player-hometown"))
        rows.append(
            {
                "player": name,
                "jersey": _text(item.select_one(".sidearm-roster-player-jersey-number")),
                "position": _text(item.select_one(".sidearm-roster-player-position-long-short"))
                or _text(item.select_one(".sidearm-roster-player-position")),
                "height": height,
                "height_in": height_to_inches(height),
                "weight": parse_weight_lbs(_text(item.select_one(".sidearm-roster-player-weight"))),
                "bats": bats,
                "throws": throws,
                "class": _text(item.select_one(".sidearm-roster-player-academic-year")),
                "hometown": hometown,
                "headshot_url": pick_image_url(item.find("img"), base_url),
                "bio_url": absolute_url(base_url, bio),
            }
        )
    return finalize_players(rows, trackman_code)


def scrape_sidearm_cards(html: str, *, base_url: str, trackman_code: str) -> pd.DataFrame:
    """Parse Sidearm / WMT roster card layouts."""
    soup = BeautifulSoup(html, "lxml")
    items = soup.select(".roster-card-item, .roster-list-item, .roster-card")
    rows: list[dict[str, Any]] = []
    for item in items:
        name = (
            _text(item.select_one("[class*='__title-link']"))
            or _text(item.select_one("[class*='__title']"))
            or _name_from_links(item)
        )
        if not name:
            continue
        jersey_el = item.select_one("[class*='jersey-number'], [class*='__number']")
        fields = item.select_one("[class*='profile-fields']")
        field_text = fields.get_text(" | ", strip=True) if fields is not None else ""
        height = None
        weight = None
        klass = None
        # Card field rows are often "6-1 | 217 | Junior".
        parts = [part.strip() for part in field_text.split("|") if part.strip()]
        for part in parts:
            if height is None and height_to_inches(part) is not None and len(part) <= 8:
                height = part
            elif weight is None and part.replace("lbs", "").replace("lb", "").strip().isdigit():
                weight = parse_weight_lbs(part)
            elif klass is None and part.casefold()[:2] in {"fr", "so", "jr", "sr", "gr"}:
                klass = part
            elif klass is None and part.casefold() in {"freshman", "sophomore", "junior", "senior", "graduate"}:
                klass = part
        link = item.select_one("a[href*='/roster/']")
        bio = link.get("href") if link is not None else None
        position = _text(item.select_one("[class*='__position']"))
        if "staff" in " ".join(item.get("class") or []) or _is_staff(bio, position):
            continue
        rows.append(
            {
                "player": name,
                "jersey": _text(jersey_el),
                "position": position,
                "height": height,
                "height_in": height_to_inches(height),
                "weight": weight if isinstance(weight, int) else parse_weight_lbs(weight),
                "bats": None,
                "throws": None,
                "class": klass,
                "hometown": None,
                "headshot_url": pick_image_url(item.find("img"), base_url),
                "bio_url": absolute_url(base_url, bio),
            }
        )
    return finalize_players(rows, trackman_code)
