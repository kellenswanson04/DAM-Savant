"""Classify a roster page's platform from its HTML."""

from __future__ import annotations

from bs4 import BeautifulSoup

from scraper.adapters.embedded import extract_json_array
from scraper.adapters.pipeline import scrape_roster_html
from scraper.nuxt import extract_nuxt_players


def detect_platform(html: str, *, base_url: str = "https://example.com/roster", trackman_code: str = "TEST") -> str:
    """Return a platform label for roster HTML.

    Labels: ``nuxt``, ``sidearm_list``, ``sidearm_cards``, ``sidearm_table``,
    ``presto``, ``js_rendered``, ``unknown``.
    """
    if not html or len(html) < 200:
        return "unknown"
    lowered = html.casefold()
    soup = BeautifulSoup(html, "lxml")
    players = extract_nuxt_players(html)
    if len(players) >= 5:
        return "nuxt"
    embedded = extract_json_array(html, "players") or []
    if len([item for item in embedded if isinstance(item, dict)]) >= 5:
        return "embedded_json"
    if soup.select("li.sidearm-roster-player"):
        return "sidearm_list"
    if soup.select(".roster-card-item, .roster-list-item, .roster-card"):
        return "sidearm_cards"
    frame, adapter = scrape_roster_html(html, base_url=base_url, trackman_code=trackman_code)
    if adapter == "table" and len(frame) >= 5:
        return "sidearm_table" if "sidearm" in lowered else "table"
    if "prestosports" in lowered or "presto" in lowered:
        return "presto"
    if len(frame) >= 5:
        return adapter
    # App shell with little roster markup usually needs a browser.
    empty_player_shell = "sidearm-roster-players-container" in lowered and not soup.select("li.sidearm-roster-player")
    if empty_player_shell or (("__nuxt" in lowered or 'id="__nuxt_data__"' in lowered or 'id="app"' in lowered) and len(frame) < 5):
        return "js_rendered"
    return "unknown"
