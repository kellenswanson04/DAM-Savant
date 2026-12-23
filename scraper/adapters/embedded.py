"""Adapters for embedded roster JSON and JSON-LD person lists."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
from bs4 import BeautifulSoup

from scraper.schema import (
    absolute_url,
    empty_to_none,
    finalize_players,
    format_height,
    height_to_inches,
    parse_bats_throws,
    parse_weight_lbs,
)


def extract_json_array(html: str, key: str) -> list[Any] | None:
    """Return the JSON array that follows ``\"key\"`` in raw HTML, if present."""
    marker = f'"{key}"'
    pos = html.find(marker)
    if pos < 0:
        return None
    bracket = html.find("[", pos)
    if bracket < 0:
        return None
    depth = 0
    end = bracket
    for index in range(bracket, len(html)):
        char = html[index]
        if char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth == 0:
                end = index + 1
                break
    else:
        return None
    try:
        data = json.loads(html[bracket:end])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, list) else None


def _hometown(player: dict[str, Any]) -> str | None:
    hometown = empty_to_none(player.get("hometown"))
    school = empty_to_none(player.get("highschool") or player.get("high_school") or player.get("highSchool"))
    if hometown and school:
        return f"{hometown} / {school}"
    return hometown or school


def _image_from_embedded(player: dict[str, Any], base_url: str) -> str | None:
    image = player.get("image")
    if isinstance(image, dict):
        for key in ("fullpath", "url", "absoluteUrl", "absolute_url"):
            url = absolute_url(base_url, image.get(key))
            if url:
                return url
    if isinstance(image, str):
        return absolute_url(base_url, image)
    return None


def scrape_embedded_players(html: str, *, base_url: str, trackman_code: str) -> pd.DataFrame:
    """Parse Sidearm ``\"players\":[...]`` JSON embedded in classic roster pages."""
    rows: list[dict[str, Any]] = []
    for key in ("players", "roster"):
        entries = extract_json_array(html, key)
        if not entries:
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            first = empty_to_none(entry.get("first_name") or entry.get("firstName"))
            last = empty_to_none(entry.get("last_name") or entry.get("lastName"))
            name = empty_to_none(entry.get("roster_display_title") or entry.get("full_name"))
            if not name:
                name = " ".join(part for part in (first, last) if part) or None
            if not name:
                continue
            # Staff objects sometimes share a players-like array; require a player signal.
            if not any(entry.get(field) not in (None, "") for field in ("jersey_number", "jerseyNumber", "rp_id", "player_id", "height_feet", "heightFeet")):
                continue
            height = format_height(
                entry.get("height_feet", entry.get("heightFeet")),
                entry.get("height_inches", entry.get("heightInches")),
            )
            bats, throws = parse_bats_throws(entry.get("custom1") or entry.get("bats_throws"))
            bio = entry.get("url") or entry.get("bio_url")
            rows.append(
                {
                    "player": name,
                    "jersey": entry.get("jersey_number", entry.get("jerseyNumber")),
                    "position": empty_to_none(entry.get("position_short") or entry.get("positionShort") or entry.get("position_long")),
                    "height": height,
                    "height_in": height_to_inches(height),
                    "weight": parse_weight_lbs(entry.get("weight")),
                    "bats": bats,
                    "throws": throws,
                    "class": empty_to_none(entry.get("academic_year_short") or entry.get("academicYearShort") or entry.get("academic_year_long")),
                    "hometown": _hometown(entry),
                    "headshot_url": _image_from_embedded(entry, base_url),
                    "bio_url": absolute_url(base_url, bio),
                }
            )
        if len(rows) >= 5:
            break
        rows = []
    return finalize_players(rows, trackman_code)


def _walk_jsonld(node: Any, people: list[dict[str, Any]]) -> None:
    if isinstance(node, list):
        for child in node:
            _walk_jsonld(child, people)
        return
    if not isinstance(node, dict):
        return
    types = node.get("@type")
    type_list = types if isinstance(types, list) else [types]
    if "Person" in type_list and empty_to_none(node.get("name")):
        people.append(node)
    for key in ("item", "itemListElement", "@graph"):
        if key in node:
            _walk_jsonld(node[key], people)


def scrape_jsonld(html: str, *, base_url: str, trackman_code: str) -> pd.DataFrame:
    """Parse schema.org Person entries from roster JSON-LD.

    JSON-LD usually has name, photo, and a bio URL, and rarely height or class.
    """
    soup = BeautifulSoup(html, "lxml")
    people: list[dict[str, Any]] = []
    for script in soup.select('script[type="application/ld+json"]'):
        raw = script.string or script.get_text()
        if not raw:
            continue
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            continue
        _walk_jsonld(payload, people)
    rows: list[dict[str, Any]] = []
    for person in people:
        image = person.get("image")
        image_url = None
        if isinstance(image, dict):
            image_url = absolute_url(base_url, image.get("url"))
        elif isinstance(image, str):
            image_url = absolute_url(base_url, image)
        bio = absolute_url(base_url, person.get("url"))
        if bio and any(token in bio for token in ("/coach", "/staff", "coach")):
            continue
        rows.append(
            {
                "player": empty_to_none(person.get("name")),
                "jersey": None,
                "position": None,
                "height": None,
                "height_in": None,
                "weight": None,
                "bats": None,
                "throws": None,
                "class": None,
                "hometown": None,
                "headshot_url": image_url,
                "bio_url": bio,
            }
        )
    return finalize_players(rows, trackman_code)
