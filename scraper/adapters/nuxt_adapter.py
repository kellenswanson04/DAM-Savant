"""Roster adapter for Nuxt embedded JSON (Sidearm camelCase and WMT snake_case)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from scraper.nuxt import extract_nuxt_players
from scraper.schema import (
    absolute_url,
    empty_to_none,
    finalize_players,
    format_height,
    height_to_inches,
    parse_bats_throws,
    parse_weight_lbs,
)


def _photo_url(player: dict[str, Any], base_url: str) -> str | None:
    image = player.get("image") or player.get("master_photo") or player.get("photo")
    if isinstance(image, dict):
        for key in ("absoluteUrl", "absolute_url", "url", "src"):
            url = absolute_url(base_url, image.get(key))
            if url:
                return url
    if isinstance(image, str):
        return absolute_url(base_url, image)
    return None


def _bio_url(player: dict[str, Any], base_url: str) -> str | None:
    for key in ("url", "rosterUrl", "bio_url"):
        url = absolute_url(base_url, player.get(key))
        if url:
            return url
    slug = empty_to_none(player.get("slug"))
    if slug and "/roster" in base_url:
        # WMT bio pages are typically ``{roster_url}/player/{slug}``.
        return absolute_url(base_url.rstrip("/") + "/", f"player/{slug}")
    player_id = player.get("rosterPlayerId") or player.get("id")
    last = empty_to_none(player.get("lastName") or player.get("last_name"))
    first = empty_to_none(player.get("firstName") or player.get("first_name"))
    if player_id and last and first and "/roster" in base_url:
        slug_guess = f"{first}-{last}".lower().replace(" ", "-")
        return absolute_url(base_url.rstrip("/") + "/", f"{slug_guess}/{player_id}")
    return None


def scrape_nuxt(html: str, *, base_url: str, trackman_code: str) -> pd.DataFrame:
    """Parse players from a Nuxt ``__NUXT_DATA__`` roster payload."""
    rows: list[dict[str, Any]] = []
    for player in extract_nuxt_players(html):
        first = empty_to_none(player.get("firstName") or player.get("first_name"))
        last = empty_to_none(player.get("lastName") or player.get("last_name"))
        full = empty_to_none(player.get("full_name"))
        nested = player.get("player") if isinstance(player.get("player"), dict) else {}
        if not first and not last and nested:
            first = empty_to_none(nested.get("firstName") or nested.get("first_name"))
            last = empty_to_none(nested.get("lastName") or nested.get("last_name"))
            full = empty_to_none(nested.get("full_name") or nested.get("fullName"))
        name = full or " ".join(part for part in (first, last) if part)
        bats, throws = parse_bats_throws(player.get("custom1") or player.get("bats"))
        feet = player.get("heightFeet", player.get("height_feet"))
        inches = player.get("heightInches", player.get("height_inches"))
        height = format_height(feet, inches)
        position = player.get("positionShort") or player.get("player_position")
        if isinstance(position, dict):
            position = position.get("abbreviation") or position.get("name") or position.get("title")
        klass = player.get("academicYearShort") or player.get("class_level")
        if isinstance(klass, dict):
            klass = klass.get("abbreviation") or klass.get("name") or klass.get("title")
        hometown = empty_to_none(player.get("hometown") or nested.get("hometown"))
        high_school = empty_to_none(
            player.get("highSchool") or player.get("high_school") or nested.get("high_school") or nested.get("highSchool")
        )
        if hometown and high_school:
            hometown = f"{hometown} / {high_school}"
        elif high_school and not hometown:
            hometown = high_school
        rows.append(
            {
                "player": name,
                "jersey": player.get("jerseyNumber", player.get("jersey_number")),
                "position": empty_to_none(position),
                "height": height,
                "height_in": height_to_inches(height) if height else height_to_inches(
                    None if feet is None or inches is None else f"{feet}-{inches}"
                ),
                "weight": parse_weight_lbs(player.get("weight")),
                "bats": bats,
                "throws": throws,
                "class": empty_to_none(klass),
                "hometown": hometown,
                "headshot_url": _photo_url(player, base_url),
                "bio_url": _bio_url(player, base_url),
            }
        )
    return finalize_players(rows, trackman_code)
