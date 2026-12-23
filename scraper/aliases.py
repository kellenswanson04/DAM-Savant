"""Header alias map so one table parser works across athletics-site templates."""

from __future__ import annotations

import re

# Canonical field -> normalized header aliases.
HEADER_ALIASES: dict[str, tuple[str, ...]] = {
    "jersey": ("#", "no", "no.", "num", "num.", "number", "jersey", "jersey number", "# jersey number"),
    "player": ("name", "full name", "fullname", "player", "athlete"),
    "position": ("pos", "pos.", "position"),
    "height": ("ht", "ht.", "height"),
    "weight": ("wt", "wt.", "weight"),
    "bats_throws": ("b/t", "bt", "bats/throws", "bats throws", "b-t"),
    "class": ("cl", "cl.", "yr", "yr.", "year", "class", "academic year", "elig"),
    "hometown": (
        "hometown",
        "hometown / high school",
        "hometown/high school",
        "hometown / previous school",
        "home town",
    ),
    "high_school": ("high school", "highschool", "hs", "previous school"),
}


def normalize_header(value: object) -> str:
    """Lowercase a header and collapse whitespace/punctuation noise."""
    text = re.sub(r"\s+", " ", str(value).strip().lower())
    text = text.replace("_", " ")
    return text


def map_header(header: object) -> str | None:
    """Return the canonical field for a table header, or None if unknown."""
    normalized = normalize_header(header)
    if not normalized or normalized in {"-", "nan", "none"}:
        return None
    for field, aliases in HEADER_ALIASES.items():
        if normalized in aliases:
            return field
        for alias in aliases:
            if alias == "#":
                continue
            if normalized == alias or normalized.startswith(alias + " ") or normalized.endswith(" " + alias):
                return field
    if normalized.startswith("#") or normalized.startswith("no ") or "jersey" in normalized:
        return "jersey"
    return None


def map_columns(columns: list[object]) -> dict[str, str]:
    """Map canonical field names to the original column labels that matched."""
    mapped: dict[str, str] = {}
    for column in columns:
        field = map_header(column)
        if field and field not in mapped:
            mapped[field] = str(column)
    return mapped
