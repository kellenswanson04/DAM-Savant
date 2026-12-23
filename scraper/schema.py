"""Shared roster schema and field normalization helpers.

Empty or unparseable values stay null. Nothing here invents player data.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any
from urllib.parse import urljoin

import pandas as pd

PLAYER_COLUMNS = [
    "trackman_code",
    "player",
    "jersey",
    "position",
    "height",
    "height_in",
    "weight",
    "bats",
    "throws",
    "class",
    "hometown",
    "headshot_url",
    "bio_url",
]

_PLACEHOLDER_MARKERS = (
    "placeholder",
    "default-avatar",
    "default_avatar",
    "no-photo",
    "nophoto",
    "silhouette",
    "blank.gif",
    "spacer.gif",
    "1x1",
)

_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def empty_to_none(value: Any) -> str | None:
    """Return a stripped string, or None when the value is missing."""
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    text = str(value).strip()
    if not text or text.casefold() in {"nan", "none", "null", "-", "--", "n/a", "na"}:
        return None
    return text


def normalize_jersey(value: Any) -> str | None:
    """Parse a jersey token such as ``12``, ``#12``, or ``12.0``."""
    text = empty_to_none(value)
    if text is None:
        return None
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    match = re.fullmatch(r"#?(\d{1,3})", text)
    if match:
        return str(int(match.group(1)))
    try:
        number = float(text)
    except ValueError:
        return None
    if number.is_integer() and 0 <= int(number) <= 999:
        return str(int(number))
    return None


def parse_bats_throws(value: Any) -> tuple[str | None, str | None]:
    """Split ``R/R``, ``L/R``, ``S/R`` and similar into bats and throws."""
    text = empty_to_none(value)
    if text is None:
        return None, None
    text = text.upper().replace(" ", "")
    match = re.fullmatch(r"([RLS])[/\\-]([RL])", text)
    if match:
        return match.group(1), match.group(2)
    if text in {"R", "L", "S"}:
        return text, None
    return None, None


def height_to_inches(value: Any) -> int | None:
    """Convert a height string or feet/inches pair into total inches."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        # Already inches if plausibly tall; otherwise treat as feet only when tiny.
        number = float(value)
        if 48 <= number <= 96:
            return int(round(number))
        return None
    text = str(value).strip().lower().replace("′", "'").replace("″", '"')
    text = text.replace("ft", "'").replace("in", '"')
    match = re.search(r"(\d)\s*['\-]\s*(\d{1,2})", text)
    if match:
        feet, inches = int(match.group(1)), int(match.group(2))
        if 0 <= inches <= 11:
            return feet * 12 + inches
    match = re.fullmatch(r"(\d{2,3})", text)
    if match:
        inches = int(match.group(1))
        if 48 <= inches <= 96:
            return inches
    return None


def format_height(feet: Any, inches: Any) -> str | None:
    """Build an original-style height string such as ``6-2`` from feet and inches."""
    try:
        if feet is None or inches is None:
            return None
        if isinstance(feet, float) and pd.isna(feet):
            return None
        if isinstance(inches, float) and pd.isna(inches):
            return None
        return f"{int(feet)}-{int(inches)}"
    except (TypeError, ValueError):
        return None


def parse_weight_lbs(value: Any) -> int | None:
    """Parse a weight into integer pounds. Unknown stays null."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        pounds = int(round(float(value)))
        return pounds if 80 <= pounds <= 450 else None
    text = str(value).strip().lower().replace(",", "")
    match = re.search(r"(\d{2,3})", text)
    if not match:
        return None
    pounds = int(match.group(1))
    return pounds if 80 <= pounds <= 450 else None


def absolute_url(base: str, href: Any) -> str | None:
    """Resolve a possibly relative URL. ``data:`` URIs stay null."""
    text = empty_to_none(href)
    if text is None:
        return None
    if text.startswith("data:"):
        return None
    return urljoin(base, text)


def pick_image_url(tag, base_url: str) -> str | None:
    """Choose a real image URL, preferring lazy-load attributes over ``src``."""
    if tag is None:
        return None
    candidates: list[str] = []
    for attr in ("data-src", "data-original", "data-lazy", "data-srcset", "srcset", "src"):
        raw = tag.get(attr)
        if not raw:
            continue
        if attr.endswith("srcset"):
            # Use the first URL in a srcset list.
            first = str(raw).split(",")[0].strip().split(" ")[0]
            candidates.append(first)
        else:
            candidates.append(str(raw).strip())
    for candidate in candidates:
        url = absolute_url(base_url, candidate)
        if url is None:
            continue
        lowered = url.casefold()
        if any(marker in lowered for marker in _PLACEHOLDER_MARKERS):
            continue
        return url
    return None


def normalize_person_name(value: Any) -> str:
    """Normalize a player name for joining: lowercase, no accents/punctuation/suffixes."""
    text = empty_to_none(value)
    if text is None:
        return ""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.replace("’", "'").replace("`", "'")
    if "," in text:
        last, first = [part.strip() for part in text.split(",", 1)]
        text = f"{first} {last}".strip()
    text = text.casefold()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    parts = [part for part in text.split() if part not in _SUFFIXES]
    return " ".join(parts)


def empty_player_frame() -> pd.DataFrame:
    """Return an empty frame with the common roster schema."""
    return pd.DataFrame(columns=PLAYER_COLUMNS)


def finalize_players(rows: list[dict[str, Any]], trackman_code: str) -> pd.DataFrame:
    """Normalize adapter rows into the common schema and drop unnamed rows."""
    if not rows:
        return empty_player_frame()
    frame = pd.DataFrame(rows)
    for column in PLAYER_COLUMNS:
        if column not in frame.columns:
            frame[column] = None
    frame["trackman_code"] = trackman_code
    frame["player"] = frame["player"].map(lambda v: None if empty_to_none(v) is None else " ".join(str(v).split()))
    frame["jersey"] = frame["jersey"].map(normalize_jersey)
    frame["weight"] = frame["weight"].map(parse_weight_lbs)
    frame["height_in"] = frame.apply(
        lambda row: row["height_in"] if pd.notna(row.get("height_in")) else height_to_inches(row.get("height")),
        axis=1,
    )
    frame = frame[frame["player"].notna()]
    frame = frame[frame["player"].astype(str).str.contains(r"[A-Za-z]", na=False)]
    # Sidearm expandable bio rows repeat the player as one concatenated cell.
    blob = frame["player"].astype(str)
    frame = frame[~blob.str.contains(r"Close Info|Weight.+Height|Height.+Class", case=False, na=False)]
    frame = frame[blob.str.len() <= 60]
    # Prefer the first occurrence when the same name appears twice.
    frame = frame.drop_duplicates(subset=["player", "jersey"], keep="first")
    return frame[PLAYER_COLUMNS].reset_index(drop=True)


def filled_ratio(frame: pd.DataFrame, column: str) -> float:
    """Share of non-null values in a column, or 0 when the frame is empty."""
    if frame.empty or column not in frame.columns:
        return 0.0
    series = frame[column]
    present = series.notna() & series.astype(str).str.strip().ne("") & series.astype(str).str.casefold().ne("nan")
    return float(present.mean())
