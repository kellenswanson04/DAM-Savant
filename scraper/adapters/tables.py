"""Parse roster HTML tables using the shared header-alias map."""

from __future__ import annotations

from io import StringIO
from typing import Any

import pandas as pd
from bs4 import BeautifulSoup

from scraper.aliases import map_columns
from scraper.schema import (
    absolute_url,
    empty_to_none,
    finalize_players,
    height_to_inches,
    parse_bats_throws,
    parse_weight_lbs,
    pick_image_url,
)


def read_tables(html: str) -> list[pd.DataFrame]:
    """Read HTML tables, trying several parsers."""
    for flavor in ("lxml", "html5lib", "bs4"):
        try:
            tables = pd.read_html(StringIO(html), flavor=flavor)
            if tables:
                return tables
        except (ValueError, ImportError):
            continue
    return []


def _flatten(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df.columns, pd.MultiIndex):
        return df
    flat = []
    for col in df.columns:
        joined = " ".join(str(part).strip() for part in col if str(part).strip() and str(part) != "nan")
        flat.append(joined.strip())
    out = df.copy()
    out.columns = flat
    return out


def _infer_columns(df: pd.DataFrame) -> dict[str, str]:
    """When headers are placeholders, infer jersey and name columns from values."""
    mapped = map_columns(list(df.columns))
    if "jersey" in mapped and "player" in mapped:
        return mapped
    if len(df) < 5 or len(df.columns) < 2:
        return mapped
    best: tuple[int, str, str] | None = None
    ncols = min(len(df.columns), 6)
    for num_idx in range(min(3, ncols)):
        for name_idx in range(ncols):
            if name_idx == num_idx:
                continue
            num_col = str(df.columns[num_idx])
            name_col = str(df.columns[name_idx])
            jerseys = df.iloc[:, num_idx].map(lambda v: empty_to_none(v))
            names = df.iloc[:, name_idx].astype(str)
            score = int(
                (
                    jerseys.map(lambda v: v is not None and str(v).replace("#", "").isdigit())
                    & names.str.contains(r"[A-Za-z]", na=False)
                ).sum()
            )
            if score >= 5 and (best is None or score > best[0]):
                best = (score, num_col, name_col)
    if best:
        mapped.setdefault("jersey", best[1])
        mapped.setdefault("player", best[2])
    return mapped


def _hometown_value(series: pd.Series, mapped: dict[str, str]) -> str | None:
    """Combine hometown and high school when both columns exist."""
    hometown = empty_to_none(series.get(mapped["hometown"])) if "hometown" in mapped else None
    high_school = empty_to_none(series.get(mapped["high_school"])) if "high_school" in mapped else None
    if hometown and high_school and high_school.casefold() not in hometown.casefold():
        return f"{hometown} / {high_school}"
    return hometown or high_school


def scrape_tables(html: str, *, base_url: str, trackman_code: str) -> pd.DataFrame:
    """Return roster rows parsed from the best matching HTML table."""
    soup = BeautifulSoup(html, "lxml")
    tables = read_tables(html)
    best_rows: list[dict[str, Any]] = []
    html_tables = soup.find_all("table")
    for index, raw in enumerate(tables):
        df = _flatten(raw)
        mapped = _infer_columns(df)
        if "player" not in mapped:
            continue
        roster_fields = {"jersey", "position", "height", "weight", "bats_throws", "class", "hometown"}
        if not (roster_fields & set(mapped)):
            # Coaching-staff tables have Name/Title and no player bio columns.
            continue
        rows: list[dict[str, Any]] = []
        source_table = html_tables[index] if index < len(html_tables) else None
        body_rows = source_table.find_all("tr")[1:] if source_table is not None else []
        for row_i, (_, series) in enumerate(df.iterrows()):
            player = empty_to_none(series.get(mapped["player"]))
            if player is None:
                continue
            bats, throws = parse_bats_throws(series.get(mapped["bats_throws"])) if "bats_throws" in mapped else (None, None)
            height = empty_to_none(series.get(mapped["height"])) if "height" in mapped else None
            bio_url = None
            headshot = None
            if row_i < len(body_rows):
                tr = body_rows[row_i]
                link = tr.find("a", href=True)
                if link is not None:
                    bio_url = absolute_url(base_url, link.get("href"))
                headshot = pick_image_url(tr.find("img"), base_url)
            rows.append(
                {
                    "player": player,
                    "jersey": series.get(mapped["jersey"]) if "jersey" in mapped else None,
                    "position": empty_to_none(series.get(mapped["position"])) if "position" in mapped else None,
                    "height": height,
                    "height_in": height_to_inches(height),
                    "weight": parse_weight_lbs(series.get(mapped["weight"])) if "weight" in mapped else None,
                    "bats": bats,
                    "throws": throws,
                    "class": empty_to_none(series.get(mapped["class"])) if "class" in mapped else None,
                    "hometown": _hometown_value(series, mapped),
                    "headshot_url": headshot,
                    "bio_url": bio_url,
                }
            )
        if len(rows) > len(best_rows):
            best_rows = rows
    return finalize_players(best_rows, trackman_code)
