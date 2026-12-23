"""Scrape 2026 individual batting and pitching tables from athletics stats pages."""

from __future__ import annotations

import re
from io import StringIO
from typing import Any

import pandas as pd

from scraper.aliases import normalize_header
from scraper.nuxt import deref, load_nuxt_payload
from scraper.schema import empty_to_none, normalize_person_name

BATTING_COLUMNS = {
    "g": "G",
    "gp": "G",
    "gp-gs": "G",
    "ab": "AB",
    "r": "R",
    "h": "H",
    "2b": "2B",
    "3b": "3B",
    "hr": "HR",
    "rbi": "RBI",
    "bb": "BB",
    "so": "SO",
    "k": "SO",
    "sb": "SB",
    "sb-att": "SB",
    "avg": "AVG",
}

PITCHING_COLUMNS = {
    "app": "G",
    "g": "G",
    "gp": "G",
    "app-gs": "G",
    "gs": "GS",
    "w": "W",
    "w-l": "W",
    "l": "L",
    "sv": "SV",
    "ip": "IP",
    "h": "H",
    "r": "R",
    "er": "ER",
    "bb": "BB",
    "so": "SO",
    "k": "SO",
    "era": "ERA",
}


def _flatten(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df.columns, pd.MultiIndex):
        out = df.copy()
        out.columns = [str(c) for c in out.columns]
        return out
    flat = []
    for col in df.columns:
        parts = [str(part).strip() for part in col if str(part).strip() and str(part).lower() != "nan"]
        flat.append(parts[-1] if parts else "")
    out = df.copy()
    out.columns = flat
    return out


def classify_stats_table(df: pd.DataFrame) -> str:
    """Classify a stats table as batting, pitching, or unknown from its headers."""
    headers = {normalize_header(c) for c in df.columns}
    joined = " ".join(headers)
    if "player" not in headers and "name" not in headers:
        return "unknown"
    if "date" in headers:
        return "unknown"
    if {"ab", "h", "rbi"} <= headers or ("avg" in headers and "ab" in headers):
        return "batting"
    if "ip" in headers and ("era" in headers or "er" in headers):
        return "pitching"
    if "era" in joined and "ip" in joined:
        return "pitching"
    return "unknown"


def _player_column(df: pd.DataFrame) -> str | None:
    for column in df.columns:
        if normalize_header(column) in {"player", "name", "athlete"}:
            return str(column)
    # Sidearm sometimes puts the name in the first column.
    if len(df.columns):
        return str(df.columns[0])
    return None


def _is_total_row(name: str) -> bool:
    lowered = name.casefold()
    return any(token in lowered for token in ("total", "opponent", "team"))


def normalize_stats_table(df: pd.DataFrame, kind: str, trackman_code: str) -> pd.DataFrame:
    """Drop totals and rename columns to the requested counting-stat set."""
    work = _flatten(df)
    player_col = _player_column(work)
    if player_col is None:
        return pd.DataFrame()
    mapping = BATTING_COLUMNS if kind == "batting" else PITCHING_COLUMNS
    rows: list[dict[str, Any]] = []
    for _, series in work.iterrows():
        name = empty_to_none(series.get(player_col))
        if name is None or _is_total_row(name):
            continue
        # Sidearm player cells sometimes append hometown or position after a newline.
        name = name.split("\n")[0].strip()
        name = name.replace(", open statistics", "").strip()
        # Sidearm sometimes repeats the name and inserts the jersey: "Shimao, Tate 13 Shimao, Tate".
        repeat = re.fullmatch(r"(.+?)\s+\d+\s*\1", name)
        if repeat:
            name = repeat.group(1).strip()
        if not any(ch.isalpha() for ch in name):
            continue
        row: dict[str, Any] = {
            "trackman_code": trackman_code,
            "player": name,
            "player_norm": normalize_person_name(name),
        }
        for column in work.columns:
            key = normalize_header(column).replace(" ", "")
            canon = mapping.get(key)
            if canon and canon not in row:
                value = empty_to_none(series.get(column))
                # Combined Sidearm fields such as GP-GS, APP-GS, W-L, and SB-ATT.
                if value and canon in {"G", "W", "SB"} and "-" in value:
                    value = value.split("-", 1)[0].strip() or None
                row[canon] = value
                if kind == "pitching" and normalize_header(column).replace(" ", "") in {"app-gs", "w-l"} and empty_to_none(series.get(column)):
                    parts = str(series.get(column)).split("-")
                    if len(parts) == 2:
                        if normalize_header(column).replace(" ", "") == "app-gs":
                            row["GS"] = parts[1].strip()
                        else:
                            row["L"] = parts[1].strip()
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    wanted = ["trackman_code", "player", "player_norm"] + (
        ["G", "AB", "R", "H", "2B", "3B", "HR", "RBI", "BB", "SO", "SB", "AVG"]
        if kind == "batting"
        else ["G", "GS", "W", "L", "SV", "IP", "H", "R", "ER", "BB", "SO", "ERA"]
    )
    for column in wanted:
        if column not in out.columns:
            out[column] = None
    return out[wanted]


def parse_stats_html(html: str, trackman_code: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse batting and pitching individual tables from a stats page."""
    batting = pd.DataFrame()
    pitching = pd.DataFrame()
    tables: list[pd.DataFrame] = []
    try:
        tables = pd.read_html(StringIO(html), flavor="lxml")
    except ValueError:
        try:
            tables = pd.read_html(StringIO(html))
        except ValueError:
            tables = []
    for raw in tables:
        flat = _flatten(raw)
        kind = classify_stats_table(flat)
        if kind == "batting" and batting.empty:
            batting = normalize_stats_table(flat, "batting", trackman_code)
        elif kind == "pitching" and pitching.empty:
            pitching = normalize_stats_table(flat, "pitching", trackman_code)
    if batting.empty or pitching.empty:
        nuxt_batting, nuxt_pitching = parse_nuxt_stats(html, trackman_code)
        if batting.empty:
            batting = nuxt_batting
        if pitching.empty:
            pitching = nuxt_pitching
    return batting, pitching


def parse_nuxt_stats(html: str, trackman_code: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse individual batting and pitching rows from a Sidearm Nuxt stats payload."""
    data = load_nuxt_payload(html)
    if not data:
        return pd.DataFrame(), pd.DataFrame()
    batting_rows: list[dict[str, Any]] = []
    pitching_rows: list[dict[str, Any]] = []
    seen_bat: set[str] = set()
    seen_pit: set[str] = set()
    for index, item in enumerate(data):
        if not isinstance(item, dict) or "playerName" not in item:
            continue
        record = deref(data, index)
        if not isinstance(record, dict):
            continue
        name = empty_to_none(record.get("playerName"))
        if name is None or _is_total_row(name) or record.get("isAFooterStat"):
            continue
        innings = empty_to_none(record.get("inningsPitched"))
        at_bats = empty_to_none(record.get("atBats"))
        if innings and empty_to_none(record.get("earnedRunAverage")):
            key = normalize_person_name(name)
            if key in seen_pit:
                continue
            seen_pit.add(key)
            pitching_rows.append(
                {
                    "trackman_code": trackman_code,
                    "player": name,
                    "player_norm": key,
                    "G": empty_to_none(record.get("appearances")),
                    "GS": empty_to_none(record.get("gamesStarted")),
                    "W": empty_to_none(record.get("wins")),
                    "L": empty_to_none(record.get("losses")),
                    "SV": empty_to_none(record.get("saves")),
                    "IP": innings,
                    "H": empty_to_none(record.get("hitsAllowed")),
                    "R": empty_to_none(record.get("runsAllowed")),
                    "ER": empty_to_none(record.get("earnedRunsAllowed")),
                    "BB": empty_to_none(record.get("walksAllowed")),
                    "SO": empty_to_none(record.get("strikeouts")),
                    "ERA": empty_to_none(record.get("earnedRunAverage")),
                }
            )
        elif at_bats:
            key = normalize_person_name(name)
            if key in seen_bat:
                continue
            seen_bat.add(key)
            batting_rows.append(
                {
                    "trackman_code": trackman_code,
                    "player": name,
                    "player_norm": key,
                    "G": empty_to_none(record.get("gamesPlayed")),
                    "AB": at_bats,
                    "R": empty_to_none(record.get("runs")),
                    "H": empty_to_none(record.get("hits")),
                    "2B": empty_to_none(record.get("doubles")),
                    "3B": empty_to_none(record.get("triples")),
                    "HR": empty_to_none(record.get("homeRuns")),
                    "RBI": empty_to_none(record.get("runsBattedIn")),
                    "BB": empty_to_none(record.get("walks")),
                    "SO": empty_to_none(record.get("strikeouts")),
                    "SB": empty_to_none(record.get("stolenBases")),
                    "AVG": empty_to_none(record.get("battingAverage")),
                }
            )
    batting = pd.DataFrame(batting_rows)
    pitching = pd.DataFrame(pitching_rows)
    return batting, pitching
