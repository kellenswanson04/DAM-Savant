"""Join scraped roster bios to 2026 counting stats for the player page.

Writes a compact JSON file. Missing bio or stat fields stay null.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from scraper.schema import normalize_person_name

ROOT = Path(__file__).resolve().parent
INDEX_CSV = ROOT / "trackman_d1_cube_index.csv"

BATTING_FIELDS = ["G", "AB", "R", "H", "2B", "3B", "HR", "RBI", "BB", "SO", "SB", "AVG"]
PITCHING_FIELDS = ["G", "GS", "W", "L", "SV", "IP", "H", "R", "ER", "BB", "SO", "ERA"]


def _clean(value: Any) -> Any:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text or text.casefold() in {"nan", "none", "null"}:
            return None
        return text
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _stats_lookup(path: Path, fields: list[str]) -> dict[tuple[str, str], dict[str, Any]]:
    if not path.exists():
        return {}
    frame = pd.read_csv(path, dtype=str)
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for _, row in frame.iterrows():
        code = str(row.get("trackman_code") or "").strip().upper()
        name = normalize_person_name(row.get("player_norm") or row.get("player"))
        if not code or not name:
            continue
        lookup[(code, name)] = {field: _clean(row.get(field)) for field in fields}
    return lookup


def build_cards(
    players_csv: Path,
    batting_csv: Path,
    pitching_csv: Path,
    index_csv: Path = INDEX_CSV,
) -> list[dict[str, Any]]:
    """Return one card per scraped player, with batting and pitching when matched."""
    players = pd.read_csv(players_csv, dtype=str)
    colleges = {}
    if index_csv.exists():
        index = pd.read_csv(index_csv, dtype=str)
        colleges = {
            str(row.trackman_code).strip().upper(): str(row.college_name).strip()
            for row in index.itertuples(index=False)
        }
    batting = _stats_lookup(batting_csv, BATTING_FIELDS)
    pitching = _stats_lookup(pitching_csv, PITCHING_FIELDS)
    cards: list[dict[str, Any]] = []
    for _, row in players.iterrows():
        code = str(row.get("trackman_code") or "").strip().upper()
        name = _clean(row.get("player"))
        if not code or not name:
            continue
        key = (code, normalize_person_name(name))
        bat = batting.get(key)
        pit = pitching.get(key)
        if pit and not bat:
            role = "pitcher"
        elif bat and not pit:
            role = "hitter"
        elif pit and bat:
            role = "two-way"
        else:
            position = str(row.get("position") or "").upper()
            role = "pitcher" if any(token in position for token in ("P", "RHP", "LHP")) and "OF" not in position and "INF" not in position else "hitter"
        cards.append(
            {
                "id": f"{code}:{normalize_person_name(name)}",
                "name": name,
                "team": code,
                "college": colleges.get(code) or code,
                "jersey": _clean(row.get("jersey")),
                "position": _clean(row.get("position")),
                "height": _clean(row.get("height")),
                "weight": _clean(row.get("weight")),
                "bats": _clean(row.get("bats")),
                "throws": _clean(row.get("throws")),
                "class": _clean(row.get("class")),
                "hometown": _clean(row.get("hometown")),
                "headshot_url": _clean(row.get("headshot_url")),
                "bio_url": _clean(row.get("bio_url")),
                "role": role,
                "batting": bat,
                "pitching": pit,
            }
        )
    cards.sort(key=lambda card: (card["college"], card["name"]))
    return cards


def main() -> int:
    parser = argparse.ArgumentParser(description="Build player card JSON for the site")
    parser.add_argument("--players", default=str(ROOT / "data" / "private" / "players_info.csv"))
    parser.add_argument("--batting", default=str(ROOT / "data" / "private" / "stats_batting_2026.csv"))
    parser.add_argument("--pitching", default=str(ROOT / "data" / "private" / "stats_pitching_2026.csv"))
    parser.add_argument("--out", default=str(ROOT / "data" / "private" / "player_cards.json"))
    args = parser.parse_args()
    cards = build_cards(Path(args.players), Path(args.batting), Path(args.pitching))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cards, separators=(",", ":")), encoding="utf-8")
    matched = sum(1 for card in cards if card["batting"] or card["pitching"])
    print(f"Wrote {len(cards)} player cards ({matched} with 2026 stats) to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
