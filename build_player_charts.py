"""Build private per-player chart JSON for movement, spray, and season xwOBA.

Reads the enriched TrackMan cache and the 2026 pitch-average cache.
Writes only under data/private/. Missing measurements stay omitted.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from build_percentiles import (
    WOBA_HBP,
    WOBA_K,
    WOBA_SAC,
    WOBA_WALK,
    _display_name,
    _find_col,
    _is_hbp,
    _pa_ending_rows,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_PARQUET = ROOT / "data" / "Master2026_enriched.parquet"
DEFAULT_CACHE = ROOT / "data" / "private" / "avg_percentiles_cache.pkl"
DEFAULT_OUT = ROOT / "data" / "private" / "charts"

PITCH_CODES = {
    "four-seam": "FF",
    "fourseam": "FF",
    "fastball": "FF",
    "sinker": "SI",
    "cutter": "FC",
    "changeup": "CH",
    "splitter": "FS",
    "slider": "SL",
    "sweeper": "SW",
    "curveball": "CU",
    "curve": "CU",
}

HIT_RESULTS = {
    "single": "Single",
    "double": "Double",
    "triple": "Triple",
    "homerun": "Home Run",
    "home run": "Home Run",
}

AVG_GROUP = {
    "FF": "FB",
    "SI": "SI",
    "FC": "CT",
    "CH": "CH/SP",
    "FS": "CH/SP",
    "SL": "SL",
    "SW": "SW",
    "CU": "CB",
}


def player_key(value: Any) -> str:
    text = str(value).strip()
    if text.endswith(".0") and text.replace(".", "", 1).replace("-", "", 1).isdigit():
        return text[:-2]
    return text


def safe_chart_id(value: Any) -> str | None:
    key = player_key(value)
    if not key or any(char in key for char in '\\/:*?"<>|'):
        return None
    return key


def pitch_code(value: Any) -> str:
    token = str(value or "").strip().casefold().replace(" ", "").replace("_", "")
    return PITCH_CODES.get(token, "OT")


def hit_result(value: Any) -> str | None:
    token = str(value or "").strip().casefold()
    return HIT_RESULTS.get(token)


def spray_xy(distance: float, bearing: float) -> tuple[float, float]:
    """Convert TrackMan distance and bearing to feet. 0 bearing is center field."""
    angle = math.radians(bearing)
    return distance * math.sin(angle), distance * math.cos(angle)


def pa_xwoba_weights(endings: pd.DataFrame) -> np.ndarray:
    n = len(endings)
    weights = np.zeros(n, dtype=float)
    if n == 0:
        return weights
    kbb = _find_col(endings, "KorBB")
    play = _find_col(endings, "PlayResult")
    is_walk = endings[kbb].eq("Walk") if kbb else pd.Series(False, index=endings.index)
    is_k = endings[kbb].eq("Strikeout") if kbb else pd.Series(False, index=endings.index)
    is_hbp = _is_hbp(endings)
    is_sac = (
        endings[play].astype(str).str.strip().eq("Sacrifice")
        if play
        else pd.Series(False, index=endings.index)
    )
    weights[is_walk.to_numpy()] = WOBA_WALK
    weights[is_hbp.to_numpy()] = WOBA_HBP
    weights[is_k.to_numpy()] = WOBA_K
    weights[is_sac.to_numpy()] = WOBA_SAC
    other = ~(is_walk | is_hbp | is_k | is_sac)
    if other.any() and "xwOBA" in endings.columns:
        bip = pd.to_numeric(endings.loc[other, "xwOBA"], errors="coerce").fillna(0.0)
        weights[other.to_numpy()] = bip.to_numpy(dtype=float)
    return weights


def season_xwoba_series(weights: np.ndarray, start_after: int = 5) -> list[list[float]]:
    """Season-to-date xwOBA after each PA, beginning once the player has more than start_after PAs."""
    points: list[list[float]] = []
    if len(weights) <= start_after:
        return points
    running = np.cumsum(weights)
    for i in range(start_after, len(weights)):
        pa = i + 1
        points.append([pa, round(float(running[i] / pa), 4)])
    return points


def _round(value: Any, digits: int = 2) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return round(number, digits)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")


def load_movement_averages(cache_path: Path) -> dict[str, Any]:
    raw = pickle.load(cache_path.open("rb"))
    averages = raw.get("movement_averages") or {}
    cleaned: dict[str, Any] = {}
    for hand, groups in averages.items():
        cleaned[str(hand)] = {
            str(code): {
                "hb": _round(vals.get("hb"), 2),
                "ivb": _round(vals.get("ivb"), 2),
                "hb_sd": _round(vals.get("hb_sd"), 2),
                "ivb_sd": _round(vals.get("ivb_sd"), 2),
                "n": int(vals.get("n") or 0),
            }
            for code, vals in groups.items()
        }
    return cleaned


def build_charts(parquet_path: Path, cache_path: Path, out_dir: Path) -> dict[str, int]:
    columns = [
        "Date",
        "GameID",
        "PitchNo",
        "Inning",
        "Top/Bottom",
        "PAofInning",
        "PitchofPA",
        "PitcherId",
        "Pitcher",
        "PitcherTeam",
        "PitcherThrows",
        "BatterId",
        "Batter",
        "BatterTeam",
        "AutoPitchType",
        "TaggedPitchType",
        "PlayResult",
        "KorBB",
        "PitchCall",
        "Distance",
        "Bearing",
        "HorzBreak",
        "InducedVertBreak",
        "RelSpeed",
        "xwOBA",
    ]
    print(f"Loading {parquet_path}...", flush=True)
    frame = pd.read_parquet(parquet_path, columns=columns)
    print(f"  {len(frame):,} pitches", flush=True)

    averages = load_movement_averages(cache_path)
    _write_json(out_dir / "movement_averages.json", averages)

    endings = _pa_ending_rows(frame)
    sort_cols = [c for c in ("Date", "GameID", "Inning", "PAofInning", "PitchNo") if c in endings.columns]
    if sort_cols:
        endings = endings.sort_values(sort_cols, kind="mergesort")
    endings = endings.copy()
    endings["_xw"] = pa_xwoba_weights(endings)
    league_avg = float(endings["_xw"].mean()) if len(endings) else None
    _write_json(
        out_dir / "league.json",
        {"xwoba": None if league_avg is None else round(league_avg, 4), "pa": int(len(endings))},
    )
    print(f"  League xwOBA {league_avg:.4f} from {len(endings):,} PA" if league_avg is not None else "  No PA rows", flush=True)

    hitter_dir = out_dir / "hitter"
    pitcher_dir = out_dir / "pitcher"
    hitter_dir.mkdir(parents=True, exist_ok=True)
    pitcher_dir.mkdir(parents=True, exist_ok=True)

    hitters = 0
    batter_id = _find_col(endings, "BatterId")
    for player_id, group in endings.groupby(batter_id, sort=False):
        chart_id = safe_chart_id(player_id)
        if pd.isna(player_id) or chart_id is None:
            continue
        weights = group["_xw"].to_numpy(dtype=float)
        payload = {
            "id": chart_id,
            "name": _display_name(str(group["Batter"].iloc[0])),
            "team": str(group["BatterTeam"].iloc[0]).strip().upper(),
            "spray": [],
            "xwoba": {
                "lg": None if league_avg is None else round(league_avg, 4),
                "points": season_xwoba_series(weights),
            },
        }
        _write_json(hitter_dir / f"{chart_id}.json", payload)
        hitters += 1
        if hitters % 1000 == 0:
            print(f"  hitters {hitters}", flush=True)

    play = frame["PlayResult"].map(hit_result)
    distance = pd.to_numeric(frame["Distance"], errors="coerce")
    bearing = pd.to_numeric(frame["Bearing"], errors="coerce")
    hits = frame.loc[play.notna() & distance.notna() & bearing.notna() & (distance > 0)].copy()
    hits["hit_label"] = play.loc[hits.index]
    spray_added = 0
    for player_id, group in hits.groupby("BatterId", sort=False):
        chart_id = safe_chart_id(player_id)
        if chart_id is None:
            continue
        path = hitter_dir / f"{chart_id}.json"
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        spray = []
        for row in group.itertuples(index=False):
            spray.append(
                [
                    _round(row.Distance, 1),
                    _round(row.Bearing, 1),
                    row.hit_label,
                ]
            )
        payload["spray"] = spray
        _write_json(path, payload)
        spray_added += 1

    pitch_type = frame["AutoPitchType"].where(frame["AutoPitchType"].notna(), frame["TaggedPitchType"])
    hb = pd.to_numeric(frame["HorzBreak"], errors="coerce")
    ivb = pd.to_numeric(frame["InducedVertBreak"], errors="coerce")
    velo = pd.to_numeric(frame["RelSpeed"], errors="coerce")
    usable = frame.loc[hb.notna() & ivb.notna()].copy()
    usable["pitch_code"] = pitch_type.loc[usable.index].map(pitch_code)
    usable["hb"] = hb.loc[usable.index]
    usable["ivb"] = ivb.loc[usable.index]
    usable["velo"] = velo.loc[usable.index]

    pitchers = 0
    for player_id, group in usable.groupby("PitcherId", sort=False):
        chart_id = safe_chart_id(player_id)
        if pd.isna(player_id) or chart_id is None:
            continue
        throws = str(group["PitcherThrows"].iloc[0]).strip()
        if throws not in {"Right", "Left"}:
            throws = "Right" if throws.casefold().startswith("r") else "Left" if throws.casefold().startswith("l") else ""
        pitches = []
        for row in group.itertuples(index=False):
            pitches.append([_round(row.hb, 1), _round(row.ivb, 1), row.pitch_code, _round(row.velo, 1)])
        summary = []
        total = len(group)
        for code, part in group.groupby("pitch_code", sort=False):
            mph = pd.to_numeric(part["velo"], errors="coerce").mean()
            summary.append(
                {
                    "type": str(code),
                    "n": int(len(part)),
                    "usage": round(100.0 * len(part) / total, 1) if total else None,
                    "mph": None if pd.isna(mph) else round(float(mph), 1),
                    "avg_group": AVG_GROUP.get(str(code)),
                }
            )
        summary.sort(key=lambda item: (-(item["n"] or 0), item["type"]))
        payload = {
            "id": chart_id,
            "name": _display_name(str(group["Pitcher"].iloc[0])),
            "team": str(group["PitcherTeam"].iloc[0]).strip().upper(),
            "throws": throws,
            "pitches": pitches,
            "summary": summary,
        }
        _write_json(pitcher_dir / f"{chart_id}.json", payload)
        pitchers += 1
        if pitchers % 1000 == 0:
            print(f"  pitchers {pitchers}", flush=True)

    print(f"Wrote {hitters} hitter charts ({spray_added} with hits) and {pitchers} pitcher charts to {out_dir}")
    return {"hitters": hitters, "pitchers": pitchers, "spray": spray_added}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build private player chart JSON")
    parser.add_argument("--parquet", default=str(DEFAULT_PARQUET))
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = parser.parse_args()
    parquet = Path(args.parquet)
    cache = Path(args.cache)
    if not parquet.exists():
        raise SystemExit(f"Missing enriched cache: {parquet}")
    if not cache.exists():
        raise SystemExit(f"Missing pitch-average cache: {cache}")
    build_charts(parquet, cache, Path(args.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
