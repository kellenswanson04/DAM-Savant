"""
Build Baseball Savant-style percentile JSON from TrackMan pitch-level CSVs.

Percentile method (all metrics):
  Among qualified players only, compute
      rank = series.rank(pct=True, method="average") * 100
  then round to the nearest integer (0–100).
  For direction="lower" metrics, values are negated before ranking so a
  higher percentile is always better. Players below --min-pa / --min-bf
  keep raw values with percentile null.

Usage:
  python build_percentiles.py --test
  python build_percentiles.py --hitters full_hitters.csv --pitchers full_pitchers.csv
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_EXAMPLE = ROOT / "DamSavant-TestData.csv"

# ---------------------------------------------------------------------------
# Metric config — edit here to add/remove metrics
# source: player-level column produced by aggregation
# direction: "higher" = higher raw is better; "lower" = inverted for percentiles
# format: display formatter key
# group: UI section header key
# ---------------------------------------------------------------------------

HITTER_METRICS = [
    {"key": "xwoba", "source": "xwOBA", "label": "xwOBA", "direction": "higher", "format": "rate3", "group": "Batted Ball Quality"},
    {"key": "xba", "source": "xBA", "label": "xBA", "direction": "higher", "format": "rate3", "group": "Batted Ball Quality"},
    {"key": "xslg", "source": "xSLG", "label": "xSLG", "direction": "higher", "format": "rate3", "group": "Batted Ball Quality"},
    {"key": "xwobacon", "source": "xwOBAcon", "label": "xwOBAcon", "direction": "higher", "format": "rate3", "group": "Batted Ball Quality"},
    {"key": "avg_ev", "source": "avg_exit_velo", "label": "Avg Exit Velo", "direction": "higher", "format": "float1", "group": "Batted Ball Quality"},
    {"key": "max_ev", "source": "max_exit_velo", "label": "Max Exit Velo", "direction": "higher", "format": "float1", "group": "Batted Ball Quality"},
    {"key": "barrel_pct", "source": "barrel_pct", "label": "Barrel %", "direction": "higher", "format": "pct1", "group": "Batted Ball Quality"},
    {"key": "hard_hit_pct", "source": "hard_hit_pct", "label": "Hard-Hit %", "direction": "higher", "format": "pct1", "group": "Batted Ball Quality"},
    {"key": "sweet_spot_pct", "source": "sweet_spot_pct", "label": "Sweet-Spot %", "direction": "higher", "format": "pct1", "group": "Batted Ball Quality"},
    {"key": "k_pct", "source": "k_pct", "label": "K %", "direction": "lower", "format": "pct1", "group": "Plate Discipline"},
    {"key": "bb_pct", "source": "bb_pct", "label": "BB %", "direction": "higher", "format": "pct1", "group": "Plate Discipline"},
    {"key": "whiff_pct", "source": "whiff_pct", "label": "Whiff %", "direction": "lower", "format": "pct1", "group": "Plate Discipline"},
    {"key": "chase_pct", "source": "chase_pct", "label": "Chase %", "direction": "lower", "format": "pct1", "group": "Plate Discipline"},
    {"key": "sprint_speed", "source": "sprint_speed", "label": "Sprint Speed", "direction": "higher", "format": "float1", "group": "Speed"},
]

PITCHER_METRICS = [
    {"key": "xera", "source": "xERA", "label": "xERA", "direction": "lower", "format": "float2", "group": "Run Prevention"},
    {"key": "xwoba", "source": "xwOBA", "label": "xwOBA", "direction": "lower", "format": "rate3", "group": "Run Prevention"},
    {"key": "xba", "source": "xBA", "label": "xBA", "direction": "lower", "format": "rate3", "group": "Run Prevention"},
    {"key": "xslg", "source": "xSLG", "label": "xSLG", "direction": "lower", "format": "rate3", "group": "Run Prevention"},
    {"key": "stuff_plus", "source": "StuffPlus", "label": "Stuff+", "direction": "higher", "format": "float0", "group": "Stuff"},
    {"key": "fb_velo", "source": "avg_fb_velo", "label": "Avg Fastball Velo", "direction": "higher", "format": "float1", "group": "Stuff"},
    {"key": "fb_spin", "source": "avg_fb_spin", "label": "Fastball Spin", "direction": "higher", "format": "float0", "group": "Stuff"},
    {"key": "arm_angle", "source": "ArmAngle", "label": "Arm Angle", "direction": "higher", "format": "float0", "group": "Stuff"},
    {"key": "k_pct", "source": "k_pct", "label": "K %", "direction": "higher", "format": "pct1", "group": "Plate Discipline"},
    {"key": "bb_pct", "source": "bb_pct", "label": "BB %", "direction": "lower", "format": "pct1", "group": "Plate Discipline"},
    {"key": "whiff_pct", "source": "whiff_pct", "label": "Whiff %", "direction": "higher", "format": "pct1", "group": "Plate Discipline"},
    {"key": "chase_pct", "source": "chase_pct", "label": "Chase %", "direction": "higher", "format": "pct1", "group": "Plate Discipline"},
    {"key": "barrel_pct", "source": "barrel_pct", "label": "Barrel %", "direction": "lower", "format": "pct1", "group": "Batted Ball"},
    {"key": "hard_hit_pct", "source": "hard_hit_pct", "label": "Hard-Hit %", "direction": "lower", "format": "pct1", "group": "Batted Ball"},
    {"key": "avg_ev", "source": "avg_exit_velo", "label": "Avg Exit Velo", "direction": "lower", "format": "float1", "group": "Batted Ball"},
    {"key": "gb_pct", "source": "gb_pct", "label": "Ground Ball %", "direction": "higher", "format": "pct1", "group": "Batted Ball"},
]

HARD_HIT_EV = 95.0  # mph (Statcast-style)
ZONE_SIDE = 0.83  # ft half-width
ZONE_BOT, ZONE_TOP = 1.5, 3.5  # ft

WOBA_WALK, WOBA_HBP, WOBA_K, WOBA_SAC = 0.690, 0.720, 0.0, 0.065


def _find_col(df: pd.DataFrame, *candidates: str) -> str | None:
    lower = {str(c).casefold(): c for c in df.columns}
    for cand in candidates:
        hit = lower.get(cand.casefold())
        if hit is not None:
            return hit
    return None


def _token(s) -> str:
    return str(s).strip().casefold().replace(" ", "")


def _display_name(name: str) -> str:
    if not isinstance(name, str):
        return ""
    if "," in name:
        last, first = [p.strip() for p in name.split(",", 1)]
        return f"{first} {last}".strip()
    return name.strip()


def _hand_label(raw) -> str:
    t = _token(raw)
    if t in {"right", "r", "rhh", "rhp"}:
        return "R"
    if t in {"left", "l", "lhh", "lhp"}:
        return "L"
    return str(raw).strip() if pd.notna(raw) else ""


def _guess_position(name: str, role: str) -> str:
    n = _token(name)
    if "catcher" in n:
        return "C"
    if "relief" in n:
        return "RP"
    if role == "pitcher":
        return "P"
    return "—"


def format_value(value: Any, fmt: str) -> str | None:
    if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if fmt == "rate3":
        return f"{v:.3f}"
    if fmt == "float1":
        return f"{v:.1f}"
    if fmt == "float2":
        return f"{v:.2f}"
    if fmt == "float0":
        return f"{v:.0f}"
    if fmt == "pct1":
        return f"{v:.1f}%"
    return str(v)


def to_jsonable(value: Any):
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        if math.isnan(value) or math.isinf(value):
            return None
        return float(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def load_xera_config(models_dir: Path) -> dict:
    path = models_dir / "xera_env_config.pkl"
    if not path.exists():
        return {"model_type": "quadratic", "slope": 43.6, "intercept": 0.1}
    try:
        import joblib

        return joblib.load(path)
    except Exception:
        return {"model_type": "quadratic", "slope": 43.6, "intercept": 0.1}


def xera_from_xwoba(xwoba: float, cfg: dict) -> float:
    if xwoba is None or (isinstance(xwoba, float) and math.isnan(xwoba)):
        return float("nan")
    slope = float(cfg.get("slope", 43.6))
    intercept = float(cfg.get("intercept", 0.1))
    if cfg.get("model_type") == "quadratic":
        return slope * (xwoba ** 2) + intercept
    return slope * xwoba + intercept


MODEL_OUTPUT_COLS = ("xBA", "xSLG", "xwOBA", "xwOBAcon", "StuffPlus")


def _has_model_outputs(df: pd.DataFrame) -> bool:
    return all(c in df.columns and df[c].notna().any() for c in MODEL_OUTPUT_COLS)


def _player_id_str(pid) -> str:
    """Stable player id string — keep clean ints when numeric; never crash on junk."""
    if pid is None or (isinstance(pid, float) and math.isnan(pid)):
        return ""
    try:
        if pd.isna(pid):
            return ""
    except (TypeError, ValueError):
        pass
    if isinstance(pid, (bool, np.bool_)):
        return str(pid)
    if isinstance(pid, (int, np.integer)):
        return str(int(pid))
    if isinstance(pid, (float, np.floating)):
        fv = float(pid)
        if math.isnan(fv) or math.isinf(fv):
            return ""
        if fv.is_integer():
            return str(int(fv))
        return format(fv, "g")
    s = str(pid).strip()
    if not s or s.casefold() in {"nan", "none", "<na>"}:
        return ""
    try:
        fv = float(s)
        if fv.is_integer():
            return str(int(fv))
    except (TypeError, ValueError):
        pass
    return s


def ensure_model_columns(df: pd.DataFrame, models_dir: Path) -> pd.DataFrame:
    """Apply models if expected pitch-level columns are missing."""
    if _has_model_outputs(df):
        print("  Model output columns present — skipping apply_models", flush=True)
        return df
    print("Model output columns missing — running apply_models...", flush=True)
    from apply_models import apply_models

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return apply_models(df, models_dir=models_dir)


def load_pitch_table(
    path: Path,
    models_dir: Path,
    *,
    enriched_cache: Path | None = None,
    save_enriched: bool = True,
) -> pd.DataFrame:
    """Load pitch CSV/parquet; reuse enriched cache when model columns exist."""
    cache = enriched_cache
    if cache is None:
        cache = path.with_name(f"{path.stem}_enriched.parquet")

    if cache.exists():
        print(f"  Trying enriched cache {cache}...", flush=True)
        try:
            cached = pd.read_parquet(cache)
            if _has_model_outputs(cached):
                print(f"  Using enriched cache ({len(cached):,} rows)", flush=True)
                return cached
            print("  Cache missing model columns — ignoring", flush=True)
        except Exception as exc:
            print(f"  Cache unreadable ({exc}); loading source", flush=True)

    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, low_memory=False)
    print(f"  Loaded {len(df):,} rows from {path.name}", flush=True)
    already = _has_model_outputs(df)
    df = ensure_model_columns(df, models_dir)
    # Persist only after a fresh model pass so re-runs can skip scoring
    if save_enriched and not already and _has_model_outputs(df):
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            print(f"  Writing enriched cache → {cache}", flush=True)
            df.to_parquet(cache, index=False)
        except Exception as exc:
            print(f"  WARN: could not write enriched cache: {exc}", flush=True)
    return df


def _pa_keys(df: pd.DataFrame) -> list[str]:
    keys = []
    for cand_group in [
        ["GameUID", "GameID", "GameId"],
        ["Inning"],
        ["Top/Bottom", "TopBottom"],
        ["PAofInning", "PAOfInning"],
    ]:
        found = None
        for c in cand_group:
            hit = _find_col(df, c)
            if hit:
                found = hit
                break
        if found:
            keys.append(found)
    return keys


def _is_in_zone(df: pd.DataFrame) -> pd.Series:
    side = _find_col(df, "PlateLocSide")
    height = _find_col(df, "PlateLocHeight")
    if not side or not height:
        return pd.Series(False, index=df.index)
    s = pd.to_numeric(df[side], errors="coerce")
    h = pd.to_numeric(df[height], errors="coerce")
    return s.notna() & h.notna() & (s.abs() <= ZONE_SIDE) & (h >= ZONE_BOT) & (h <= ZONE_TOP)


def _swing_mask(df: pd.DataFrame) -> pd.Series:
    call = _find_col(df, "PitchCall")
    if not call:
        return pd.Series(False, index=df.index)
    c = df[call].map(_token)
    return c.isin(
        {
            "strikewinging",
            "strikewingingtotal",
            "foulball",
            "foulballnotfieldable",
            "foulballfieldable",
            "inplay",
        }
    )


def _whiff_mask(df: pd.DataFrame) -> pd.Series:
    call = _find_col(df, "PitchCall")
    if not call:
        return pd.Series(False, index=df.index)
    c = df[call].map(_token)
    return c.isin({"strikewinging", "strikewingingtotal"})


def _bip_mask(df: pd.DataFrame) -> pd.Series:
    call = _find_col(df, "PitchCall")
    ev = _find_col(df, "ExitSpeed")
    if not call or not ev:
        return pd.Series(False, index=df.index)
    return df[call].map(_token).eq("inplay") & pd.to_numeric(df[ev], errors="coerce").notna()


def _is_hbp(df: pd.DataFrame) -> pd.Series:
    out = pd.Series(False, index=df.index)
    call = _find_col(df, "PitchCall")
    play = _find_col(df, "PlayResult")
    kbb = _find_col(df, "KorBB")
    if call:
        out |= df[call].map(_token).isin({"hitbypitch", "hbp"})
    if play:
        out |= df[play].map(_token).isin({"hitbypitch", "hbp"})
    if kbb:
        out |= df[kbb].map(_token).isin({"hitbypitch", "hbp"})
    return out


def _pa_ending_rows(df: pd.DataFrame) -> pd.DataFrame:
    kbb = _find_col(df, "KorBB")
    play = _find_col(df, "PlayResult")
    end = pd.Series(False, index=df.index)
    if kbb:
        end |= df[kbb].astype(str).str.strip().isin(["Strikeout", "Walk"])
    end |= _is_hbp(df)
    if play:
        pr = df[play].astype(str).str.strip()
        end |= pr.notna() & ~pr.isin(["", "Undefined", "nan", "None"])
    endings = df.loc[end].copy()
    keys = _pa_keys(df)
    if keys and not endings.empty:
        # Prefer last pitch of each PA key
        sort_cols = [c for c in ("PitchofPA", "PitchNo", "Time") if _find_col(endings, c)]
        resolved_sort = [_find_col(endings, c) for c in ("PitchofPA", "PitchNo", "Time")]
        resolved_sort = [c for c in resolved_sort if c]
        if resolved_sort:
            endings = endings.sort_values(resolved_sort, kind="mergesort")
        endings = endings.groupby(keys, sort=False, dropna=False).tail(1)
    return endings


def _fastball_mask(df: pd.DataFrame) -> pd.Series:
    auto = _find_col(df, "AutoPitchType")
    tagged = _find_col(df, "TaggedPitchType")
    fb_auto = {"four-seam", "fourseam", "sinker", "cutter"}
    fb_tagged = {
        "fastball",
        "fourseamfastball",
        "four-seam",
        "fourseam",
        "twoseamfastball",
        "two-seam",
        "sinker",
        "cutter",
    }
    mask = pd.Series(False, index=df.index)
    if auto:
        mask |= df[auto].map(_token).isin(fb_auto)
    if tagged:
        mask |= df[tagged].map(_token).isin(fb_tagged)
    return mask


def _pa_xwoba_mean(endings: pd.DataFrame) -> float:
    """Mean PA xwOBA from PA-ending rows (vectorized; no per-PA frame scans).

    Walk / HBP / K / Sac use fixed weights. Other endings use the row's ``xwOBA``
    when present (BIP model output on the InPlay pitch). Missing BIP xwOBA → 0.
    """
    if endings.empty:
        return float("nan")
    n = len(endings)
    weights = np.zeros(n, dtype=float)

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
        bip_vals = pd.to_numeric(endings.loc[other, "xwOBA"], errors="coerce").fillna(0.0)
        weights[other.to_numpy()] = bip_vals.to_numpy(dtype=float)
    return float(weights.mean())


def _mode_str(series: pd.Series) -> str:
    s = series.dropna()
    if s.empty:
        return ""
    return str(s.mode().iloc[0])


def aggregate_hitters(df: pd.DataFrame, xera_cfg: dict | None = None) -> pd.DataFrame:
    """xera_cfg unused for hitters; kept for API symmetry."""
    _ = xera_cfg
    id_col = _find_col(df, "BatterId", "BatterID")
    name_col = _find_col(df, "Batter")
    team_col = _find_col(df, "BatterTeam")
    hand_col = _find_col(df, "BatterSide")
    if not id_col or not name_col:
        raise ValueError("Hitter aggregation needs BatterId and Batter columns")

    print("  Aggregating hitters: finding PA-ending rows...", flush=True)
    endings = _pa_ending_rows(df)
    print(f"  Aggregating hitters: {len(endings):,} PA endings; grouping pitches...", flush=True)
    endings_by_id = {
        pid: grp for pid, grp in endings.groupby(id_col, sort=False)
    } if id_col in endings.columns and not endings.empty else {}

    groups = list(df.groupby(id_col, sort=False))
    n_players = len(groups)
    print(f"  Aggregating hitters: {n_players:,} batters...", flush=True)
    rows = []
    for i, (pid, g) in enumerate(groups, start=1):
        if i == 1 or i % 500 == 0 or i == n_players:
            print(f"    hitters {i:,}/{n_players:,}", flush=True)
        pe = endings_by_id.get(pid, endings.iloc[0:0])
        pa = len(pe)
        kbb = _find_col(pe, "KorBB")
        n_k = int((pe[kbb] == "Strikeout").sum()) if kbb and pa else 0
        n_bb = int((pe[kbb] == "Walk").sum()) if kbb and pa else 0
        n_hbp = int(_is_hbp(pe).sum()) if pa else 0
        n_sac = 0
        play = _find_col(pe, "PlayResult")
        if play and pa:
            n_sac = int(pe[play].astype(str).str.strip().eq("Sacrifice").sum())
        ab = max(pa - n_bb - n_hbp - n_sac, 0)

        bip = g.loc[_bip_mask(g)]
        ev_col = _find_col(bip, "ExitSpeed")
        la_col = _find_col(bip, "Angle")
        ev = pd.to_numeric(bip[ev_col], errors="coerce") if ev_col else pd.Series(dtype=float)
        la = pd.to_numeric(bip[la_col], errors="coerce") if la_col else pd.Series(dtype=float)

        xba = xslg = xwoba = xwobacon = float("nan")
        if ab > 0:
            xba_col = _find_col(g, "xBA")
            xslg_col = _find_col(g, "xSLG")
            sum_xba = float(pd.to_numeric(bip[xba_col], errors="coerce").fillna(0).sum()) if xba_col else 0.0
            sum_xslg = float(pd.to_numeric(bip[xslg_col], errors="coerce").fillna(0).sum()) if xslg_col else 0.0
            xba = sum_xba / ab
            xslg = sum_xslg / ab

        if pa > 0:
            xwoba = _pa_xwoba_mean(pe)

        if len(bip) and "xwOBAcon" in bip.columns:
            xwobacon = float(pd.to_numeric(bip["xwOBAcon"], errors="coerce").mean())

        swings = _swing_mask(g)
        whiffs = _whiff_mask(g)
        in_zone = _is_in_zone(g)
        side_col = _find_col(g, "PlateLocSide")
        out_zone = ~in_zone & (
            pd.to_numeric(g[side_col], errors="coerce").notna()
            if side_col
            else pd.Series(False, index=g.index)
        )
        chase = swings & out_zone

        barrel_pct = hard_hit_pct = sweet_spot_pct = avg_ev = max_ev = float("nan")
        if len(bip) and len(ev):
            avg_ev = float(ev.mean())
            max_ev = float(ev.max())
            hard_hit_pct = float((ev >= HARD_HIT_EV).mean() * 100)
            if "IsBarrel" in bip.columns:
                barrel_pct = float(bip["IsBarrel"].astype(bool).mean() * 100)
            if len(la):
                sweet_spot_pct = float(((la >= 8) & (la <= 32)).mean() * 100)

        whiff_pct = float(whiffs.sum() / swings.sum() * 100) if swings.any() else float("nan")
        chase_pct = float(chase.sum() / out_zone.sum() * 100) if out_zone.any() else float("nan")

        name = _mode_str(g[name_col]) if name_col in g.columns else ""
        team = _mode_str(g[team_col]) if team_col and team_col in g.columns else ""
        hand = _hand_label(_mode_str(g[hand_col])) if hand_col and hand_col in g.columns else ""

        rows.append(
            {
                "id": _player_id_str(pid),
                "name": _display_name(name),
                "team": team,
                "handedness": hand,
                "position": _guess_position(name, "hitter"),
                "pa": int(pa),
                "xwOBA": xwoba,
                "xBA": xba,
                "xSLG": xslg,
                "xwOBAcon": xwobacon,
                "avg_exit_velo": avg_ev,
                "max_exit_velo": max_ev,
                "barrel_pct": barrel_pct,
                "hard_hit_pct": hard_hit_pct,
                "sweet_spot_pct": sweet_spot_pct,
                "k_pct": (n_k / pa * 100) if pa else float("nan"),
                "bb_pct": (n_bb / pa * 100) if pa else float("nan"),
                "whiff_pct": whiff_pct,
                "chase_pct": chase_pct,
                "sprint_speed": float("nan"),
            }
        )
    print(f"  Aggregating hitters: done ({len(rows):,})", flush=True)
    return pd.DataFrame(rows)


def aggregate_pitchers(df: pd.DataFrame, xera_cfg: dict) -> pd.DataFrame:
    id_col = _find_col(df, "PitcherId", "PitcherID")
    name_col = _find_col(df, "Pitcher")
    team_col = _find_col(df, "PitcherTeam")
    hand_col = _find_col(df, "PitcherThrows")
    if not id_col or not name_col:
        raise ValueError("Pitcher aggregation needs PitcherId and Pitcher columns")

    print("  Aggregating pitchers: finding PA-ending rows...", flush=True)
    endings = _pa_ending_rows(df)
    print(f"  Aggregating pitchers: {len(endings):,} BF endings; grouping pitches...", flush=True)
    endings_by_id = {
        pid: grp for pid, grp in endings.groupby(id_col, sort=False)
    } if id_col in endings.columns and not endings.empty else {}

    groups = list(df.groupby(id_col, sort=False))
    n_players = len(groups)
    print(f"  Aggregating pitchers: {n_players:,} pitchers...", flush=True)
    rows = []
    for i, (pid, g) in enumerate(groups, start=1):
        if i == 1 or i % 500 == 0 or i == n_players:
            print(f"    pitchers {i:,}/{n_players:,}", flush=True)
        pe = endings_by_id.get(pid, endings.iloc[0:0])
        bf = len(pe)
        kbb = _find_col(pe, "KorBB")
        n_k = int((pe[kbb] == "Strikeout").sum()) if kbb and bf else 0
        n_bb = int((pe[kbb] == "Walk").sum()) if kbb and bf else 0

        bip = g.loc[_bip_mask(g)]
        ev_col = _find_col(bip, "ExitSpeed")
        la_col = _find_col(bip, "Angle")
        ev = pd.to_numeric(bip[ev_col], errors="coerce") if ev_col else pd.Series(dtype=float)
        la = pd.to_numeric(bip[la_col], errors="coerce") if la_col else pd.Series(dtype=float)

        play = _find_col(pe, "PlayResult")
        n_hbp = int(_is_hbp(pe).sum()) if bf else 0
        n_sac = int(pe[play].astype(str).str.strip().eq("Sacrifice").sum()) if play and bf else 0
        ab = max(bf - n_bb - n_hbp - n_sac, 0)

        xba = xslg = xwoba = float("nan")
        if ab > 0:
            xba_col = _find_col(g, "xBA")
            xslg_col = _find_col(g, "xSLG")
            sum_xba = float(pd.to_numeric(bip[xba_col], errors="coerce").fillna(0).sum()) if xba_col else 0.0
            sum_xslg = float(pd.to_numeric(bip[xslg_col], errors="coerce").fillna(0).sum()) if xslg_col else 0.0
            xba = sum_xba / ab
            xslg = sum_xslg / ab
        if bf > 0:
            xwoba = _pa_xwoba_mean(pe)
        xera = xera_from_xwoba(xwoba, xera_cfg)

        swings = _swing_mask(g)
        whiffs = _whiff_mask(g)
        in_zone = _is_in_zone(g)
        side_col = _find_col(g, "PlateLocSide")
        out_zone = ~in_zone & (
            pd.to_numeric(g[side_col], errors="coerce").notna() if side_col else pd.Series(False, index=g.index)
        )
        chase = swings & out_zone

        fb = g.loc[_fastball_mask(g)]
        velo_col = _find_col(fb, "RelSpeed")
        spin_col = _find_col(fb, "SpinRate")
        avg_fb_velo = float(pd.to_numeric(fb[velo_col], errors="coerce").mean()) if velo_col and len(fb) else float("nan")
        avg_fb_spin = float(pd.to_numeric(fb[spin_col], errors="coerce").mean()) if spin_col and len(fb) else float("nan")

        stuff = float("nan")
        if "StuffPlus" in g.columns:
            stuff = float(pd.to_numeric(g["StuffPlus"], errors="coerce").mean())

        arm = float("nan")
        if "ArmAngle" in g.columns:
            arm = float(pd.to_numeric(g["ArmAngle"], errors="coerce").mean())

        barrel_pct = hard_hit_pct = avg_ev = gb_pct = float("nan")
        if len(bip) and len(ev):
            avg_ev = float(ev.mean())
            hard_hit_pct = float((ev >= HARD_HIT_EV).mean() * 100)
            if "IsBarrel" in bip.columns:
                barrel_pct = float(bip["IsBarrel"].astype(bool).mean() * 100)
            if len(la):
                gb_pct = float((la < 10).mean() * 100)

        whiff_pct = float(whiffs.sum() / swings.sum() * 100) if swings.any() else float("nan")
        chase_pct = float(chase.sum() / out_zone.sum() * 100) if out_zone.any() else float("nan")

        name = _mode_str(g[name_col]) if name_col in g.columns else ""
        team = _mode_str(g[team_col]) if team_col and team_col in g.columns else ""
        hand = _hand_label(_mode_str(g[hand_col])) if hand_col and hand_col in g.columns else ""

        rows.append(
            {
                "id": _player_id_str(pid),
                "name": _display_name(name),
                "team": team,
                "handedness": hand,
                "position": _guess_position(name, "pitcher"),
                "bf": int(bf),
                "xERA": xera,
                "xwOBA": xwoba,
                "xBA": xba,
                "xSLG": xslg,
                "StuffPlus": stuff,
                "avg_fb_velo": avg_fb_velo,
                "avg_fb_spin": avg_fb_spin,
                "ArmAngle": arm,
                "k_pct": (n_k / bf * 100) if bf else float("nan"),
                "bb_pct": (n_bb / bf * 100) if bf else float("nan"),
                "whiff_pct": whiff_pct,
                "chase_pct": chase_pct,
                "barrel_pct": barrel_pct,
                "hard_hit_pct": hard_hit_pct,
                "avg_exit_velo": avg_ev,
                "gb_pct": gb_pct,
            }
        )
    print(f"  Aggregating pitchers: done ({len(rows):,})", flush=True)
    return pd.DataFrame(rows)


def percentile_rank(series: pd.Series, *, lower_is_better: bool) -> pd.Series:
    """0–100 integer percentiles; NaN inputs stay NaN."""
    s = pd.to_numeric(series, errors="coerce")
    ranked_input = -s if lower_is_better else s
    pct = ranked_input.rank(pct=True, method="average") * 100.0
    return pct.round().astype("Float64")


def build_player_records(
    players: pd.DataFrame,
    metrics: list[dict],
    *,
    role: str,
    min_count: int,
) -> tuple[list[dict], list[str], int]:
    count_col = "pa" if role == "hitter" else "bf"
    qualified = players[players[count_col] >= min_count].copy()
    skipped_metrics: list[str] = []

    active_metrics: list[dict] = []
    pct_cols: dict[str, pd.Series] = {}
    for m in metrics:
        src = m["source"]
        if src not in players.columns or players[src].isna().all():
            skipped_metrics.append(f"{m['key']} (missing/empty {src})")
            continue
        active_metrics.append(m)
        if not qualified.empty and qualified[src].notna().any():
            pct_cols[m["key"]] = percentile_rank(
                qualified[src], lower_is_better=(m["direction"] == "lower")
            )

    records = []
    for idx, row in players.iterrows():
        is_qual = int(row[count_col]) >= min_count
        metric_list = []
        for m in active_metrics:
            src = m["source"]
            raw_j = to_jsonable(row.get(src))
            pct = None
            if is_qual and m["key"] in pct_cols and idx in pct_cols[m["key"]].index:
                pct_val = pct_cols[m["key"]].loc[idx]
                pct = None if pd.isna(pct_val) else int(pct_val)
            metric_list.append(
                {
                    "key": m["key"],
                    "label": m["label"],
                    "value": raw_j,
                    "formatted": format_value(raw_j, m["format"]),
                    "percentile": pct,
                    "group": m["group"],
                }
            )
        records.append(
            {
                "id": str(row["id"]),
                "name": row["name"],
                "team": row["team"],
                "handedness": row.get("handedness", ""),
                "position": row.get("position", "—"),
                "type": role,
                count_col: int(row[count_col]),
                "qualified": bool(is_qual),
                "metrics": metric_list,
            }
        )
    return records, skipped_metrics, int((players[count_col] >= min_count).sum())


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def _default(o):
        if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
            return None
        if isinstance(o, (np.floating,)):
            v = float(o)
            return None if math.isnan(v) or math.isinf(v) else v
        if isinstance(o, (np.integer,)):
            return int(o)
        raise TypeError(type(o))

    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False, default=_default)
        fh.write("\n")


def run(
    hitters_path: Path,
    pitchers_path: Path,
    out_dir: Path,
    min_pa: int,
    min_bf: int,
    models_dir: Path,
    *,
    enriched_cache: Path | None = None,
    save_enriched: bool = True,
) -> None:
    xera_cfg = load_xera_config(models_dir)

    # Default cache next to the source CSV (e.g. data/Master2026_enriched.parquet)
    hit_cache = enriched_cache or hitters_path.with_name(f"{hitters_path.stem}_enriched.parquet")

    print(f"Loading hitters from {hitters_path}...", flush=True)
    hit_raw = load_pitch_table(
        hitters_path,
        models_dir,
        enriched_cache=hit_cache,
        save_enriched=save_enriched,
    )
    print("Starting hitter aggregation (this can take a while on full-season files)...", flush=True)
    hitters = aggregate_hitters(hit_raw)
    print(f"  Aggregated {len(hitters)} hitters", flush=True)

    print(f"Loading pitchers from {pitchers_path}...", flush=True)
    # Same file is fine for --test — reuse enriched frame (skip second model pass)
    if pitchers_path.resolve() == hitters_path.resolve():
        pit_raw = hit_raw
        print("  Reusing in-memory enriched pitches for pitchers", flush=True)
    else:
        pit_cache = enriched_cache or pitchers_path.with_name(
            f"{pitchers_path.stem}_enriched.parquet"
        )
        pit_raw = load_pitch_table(
            pitchers_path,
            models_dir,
            enriched_cache=pit_cache,
            save_enriched=save_enriched,
        )
    print("Starting pitcher aggregation...", flush=True)
    pitchers = aggregate_pitchers(pit_raw, xera_cfg)
    print(f"  Aggregated {len(pitchers)} pitchers", flush=True)

    hitter_records, h_skip, h_qual = build_player_records(
        hitters, HITTER_METRICS, role="hitter", min_count=min_pa
    )
    pitcher_records, p_skip, p_qual = build_player_records(
        pitchers, PITCHER_METRICS, role="pitcher", min_count=min_bf
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    hit_out = out_dir / "hitters_percentiles.json"
    pit_out = out_dir / "pitchers_percentiles.json"
    idx_out = out_dir / "players_index.json"

    write_json(hit_out, hitter_records)
    write_json(pit_out, pitcher_records)

    index = []
    for r in hitter_records:
        index.append(
            {
                "id": r["id"],
                "name": r["name"],
                "team": r["team"],
                "type": "hitter",
                "qualified": r["qualified"],
                "pa": r["pa"],
            }
        )
    for r in pitcher_records:
        index.append(
            {
                "id": r["id"],
                "name": r["name"],
                "team": r["team"],
                "type": "pitcher",
                "qualified": r["qualified"],
                "bf": r["bf"],
            }
        )
    write_json(idx_out, index)

    print("\n=== Summary ===")
    print(f"Hitters: {len(hitter_records)} total, {h_qual} qualified (min PA={min_pa})")
    print(f"Pitchers: {len(pitcher_records)} total, {p_qual} qualified (min BF={min_bf})")
    if h_skip:
        print("Hitter metrics skipped:")
        for s in h_skip:
            print(f"  - {s}")
    if p_skip:
        print("Pitcher metrics skipped:")
        for s in p_skip:
            print(f"  - {s}")
    print(f"Wrote {hit_out}")
    print(f"Wrote {pit_out}")
    print(f"Wrote {idx_out}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build DAM-Savant percentile JSON")
    parser.add_argument("--hitters", default=None, help="Pitch-level CSV for hitters")
    parser.add_argument("--pitchers", default=None, help="Pitch-level CSV for pitchers")
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--min-pa", type=int, default=50)
    parser.add_argument("--min-bf", type=int, default=50)
    parser.add_argument("--models-dir", default=str(ROOT / "models"))
    parser.add_argument(
        "--test",
        action="store_true",
        help=f"Use example dataset {DEFAULT_EXAMPLE.name} for both roles",
    )
    parser.add_argument(
        "--enriched-cache",
        default=None,
        help="Parquet cache path (default: <input_stem>_enriched.parquet next to the CSV)",
    )
    parser.add_argument(
        "--no-save-enriched",
        action="store_true",
        help="Do not write enriched parquet after apply_models",
    )
    args = parser.parse_args(argv)

    if args.test:
        if not DEFAULT_EXAMPLE.exists():
            print(f"ERROR: example dataset not found: {DEFAULT_EXAMPLE}", file=sys.stderr)
            return 1
        hitters = pitchers = DEFAULT_EXAMPLE
    else:
        hitters = Path(args.hitters) if args.hitters else DEFAULT_EXAMPLE
        pitchers = Path(args.pitchers) if args.pitchers else DEFAULT_EXAMPLE

    if not Path(hitters).exists():
        print(f"ERROR: hitters file not found: {hitters}", file=sys.stderr)
        return 1
    if not Path(pitchers).exists():
        print(f"ERROR: pitchers file not found: {pitchers}", file=sys.stderr)
        return 1

    run(
        Path(hitters),
        Path(pitchers),
        Path(args.out_dir),
        args.min_pa,
        args.min_bf,
        Path(args.models_dir),
        enriched_cache=Path(args.enriched_cache) if args.enriched_cache else None,
        save_enriched=not args.no_save_enriched,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
