"""
Apply DAM-Savant models to raw TrackMan pitch-level CSVs.

Adds pitch-level columns when missing:
  xBA, xSLG, xwOBA (BIP only), xwOBAcon, StuffPlus, StuffPlus_vs_LHH/RHH,
  IsBarrel, and ArmAngle when pitcher heights are provided.

Does NOT invent values. Models that cannot load or lack required inputs are
skipped with a warning. out_expectancy_model.pkl is skipped (sklearn version
skew). Arm angle needs HeightInches (via --heights CSV).

Usage:
  python apply_models.py --input DamSavant-TestData.csv --output data/enriched_pitches.csv
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"

# 2026-style linear weights for RF/LGBM outcome classes 0–4
WOBA_BY_CLASS = {0: 0.0, 1: 0.890, 2: 1.261, 3: 1.596, 4: 2.049}
FIXED_WOBA = {"Walk": 0.690, "HitByPitch": 0.720, "Strikeout": 0.0, "Sacrifice": 0.065}


def _find_col(df: pd.DataFrame, *candidates: str) -> str | None:
    lower = {str(c).casefold(): c for c in df.columns}
    for cand in candidates:
        if cand.casefold() in lower:
            return lower[cand.casefold()]
    return None


def _bip_mask(df: pd.DataFrame) -> pd.Series:
    call_col = _find_col(df, "PitchCall")
    ev_col = _find_col(df, "ExitSpeed")
    la_col = _find_col(df, "Angle")
    if not ev_col or not la_col:
        return pd.Series(False, index=df.index)
    ev = pd.to_numeric(df[ev_col], errors="coerce")
    la = pd.to_numeric(df[la_col], errors="coerce")
    valid = ev.notna() & la.notna() & (ev > 0)
    if call_col:
        in_play = df[call_col].astype(str).str.strip().str.casefold().eq("inplay")
        return in_play & valid
    return valid


def barrel_flags(exit_speed, launch_angle) -> np.ndarray:
    """Statcast barrel zone: 26–30° at 98 mph, widening to 8–50° at 116 mph."""
    ev = np.asarray(exit_speed, dtype=float)
    la = np.asarray(launch_angle, dtype=float)
    span = np.clip(ev, 98, 116)
    lower = 26 - (span - 98)
    upper = 30 + (span - 98) * (20 / 18)
    return np.isfinite(ev) & np.isfinite(la) & (ev >= 98) & (la >= lower) & (la <= upper)


def _load_model(path: Path, label: str):
    if not path.exists():
        print(f"  SKIP {label}: missing {path.name}")
        return None
    try:
        print(f"  Loading {label} ({path.name})...")
        return joblib.load(path)
    except Exception as exc:
        print(f"  SKIP {label}: {type(exc).__name__}: {exc}")
        return None


def _proba_expected(model, X: pd.DataFrame, mode: str) -> np.ndarray:
    """mode: 'hit' | 'bases' | 'woba'"""
    proba = model.predict_proba(X)
    classes = np.asarray(model.classes_)
    if mode == "hit":
        # P(hit): prefer class 1 if binary, else sum of positive classes
        if set(classes.tolist()) <= {0, 1}:
            hit_idx = list(classes).index(1) if 1 in classes else -1
            return proba[:, hit_idx] if hit_idx >= 0 else proba[:, -1]
        return proba[:, classes > 0].sum(axis=1)
    if mode == "bases":
        return (proba * classes.astype(float)).sum(axis=1)
    # woba
    weights = np.array([WOBA_BY_CLASS.get(int(c), 0.0) for c in classes], dtype=float)
    return proba @ weights


def apply_bip_models(df: pd.DataFrame, models_dir: Path = MODELS) -> pd.DataFrame:
    out = df.copy()
    bip = _bip_mask(out)
    ev_col = _find_col(out, "ExitSpeed")
    la_col = _find_col(out, "Angle")
    if ev_col is None or la_col is None:
        print("  SKIP BIP models: need ExitSpeed + Angle")
        return out

    X = pd.DataFrame(
        {
            "ExitSpeed": pd.to_numeric(out.loc[bip, ev_col], errors="coerce"),
            "Angle": pd.to_numeric(out.loc[bip, la_col], errors="coerce"),
        }
    )

    specs = [
        ("xBA", models_dir / "xba-model.pkl", "hit"),
        ("xSLG", models_dir / "xslg-model.pkl", "bases"),
        ("xwOBA", models_dir / "xwoba-model.pkl", "woba"),
        ("xwOBAcon", models_dir / "xwobacon_model_lgbm_tuned_ev_la.pkl", "woba"),
    ]
    for col, path, mode in specs:
        if col in out.columns and out[col].notna().any():
            print(f"  KEEP existing {col}")
            continue
        model = _load_model(path, col)
        out[col] = np.nan
        if model is None or not bip.any():
            continue
        try:
            preds = _proba_expected(model, X, mode)
            out.loc[bip, col] = preds
            print(f"  OK {col}: scored {int(bip.sum())} BIP rows")
        except Exception as exc:
            print(f"  SKIP {col}: predict failed: {exc}")
        finally:
            del model

    # Barrel flag from EV/LA (not a pickle)
    if "IsBarrel" not in out.columns:
        out["IsBarrel"] = False
    if bip.any():
        flags = barrel_flags(X["ExitSpeed"], X["Angle"])
        out.loc[bip, "IsBarrel"] = flags

    return out


def apply_stuff_plus(df: pd.DataFrame, models_dir: Path = MODELS) -> pd.DataFrame:
    try:
        from stuff_plus import add_stuff_plus, add_stuff_plus_vs_handed
    except ImportError as exc:
        print(f"  SKIP Stuff+: cannot import stuff_plus ({exc})")
        return df

    out = df
    stuff_path = models_dir / "stuff-plus-model.pkl"
    if "StuffPlus" in out.columns and out["StuffPlus"].notna().any():
        print("  KEEP existing StuffPlus")
    elif stuff_path.exists():
        try:
            print("  Loading StuffPlus...")
            scored = add_stuff_plus(out, stuff_path)
            out = scored
            n = int(out["StuffPlus"].notna().sum()) if "StuffPlus" in out.columns else 0
            print(f"  OK StuffPlus: scored {n} pitches")
        except Exception as exc:
            print(f"  SKIP StuffPlus: {exc}")
    else:
        print("  SKIP StuffPlus: model file missing")

    handed_path = models_dir / "stuff-vs-handed.pkl"
    have_handed = (
        "StuffPlus_vs_LHH" in out.columns
        and out["StuffPlus_vs_LHH"].notna().any()
    )
    if have_handed:
        print("  KEEP existing StuffPlus vs handed")
    elif handed_path.exists():
        try:
            print("  Loading StuffPlus vs handed...")
            scored = add_stuff_plus_vs_handed(out, handed_path)
            # Preserve any columns already on out that handed scorer may have rebuilt
            for col in scored.columns:
                out[col] = scored[col].to_numpy()
            print("  OK StuffPlus vs handed")
        except Exception as exc:
            print(f"  SKIP StuffPlus vs handed: {exc}")
    else:
        print("  SKIP StuffPlus vs handed: model file missing")

    return out


def apply_arm_angle(
    df: pd.DataFrame,
    heights: pd.DataFrame | None,
    models_dir: Path = MODELS,
) -> pd.DataFrame:
    out = df.copy()
    if "ArmAngle" in out.columns and out["ArmAngle"].notna().any():
        print("  KEEP existing ArmAngle")
        return out

    model = _load_model(models_dir / "arm-angle-model.pkl", "ArmAngle")
    out["ArmAngle"] = np.nan
    if model is None:
        return out

    rel_side = _find_col(out, "RelSide")
    rel_height = _find_col(out, "RelHeight")
    extension = _find_col(out, "Extension")
    throws = _find_col(out, "PitcherThrows")
    pid = _find_col(out, "PitcherId")
    pname = _find_col(out, "Pitcher")

    if not all([rel_side, rel_height, extension, throws]):
        print("  SKIP ArmAngle: need RelSide, RelHeight, Extension, PitcherThrows")
        return out

    if heights is None or heights.empty:
        print("  SKIP ArmAngle: no pitcher heights provided (--heights)")
        return out

    # Normalize heights table: PitcherId or Pitcher + HeightInches
    h = heights.copy()
    h.columns = [str(c).strip() for c in h.columns]
    height_col = _find_col(h, "HeightInches", "Height", "height_inches")
    id_col = _find_col(h, "PitcherId", "player_id", "id")
    name_col = _find_col(h, "Pitcher", "Name", "player")
    if height_col is None:
        print("  SKIP ArmAngle: heights file needs HeightInches")
        return out

    height_map = {}
    if id_col:
        for _, row in h.iterrows():
            try:
                height_map[("id", int(row[id_col]))] = float(row[height_col])
            except Exception:
                continue
    if name_col:
        for _, row in h.iterrows():
            try:
                height_map[("name", str(row[name_col]).strip().casefold())] = float(row[height_col])
            except Exception:
                continue

    def lookup_height(row) -> float:
        if pid and pd.notna(row[pid]):
            try:
                v = height_map.get(("id", int(row[pid])))
                if v is not None:
                    return v
            except Exception:
                pass
        if pname and pd.notna(row[pname]):
            v = height_map.get(("name", str(row[pname]).strip().casefold()))
            if v is not None:
                return v
        return np.nan

    heights_series = out.apply(lookup_height, axis=1)
    valid = (
        heights_series.notna()
        & pd.to_numeric(out[rel_side], errors="coerce").notna()
        & pd.to_numeric(out[rel_height], errors="coerce").notna()
        & pd.to_numeric(out[extension], errors="coerce").notna()
    )
    if not valid.any():
        print("  SKIP ArmAngle: no rows with height + release metrics")
        return out

    feats = pd.DataFrame(
        {
            "abs_rel_x": pd.to_numeric(out.loc[valid, rel_side], errors="coerce").abs() * 12.0,
            "rel_z": pd.to_numeric(out.loc[valid, rel_height], errors="coerce") * 12.0,
            "extension_inches": pd.to_numeric(out.loc[valid, extension], errors="coerce") * 12.0,
            "HeightInches": heights_series.loc[valid].to_numpy(),
            "is_lh": out.loc[valid, throws]
            .astype(str)
            .str.strip()
            .str.casefold()
            .isin(["left", "l", "lhp"])
            .astype(int),
        }
    )
    try:
        out.loc[valid, "ArmAngle"] = model.predict(feats[list(model.feature_names_in_)])
        print(f"  OK ArmAngle: scored {int(valid.sum())} pitches")
    except Exception as exc:
        print(f"  SKIP ArmAngle: predict failed: {exc}")
    return out


def apply_models(
    df: pd.DataFrame,
    *,
    models_dir: Path = MODELS,
    heights: pd.DataFrame | None = None,
    skip_stuff: bool = False,
    skip_bip: bool = False,
) -> pd.DataFrame:
    print("Applying models...")
    # Soft note for known unloadable pickle
    oe = models_dir / "out_expectancy_model.pkl"
    if oe.exists():
        print(
            "  NOTE: out_expectancy_model.pkl present but skipped "
            "(sklearn _loss / version mismatch; not needed for percentiles)."
        )

    out = df
    if not skip_bip:
        out = apply_bip_models(out, models_dir)
    if not skip_stuff:
        out = apply_stuff_plus(out, models_dir)
    out = apply_arm_angle(out, heights, models_dir)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Apply DAM-Savant models to TrackMan CSV")
    parser.add_argument("--input", "-i", default="DamSavant-TestData.csv")
    parser.add_argument("--output", "-o", default="data/enriched_pitches.csv")
    parser.add_argument("--models-dir", default=str(MODELS))
    parser.add_argument(
        "--heights",
        default=None,
        help="Optional CSV with PitcherId/Pitcher + HeightInches for arm angle",
    )
    parser.add_argument("--skip-stuff", action="store_true")
    parser.add_argument("--skip-bip", action="store_true")
    args = parser.parse_args(argv)

    inp = Path(args.input)
    if not inp.exists():
        print(f"ERROR: input not found: {inp}", file=sys.stderr)
        return 1

    print(f"Reading {inp}...")
    df = pd.read_csv(inp, low_memory=False)
    print(f"  {len(df)} rows, {len(df.columns)} columns")

    heights = None
    if args.heights:
        heights = pd.read_csv(args.heights)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        enriched = apply_models(
            df,
            models_dir=Path(args.models_dir),
            heights=heights,
            skip_stuff=args.skip_stuff,
            skip_bip=args.skip_bip,
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(enriched)} rows, {len(enriched.columns)} columns)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
