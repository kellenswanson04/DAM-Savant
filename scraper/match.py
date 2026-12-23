"""Join scraped roster names to Trackman player names."""

from __future__ import annotations

import pandas as pd

from scraper.schema import normalize_person_name


def match_players(
    scraped: pd.DataFrame,
    trackman: pd.DataFrame,
    *,
    scraped_name: str = "player",
    trackman_name: str = "player",
    code_col: str = "trackman_code",
    jersey_col: str = "jersey",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Match on (trackman_code, normalized name), using jersey as a tiebreaker.

    Returns ``(matched, unmatched_scraped)``.
    """
    left = scraped.copy()
    right = trackman.copy()
    left["_norm"] = left[scraped_name].map(normalize_person_name)
    right["_norm"] = right[trackman_name].map(normalize_person_name)
    left["_code"] = left[code_col].astype(str).str.upper()
    right["_code"] = right[code_col].astype(str).str.upper()

    matched_rows = []
    unmatched_idx = []
    grouped = {key: grp for key, grp in right.groupby(["_code", "_norm"], dropna=False)}
    for idx, row in left.iterrows():
        candidates = grouped.get((row["_code"], row["_norm"]))
        if candidates is None or candidates.empty:
            unmatched_idx.append(idx)
            continue
        chosen = candidates.iloc[0]
        if len(candidates) > 1 and jersey_col in left.columns and jersey_col in right.columns:
            jersey = str(row.get(jersey_col) or "")
            jersey_hits = candidates[candidates[jersey_col].astype(str) == jersey]
            if len(jersey_hits) == 1:
                chosen = jersey_hits.iloc[0]
        matched_rows.append({**row.to_dict(), "matched_player": chosen.get(trackman_name)})
    matched = pd.DataFrame(matched_rows)
    unmatched = left.loc[unmatched_idx].drop(columns=["_norm", "_code"], errors="ignore")
    return matched, unmatched
