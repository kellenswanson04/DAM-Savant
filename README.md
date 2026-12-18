# DAM-Savant

Baseball Savant-style **player percentile pages**. Static HTML/CSS/JS for GitHub Pages — no build step, no backend.

**GitHub Pages ships a public demo only:** synthetic `TEST_DAT` / `UNK_NOW` players from `DamSavant-TestData.csv`. Real season dumps (`Master2026.csv`, private JSON) stay local and are gitignored.

## Folder structure

```
DAM-Savant/
  index.html              # Player page (percentile rankings)
  build_percentiles.py    # Aggregate pitches → percentile JSON
  apply_models.py         # Score raw TrackMan with local .pkl models
  stuff_plus.py           # Required to unpickle Stuff+ models
  DamSavant-TestData.csv  # Public example pitches (safe to commit)
  data/                   # Demo JSON for the live page (from --test)
    players_index.json
    hitters_percentiles.json
    pitchers_percentiles.json
  data/private/           # Local full-season outputs only (gitignored)
  models/                 # Local .pkl files (gitignored)
```

## Quick start (demo / GitHub Pages data)

```bash
# 1) Rebuild public demo JSON from the example TrackMan file
python build_percentiles.py --test

# 2) Serve locally (required — browsers block fetch() on file://)
# Bind IPv4 explicitly on Windows:
python -m http.server 8000 --bind 127.0.0.1
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Defaults to the top-PA **TEST_DAT** hitter; use the **Pitcher** tab for the top-BF TEST_DAT pitcher.

## Full-season (private — do not overwrite demo `data/`)

Write private outputs under `data/private/` so the committed demo JSON is never replaced:

```bash
python build_percentiles.py --hitters data/Master2026.csv --pitchers data/Master2026.csv --out-dir data/private --min-pa 50 --min-bf 50
```

To preview private results locally, temporarily point `index.html` fetches at `data/private/…`, or copy those JSON files over `data/` **without committing**.

Expect a long run (large CSV + RF models). After the first model pass, an enriched cache is written next to the CSV (e.g. `data/Master2026_enriched.parquet`, gitignored). Re-runs reuse it unless you delete it.

`--hitters` / `--pitchers` expect TrackMan pitch-level CSVs (same schema as `DamSavant-TestData.csv`).

## Percentile method

Among qualified players only (`PA >= --min-pa`, `BF >= --min-bf`):

`percentile = round(rank(pct=True, method="average") * 100)`

Lower-is-better metrics (e.g. pitcher xERA, hitter K%) are **negated before ranking** so a higher percentile is always better.

**Unqualified players still appear** in `data/*_percentiles.json`, `players_index.json`, and site search. They keep raw metric values with `percentile: null` and `qualified: false`. The UI shows a **Not qualified** badge, muted **N/A** percentile bubbles, and does not invent ranks.

## Add a metric

1. Ensure the aggregate step in `build_percentiles.py` produces a player-level column.
2. Append an entry to `HITTER_METRICS` or `PITCHER_METRICS` at the top of that file:

```python
{"key": "my_metric", "source": "column_name", "label": "My Metric",
 "direction": "higher",  # or "lower"
 "format": "pct1",       # rate3 | float0 | float1 | float2 | pct1
 "group": "Plate Discipline"}
```

3. Re-run `python build_percentiles.py --test` (or full-season paths).

## What to commit for GitHub Pages

**Commit:** `index.html`, Python scripts, `README.md`, `.gitignore`, `DamSavant-TestData.csv` (demo pitches), and **demo** `data/*.json` from `python build_percentiles.py --test`.

**Do not commit:** `models/*.pkl`, `data/Master2026.csv`, `*_enriched.parquet`, or anything under `data/private/`.

## Notes

- Example data has only three qualified hitters and three qualified pitchers at the default mins — percentiles among that pool are coarse but enough to exercise the UI.
- Sprint speed and arm angle are skipped when source data is absent (no invented values).
- `out_expectancy_model.pkl` currently fails to load on newer scikit-learn (missing `_loss`); it is not required for the percentile panel.
