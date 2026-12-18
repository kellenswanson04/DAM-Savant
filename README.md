# DAM-Savant

Baseball Savant-style **player percentile pages** for the 2026 season. Static HTML/CSS/JS for GitHub Pages — no build step, no backend.

## Folder structure

```
DAM-Savant/
  index.html              # Player page (percentile rankings)
  build_percentiles.py    # Aggregate pitches → percentile JSON
  apply_models.py         # Score raw TrackMan with local .pkl models
  stuff_plus.py           # Required to unpickle Stuff+ models
  DamSavant-TestData.csv  # Example pitch-level dataset (TEST_DAT focus)
  data/
    players_index.json
    hitters_percentiles.json
    pitchers_percentiles.json
  models/                 # Local only — large .pkl files (see .gitignore)
```

## Quick start (test data)

```bash
# 1) Build JSON from the example TrackMan file
python build_percentiles.py --test

# 2) Serve locally (required — browsers block fetch() on file://)
# Bind IPv4 explicitly. On Windows, plain `python -m http.server 8000` often
# listens on IPv6 (::) only; opening http://localhost:8000 then yields
# ERR_EMPTY_RESPONSE because the browser hits 127.0.0.1 / a mismatched stack.
python -m http.server 8000 --bind 127.0.0.1
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) (prefer the IPv4 URL over `localhost`). The page defaults to the top-PA **TEST_DAT** hitter; use the **Pitcher** tab for the top-BF TEST_DAT pitcher. Search works by name or team.

## Full-season regenerate

Use the season TrackMan dump (same 170-column schema as the test file). Example with `data/Master2026.csv` (~2 GB, no precomputed xBA/xwOBA/Stuff+ — models run automatically):

```bash
python build_percentiles.py --hitters data/Master2026.csv --pitchers data/Master2026.csv --out-dir data --min-pa 50 --min-bf 50
```

Expect a long run: the CSV is large, and `build_percentiles` loads the big RF pickles (`xba` / `xslg` / `xwoba`) once each to score every ball in play before aggregating. Have several GB of free RAM. Outputs overwrite `data/hitters_percentiles.json`, `data/pitchers_percentiles.json`, and `data/players_index.json`.

After the first successful model pass, an enriched cache is written next to the CSV (e.g. `data/Master2026_enriched.parquet`). Re-runs reuse that cache and skip re-scoring unless you delete it. Override with `--enriched-cache PATH` or disable writes with `--no-save-enriched`.

Generic form:

```bash
python build_percentiles.py \
  --hitters path/to/2026_pitches.csv \
  --pitchers path/to/2026_pitches.csv \
  --out-dir data \
  --min-pa 50 \
  --min-bf 50
```

`--hitters` / `--pitchers` expect **TrackMan pitch-level** CSVs (same schema as `DamSavant-TestData.csv`). The same file can be passed for both. If model output columns are missing, `build_percentiles.py` calls `apply_models` automatically.

Optional standalone enrichment:

```bash
python apply_models.py -i DamSavant-TestData.csv -o data/enriched_pitches.csv
# Arm angle needs pitcher heights:
python apply_models.py -i pitches.csv -o enriched.csv --heights pitcher_heights.csv
```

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

**Commit:** `index.html`, `build_percentiles.py`, `apply_models.py`, `stuff_plus.py`, `README.md`, `.gitignore`, and the generated `data/*.json`.

**Do not commit:** `models/*.pkl` (multi-GB). Keep them locally for regenerating JSON. `parkfactor.csv` is small and optional.

## Notes

- Example data has only three qualified hitters and three qualified pitchers at the default mins — percentiles among that pool are coarse but enough to exercise the UI.
- Sprint speed and arm angle are skipped when source data is absent (no invented values).
- `out_expectancy_model.pkl` currently fails to load on newer scikit-learn (missing `_loss`); it is not required for the percentile panel.
