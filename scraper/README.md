# D1 roster and stats scraper

Scrapes college baseball roster bios and 2026 counting stats into a common schema.

## Setup

```bash
pip install -r requirements.txt
```

Playwright is optional and only used with `--browser` when plain HTTP finds no players. Do not install Chromium until you approve:

```bash
pip install playwright
playwright install chromium
```

## Usage

Platform detection for every school in `trackman_d1_cube_index.csv`:

```bash
python -m scraper.run --detect --all --out-dir data/
```

Roster scrape for a subset:

```bash
python -m scraper.run --codes TEN_VOL HAW_WAR LSU_TIG --out-dir data/private
```

Full roster scrape (private; do not commit the output):

```bash
python -m scraper.run --all --out-dir data/private
```

Also pull 2026 batting and pitching:

```bash
python -m scraper.run --codes TEN_VOL --stats --out-dir data/private
```

`--refresh` ignores `cache/html/`. Cached pages are reused otherwise.

Public GitHub Pages demo data is separate: `python build_percentiles.py --test`. Do not publish `data/private/` or `Master2026`.

## Outputs

- `data/school_platforms.csv` — platform per school
- `players_info.csv` / `players_info.json`
- `scrape_report.csv`
- `stats_batting_2026.csv` / `stats_pitching_2026.csv`

## Adding an adapter

1. Add a function that accepts `html`, `base_url`, and `trackman_code` and returns a DataFrame with the columns in `scraper.schema.PLAYER_COLUMNS`.
2. Register it in `scraper/adapters/pipeline.py` `ADAPTERS`, earlier if it is more reliable than tables.
3. Add a fixture under `tests/fixtures/` and a pytest in `tests/`.

If the default `/roster` page is an empty upcoming-season shell, the scraper tries `/roster/2026` and `/roster/season/2026`. Per-school URL exceptions belong only in `data/manual_overrides.csv` (`trackman_code`, `roster_url`, `stats_url`, `notes`).
