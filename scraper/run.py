"""CLI for roster, platform, and stats scraping."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from scraper.adapters.pipeline import scrape_roster_html
from scraper.browser import playwright_available, render_html
from scraper.detect import detect_platform
from scraper.http import FetchError, PoliteClient
from scraper.match import match_players
from scraper.schema import PLAYER_COLUMNS, filled_ratio
from scraper.stats import parse_stats_html
from scraper.urls import roster_season_urls, roster_url, stats_fallback_urls, stats_url

ROOT = Path(__file__).resolve().parents[1]
INDEX_CSV = ROOT / "trackman_d1_cube_index.csv"
OVERRIDES_CSV = ROOT / "data" / "manual_overrides.csv"

REPORT_FIELDS = [
    "jersey",
    "position",
    "height",
    "weight",
    "bats",
    "class",
    "hometown",
    "headshot_url",
    "bio_url",
]


def load_index(path: Path = INDEX_CSV) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str)


def load_overrides(path: Path = OVERRIDES_CSV) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    frame = pd.read_csv(path, dtype=str).fillna("")
    out: dict[str, dict[str, str]] = {}
    for _, row in frame.iterrows():
        code = str(row.get("trackman_code", "")).strip().upper()
        if code:
            out[code] = {k: str(row.get(k, "")).strip() for k in frame.columns}
    return out


def select_schools(
    index: pd.DataFrame,
    *,
    codes: list[str] | None,
    limit: int | None,
    all_schools: bool,
) -> pd.DataFrame:
    frame = index.copy()
    if codes:
        wanted = {c.strip().upper() for c in codes}
        frame = frame[frame["trackman_code"].str.upper().isin(wanted)]
    elif not all_schools and limit is None:
        # Default to a small subset so a bare invocation cannot hammer every site.
        frame = frame.head(10)
    if limit is not None:
        frame = frame.head(limit)
    return frame.reset_index(drop=True)


def _status(player_count: int, error: str) -> str:
    if error and player_count == 0:
        return "fail"
    if player_count >= 15 and not error:
        return "ok"
    if player_count > 0:
        return "partial"
    return "fail"


def scrape_school(
    client: PoliteClient,
    row: pd.Series,
    overrides: dict[str, dict[str, str]],
    *,
    use_browser: bool,
) -> tuple[pd.DataFrame, dict]:
    code = str(row["trackman_code"]).strip()
    override = overrides.get(code.upper(), {})
    url = roster_url(row.get("baseball_link"), override.get("roster_url") or None)
    report = {
        "trackman_code": code,
        "college_name": row.get("college_name"),
        "url": url or "",
        "status": "fail",
        "platform": "",
        "players": 0,
        "error": "",
    }
    if not url:
        report["error"] = "missing baseball_link"
        return pd.DataFrame(columns=PLAYER_COLUMNS), report
    try:
        html = client.fetch(url, trackman_code=code, page="roster")
    except FetchError as err:
        report["error"] = str(err)
        return pd.DataFrame(columns=PLAYER_COLUMNS), report

    platform = detect_platform(html, base_url=url, trackman_code=code)
    frame, adapter = scrape_roster_html(html, base_url=url, trackman_code=code)
    # Some schools have published the 2026 roster while the default /roster page is an empty 2027 shell.
    if frame.empty and not override.get("roster_url"):
        for season_url in roster_season_urls(row.get("baseball_link"), 2026):
            try:
                season_html = client.fetch(season_url, trackman_code=code, page="roster_2026")
            except FetchError:
                continue
            season_frame, season_adapter = scrape_roster_html(
                season_html, base_url=season_url, trackman_code=code
            )
            if not season_frame.empty:
                html = season_html
                url = season_url
                frame, adapter = season_frame, season_adapter
                platform = detect_platform(season_html, base_url=season_url, trackman_code=code)
                report["url"] = season_url
                break
    if frame.empty and use_browser and playwright_available():
        try:
            html = render_html(url)
            client.write_cache(code, "roster_rendered", html)
            platform = "js_rendered"
            frame, adapter = scrape_roster_html(html, base_url=url, trackman_code=code)
        except Exception as err:
            report["error"] = f"browser fallback failed: {err}"
    report["platform"] = platform if frame.empty else (adapter or platform)
    report["players"] = int(len(frame))
    for field in REPORT_FIELDS:
        report[f"pct_{field}"] = round(100.0 * filled_ratio(frame, field), 1)
    report["status"] = _status(len(frame), report["error"])
    if frame.empty and not report["error"]:
        report["error"] = "no players parsed"
    return frame, report


def scrape_school_stats(client: PoliteClient, row: pd.Series, overrides: dict) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    code = str(row["trackman_code"]).strip()
    override = overrides.get(code.upper(), {})
    url = stats_url(row.get("baseball_link"), override=override.get("stats_url") or None)
    if not url:
        return pd.DataFrame(), pd.DataFrame(), "missing stats url"
    html = ""
    errors: list[str] = []
    candidates = [url] if override.get("stats_url") else stats_fallback_urls(row.get("baseball_link"), 2026)
    for index, candidate in enumerate(candidates):
        try:
            html = client.fetch(candidate, trackman_code=code, page="stats_2026" if index == 0 else f"stats_alt_{index}")
        except FetchError as err:
            errors.append(str(err))
            continue
        batting, pitching = parse_stats_html(html, code)
        if batting.empty or pitching.empty:
            embed = _wmt_stats_url(html)
            if embed:
                try:
                    embed_html = client.fetch(embed, trackman_code=code, page="stats_wmt")
                except FetchError as err:
                    errors.append(str(err))
                    embed_html = ""
                if embed_html:
                    embed_batting, embed_pitching = parse_stats_html(embed_html, code)
                    if batting.empty:
                        batting = embed_batting
                    if pitching.empty:
                        pitching = embed_pitching
        if not batting.empty or not pitching.empty:
            note = ""
            if batting.empty or pitching.empty:
                note = "partial stats tables"
            return batting, pitching, note
    if errors and not html:
        return pd.DataFrame(), pd.DataFrame(), errors[0]
    return pd.DataFrame(), pd.DataFrame(), "no batting or pitching table"


def _wmt_stats_url(html: str) -> str | None:
    """Return an embedded public WMT stats URL when the athletics page has one."""
    marker = "https://wmt.games/"
    start = html.find(marker)
    if start < 0:
        marker = "https:\\/\\/wmt.games\\/"
        start = html.find("wmt.games/")
        if start < 0:
            return None
        start = html.rfind("https", 0, start)
    end = start
    while end < len(html) and html[end] not in {'"', "'", " ", "<", ">"}:
        end += 1
    url = html[start:end].replace("\\/", "/")
    if "/stats/season/" not in url:
        return None
    return url


def write_outputs(players: pd.DataFrame, report: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    players.to_csv(out_dir / "players_info.csv", index=False)
    records = json.loads(players.where(pd.notna(players), None).to_json(orient="records"))
    (out_dir / "players_info.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    report.to_csv(out_dir / "scrape_report.csv", index=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scrape D1 baseball rosters and stats")
    parser.add_argument("--codes", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--deep", action="store_true", help="Reserved: bio-page fill is rate-limited and off unless implemented per school need")
    parser.add_argument("--stats", action="store_true")
    parser.add_argument("--detect", action="store_true", help="Only classify roster platforms")
    parser.add_argument("--match", action="store_true", help="Join scraped names to data/Master2026.csv")
    parser.add_argument("--download-headshots", action="store_true")
    parser.add_argument("--browser", action="store_true", help="Use Playwright only when HTTP finds no players")
    parser.add_argument("--out-dir", default=str(ROOT / "data"))
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--index", default=str(INDEX_CSV))
    args = parser.parse_args(argv)

    index = load_index(Path(args.index))
    schools = select_schools(index, codes=args.codes, limit=args.limit, all_schools=args.all or args.detect)
    if args.detect and not args.codes and args.limit is None:
        schools = index.reset_index(drop=True)
    overrides = load_overrides()
    client = PoliteClient(refresh=args.refresh)
    out_dir = Path(args.out_dir)

    if args.detect:
        rows = []
        for _, row in schools.iterrows():
            code = str(row["trackman_code"]).strip()
            override = overrides.get(code.upper(), {})
            url = roster_url(row.get("baseball_link"), override.get("roster_url") or None)
            platform = "unknown"
            error = ""
            if not url:
                error = "missing baseball_link"
            else:
                try:
                    html = client.fetch(url, trackman_code=code, page="roster")
                    platform = detect_platform(html, base_url=url, trackman_code=code)
                except FetchError as err:
                    error = str(err)
                    platform = "fetch_error"
            rows.append(
                {
                    "trackman_code": code,
                    "college_name": row.get("college_name"),
                    "baseball_link": row.get("baseball_link"),
                    "roster_url": url or "",
                    "platform": platform,
                    "error": error,
                }
            )
            print(f"{code}: {platform}" + (f" ({error})" if error else ""), flush=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        result = pd.DataFrame(rows)
        result.to_csv(out_dir / "school_platforms.csv", index=False)
        print(result["platform"].value_counts().to_string())
        unknown = result[result["platform"].isin(["unknown", "fetch_error", "js_rendered"])]
        if not unknown.empty:
            print("\nNeeds review:")
            print(unknown[["trackman_code", "college_name", "platform", "error"]].to_string(index=False))
        return 0

    player_frames = []
    reports = []
    batting_frames = []
    pitching_frames = []
    for _, row in schools.iterrows():
        code = str(row["trackman_code"]).strip()
        try:
            frame, report = scrape_school(client, row, overrides, use_browser=args.browser)
        except Exception as err:
            frame = pd.DataFrame(columns=PLAYER_COLUMNS)
            report = {
                "trackman_code": code,
                "college_name": row.get("college_name"),
                "status": "fail",
                "platform": "",
                "players": 0,
                "error": str(err),
            }
        if args.deep and not frame.empty:
            frame = fill_from_bios(client, frame, code)
            report["players"] = int(len(frame))
            for field in REPORT_FIELDS:
                report[f"pct_{field}"] = round(100.0 * filled_ratio(frame, field), 1)
        player_frames.append(frame)
        reports.append(report)
        print(f"{code}: {report.get('status')} players={report.get('players')} platform={report.get('platform')}", flush=True)
        if args.stats:
            batting, pitching, stats_error = scrape_school_stats(client, row, overrides)
            if not batting.empty:
                batting_frames.append(batting)
            if not pitching.empty:
                pitching_frames.append(pitching)
            if stats_error:
                print(f"  stats: {stats_error}", flush=True)

    players = pd.concat(player_frames, ignore_index=True) if player_frames else pd.DataFrame(columns=PLAYER_COLUMNS)
    report = pd.DataFrame(reports)
    write_outputs(players, report, out_dir)
    if args.stats:
        batting = pd.concat(batting_frames, ignore_index=True) if batting_frames else pd.DataFrame()
        pitching = pd.concat(pitching_frames, ignore_index=True) if pitching_frames else pd.DataFrame()
        batting.to_csv(out_dir / "stats_batting_2026.csv", index=False)
        pitching.to_csv(out_dir / "stats_pitching_2026.csv", index=False)
    if args.download_headshots:
        download_headshots(client, players, out_dir / "headshots")
    if args.match:
        write_match_report(players, out_dir)
    print(f"Wrote {len(players)} players and {len(report)} school reports to {out_dir}")
    return 0


def fill_from_bios(client: PoliteClient, frame: pd.DataFrame, trackman_code: str) -> pd.DataFrame:
    """Fetch bio pages for players missing height, weight, bats, class, or hometown."""
    from bs4 import BeautifulSoup
    from scraper.schema import height_to_inches, parse_bats_throws, parse_weight_lbs

    rows = []
    needed = ("height", "weight", "bats", "class", "hometown")
    for index, row in frame.iterrows():
        updated = row.to_dict()
        missing = [field for field in needed if pd.isna(updated.get(field)) or str(updated.get(field)).strip() in {"", "nan", "None"}]
        bio = updated.get("bio_url")
        if missing and isinstance(bio, str) and bio.startswith("http"):
            try:
                html = client.fetch(bio, trackman_code=trackman_code, page=f"bio_{index}")
            except FetchError:
                rows.append(updated)
                continue
            text = BeautifulSoup(html, "lxml").get_text("\n", strip=True)
            labels = {
                "height": ("height", "ht"),
                "weight": ("weight", "wt"),
                "class": ("class", "year", "academic year"),
                "hometown": ("hometown",),
                "bats": ("b/t", "bats/throws", "bats"),
            }
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            for i, line in enumerate(lines[:-1]):
                key = line.casefold().rstrip(":")
                nxt = lines[i + 1]
                for field, aliases in labels.items():
                    if field not in missing or key not in aliases:
                        continue
                    if field == "height" and height_to_inches(nxt):
                        updated["height"] = nxt
                        updated["height_in"] = height_to_inches(nxt)
                    elif field == "weight" and parse_weight_lbs(nxt):
                        updated["weight"] = parse_weight_lbs(nxt)
                    elif field == "bats":
                        bats, throws = parse_bats_throws(nxt)
                        if bats:
                            updated["bats"] = bats
                            updated["throws"] = throws
                    elif field in {"class", "hometown"} and nxt and len(nxt) < 80:
                        updated[field] = nxt
        rows.append(updated)
    return pd.DataFrame(rows)[PLAYER_COLUMNS]


def download_headshots(client: PoliteClient, players: pd.DataFrame, dest: Path) -> None:
    """Download headshot images that have a real URL. Missing URLs stay skipped."""
    dest.mkdir(parents=True, exist_ok=True)
    for _, row in players.iterrows():
        url = row.get("headshot_url")
        if url is None or (isinstance(url, float) and pd.isna(url)) or not str(url).startswith("http"):
            continue
        code = str(row.get("trackman_code") or "UNK")
        jersey = str(row.get("jersey") or "na")
        slug = "".join(ch if ch.isalnum() else "_" for ch in str(row.get("player") or "player"))[:40]
        suffix = Path(str(url).split("?")[0]).suffix or ".jpg"
        path = dest / f"{code}_{jersey}_{slug}{suffix}"
        if path.exists():
            continue
        try:
            client._respect_delay(str(url).split("/")[2])
            response = client.session.get(str(url), timeout=client.timeout)
            response.raise_for_status()
            path.write_bytes(response.content)
        except Exception as err:
            print(f"headshot failed {code} {row.get('player')}: {err}", flush=True)


def write_match_report(players: pd.DataFrame, out_dir: Path) -> None:
    """Match scraped players to Trackman names in the private Master2026 file."""
    master_path = ROOT / "data" / "Master2026.csv"
    if not master_path.exists() or players.empty:
        print("Match skipped: Master2026.csv or scraped players missing.")
        return
    master = pd.read_csv(master_path, usecols=["Pitcher", "PitcherTeam", "Batter", "BatterTeam"], dtype=str)
    pitchers = master[["Pitcher", "PitcherTeam"]].rename(columns={"Pitcher": "player", "PitcherTeam": "trackman_code"})
    batters = master[["Batter", "BatterTeam"]].rename(columns={"Batter": "player", "BatterTeam": "trackman_code"})
    trackman = pd.concat([pitchers, batters], ignore_index=True).dropna().drop_duplicates()
    matched, unmatched = match_players(players, trackman)
    matched.to_csv(out_dir / "players_matched.csv", index=False)
    unmatched.to_csv(out_dir / "players_unmatched.csv", index=False)
    print(f"Matched {len(matched)} scraped players; unmatched {len(unmatched)}")


if __name__ == "__main__":
    sys.exit(main())
