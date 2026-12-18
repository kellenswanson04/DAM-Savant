"""Scrape college baseball roster pages for player jersey numbers (HTML tables)."""

from __future__ import annotations

import json
import re
from io import StringIO

import pandas as pd
import requests

NUM_COL_CANDIDATES = (
    "#",
    "no.",
    "no",
    "num.",
    "num",
    "jersey",
    "number",
    "# jersey number",
    "jersey number",
)
NAME_COL_CANDIDATES = ("name", "full name", "fullname", "player", "athlete")
_ROSTER_LINK_SKIP = frozenset({"full bio", "bio", "stats", "media"})


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        flat = []
        for col in df.columns:
            joined = " ".join(str(part).strip() for part in col if str(part).strip())
            flat.append(joined.strip())
        out = df.copy()
        out.columns = flat
        return out
    return df


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def _extract_name(value: str) -> str:
    s = str(value).strip()
    m = re.match(r"^\[([^\]]+)\]\([^)]*\)\s*$", s)
    if m:
        return m.group(1).strip()
    return s


def _pick_col(norm_cols: dict[str, str], *candidates: str) -> str | None:
    for cand in candidates:
        if cand in norm_cols:
            return norm_cols[cand]
    for ncol, orig in norm_cols.items():
        for cand in candidates:
            if ncol == cand:
                return orig
            if ncol.startswith(cand + " ") or ncol.endswith(" " + cand):
                return orig
            if cand in ("#", "no", "no.", "jersey") and ncol.startswith(cand):
                return orig
    return None


def _normalize_jersey_token(value) -> str | None:
    """Parse jersey cell text (handles ``1``, ``1.0``, ``#12``, etc.)."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    s = str(value).strip()
    if not s or s.lower() in ("nan", "none", "-", "--"):
        return None
    if s.endswith(".0") and s[:-2].isdigit():
        s = s[:-2]
    m = re.match(r"^#?(\d{1,3})$", s)
    if m:
        return m.group(1).lstrip("0") or "0"
    try:
        f = float(s)
        if not pd.notna(f) or f in (float("inf"), float("-inf")):
            return None
        n = int(f)
    except (ValueError, OverflowError):
        return None
    if 0 <= n <= 999:
        return str(n) if n != 0 else "0"
    return None


def _column_has_jerseys(series: pd.Series) -> bool:
    return any(_normalize_jersey_token(v) is not None for v in series)


def _column_has_names(series: pd.Series) -> bool:
    return series.astype(str).str.contains(r"[A-Za-z]", na=False).any()


def _roster_table_score(df: pd.DataFrame, num_col: str, name_col: str) -> int:
    """Count rows that look like player + jersey (pick best table when several match)."""
    names = df[name_col].map(_extract_name).astype(str).str.strip()
    jerseys = df[num_col].map(_normalize_jersey_token)
    valid = jerseys.notna() & names.str.contains(r"[A-Za-z]", na=False) & names.ne("")
    return int(valid.sum())


def _find_roster_table(tables: list[pd.DataFrame]) -> pd.DataFrame:
    best: pd.DataFrame | None = None
    best_score = 0
    for raw in tables:
        df = _flatten_columns(raw).copy()
        norm_cols = {_norm(c): c for c in df.columns}
        num_col = _pick_col(norm_cols, *NUM_COL_CANDIDATES)
        name_col = _pick_col(norm_cols, *NAME_COL_CANDIDATES)
        if not num_col or not name_col:
            continue
        if not _column_has_jerseys(df[num_col]) or not _column_has_names(df[name_col]):
            continue
        score = _roster_table_score(df, num_col, name_col)
        if score > best_score:
            best_score = score
            best = df
    if best is not None and best_score > 0:
        return best
    raise ValueError(
        "Could not find a roster table with jersey/number and name/full-name columns."
    )


def _fetch_roster_html(url: str, *, timeout: int = 30, retries: int = 3) -> str:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        ),
    }
    last_err: BaseException | None = None
    for attempt in range(retries):
        try:
            response = requests.get(url, timeout=timeout, headers=headers)
            response.raise_for_status()
            return response.text
        except requests.exceptions.SSLError:
            import urllib3

            urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
            response = requests.get(url, timeout=timeout, headers=headers, verify=False)
            response.raise_for_status()
            return response.text
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as err:
            last_err = err
            if attempt < retries - 1:
                continue
            raise
    if last_err is not None:
        raise last_err
    raise RuntimeError(f"Failed to fetch roster page: {url}")


def _read_html_tables(html: str) -> list[pd.DataFrame]:
    errors: list[str] = []
    for flavor in (None, "lxml", "html5lib", "bs4"):
        try:
            if flavor is None:
                tables = pd.read_html(StringIO(html))
            else:
                tables = pd.read_html(StringIO(html), flavor=flavor)
            if tables:
                return tables
        except ImportError as err:
            errors.append(f"{flavor or 'default'}: {err}")
        except ValueError as err:
            errors.append(f"{flavor or 'default'}: {err}")
    raise ValueError("No HTML tables found on page. " + "; ".join(errors[-3:]))


def _finalize_jersey_frame(out: pd.DataFrame) -> pd.DataFrame:
    out = out.copy()
    out["player"] = out["player"].map(_extract_name)
    out["jersey"] = out["jersey"].map(_normalize_jersey_token)
    out = out[out["jersey"].notna()]
    out = out[out["player"].astype(str).str.strip().ne("")]
    out = out[out["player"].astype(str).str.contains(r"[A-Za-z]", na=False)]
    return out.drop_duplicates(subset=["player"], keep="first").reset_index(drop=True)[
        ["player", "jersey"]
    ]


def _extract_inferred_roster_table(tables: list[pd.DataFrame]) -> pd.DataFrame | None:
    """Tables with missing headers (e.g. Davidson ``-``, ``-.1``) — infer # and name columns."""
    best: tuple[pd.DataFrame, str, str] | None = None
    best_score = 0
    for raw in tables:
        df = _flatten_columns(raw).copy()
        if len(df) < 5 or len(df.columns) < 2:
            continue
        ncols = min(len(df.columns), 8)
        for num_idx in range(min(3, ncols)):
            for name_idx in range(ncols):
                if name_idx == num_idx:
                    continue
                num_col = df.columns[num_idx]
                name_col = df.columns[name_idx]
                if not _column_has_jerseys(df[num_col]) or not _column_has_names(df[name_col]):
                    continue
                score = _roster_table_score(df, num_col, name_col)
                if score > best_score:
                    best_score = score
                    best = (df, num_col, name_col)
    if best is None or best_score < 5:
        return None
    df, num_col, name_col = best
    out = df[[num_col, name_col]].copy()
    out.columns = ["jersey", "player"]
    return _finalize_jersey_frame(out)


def _extract_from_tables(tables: list[pd.DataFrame]) -> pd.DataFrame | None:
    try:
        roster = _find_roster_table(tables)
        cols = {_norm(c): c for c in roster.columns}
        num_col = _pick_col(cols, *NUM_COL_CANDIDATES)
        name_col = _pick_col(cols, *NAME_COL_CANDIDATES)
        if num_col and name_col:
            out = roster[[num_col, name_col]].copy()
            out.columns = ["jersey", "player"]
            return _finalize_jersey_frame(out)
    except ValueError:
        pass
    return _extract_inferred_roster_table(tables)


def _player_name_from_roster_link(item) -> str:
    for anchor in item.select("a[href*='/roster/']"):
        text = anchor.get_text(strip=True)
        if not text or text.casefold() in _ROSTER_LINK_SKIP:
            continue
        return _extract_name(text)
    toggle = item.select_one("button[class*='roster-player-toggle']")
    if toggle is not None:
        m = re.search(r"\bFor\s+(.+)$", toggle.get_text(strip=True), re.I)
        if m:
            return _extract_name(m.group(1).strip())
    return ""


def _scrape_sidearm_roster_list(html: str) -> pd.DataFrame | None:
    """Sidearm card layouts (``roster-list-item``, ``roster-card-item``, etc.)."""
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        return None

    soup = BeautifulSoup(html, "html.parser")
    items = soup.select(".roster-list-item, .roster-card-item, .roster-card")
    if not items:
        return None

    rows: list[dict[str, str]] = []
    for item in items:
        jersey_el = item.select_one(
            "[class*='__jersey-number'], [class*='__number']"
        )
        jersey = _normalize_jersey_token(
            jersey_el.get_text(strip=True) if jersey_el is not None else None
        )
        name_el = (
            item.select_one("[class*='__title-link']")
            or item.select_one("[class*='__title']")
        )
        name = name_el.get_text(strip=True) if name_el is not None else ""
        name = _extract_name(name) or _player_name_from_roster_link(item)
        if jersey and name:
            rows.append({"player": name, "jersey": jersey})
    if not rows:
        return None
    return pd.DataFrame(rows).drop_duplicates(subset=["player"], keep="first").reset_index(
        drop=True
    )


def _scrape_sidearm_list_players(html: str) -> pd.DataFrame | None:
    """``li.sidearm-roster-player`` list template (UIW, TAMUCC, etc.)."""
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        return None

    soup = BeautifulSoup(html, "html.parser")
    items = soup.select("li.sidearm-roster-player")
    if not items:
        return None

    rows: list[dict[str, str]] = []
    for item in items:
        jersey_el = item.select_one(".sidearm-roster-player-jersey-number")
        jersey = _normalize_jersey_token(
            jersey_el.get_text(strip=True) if jersey_el is not None else None
        )
        name = _player_name_from_roster_link(item)
        if jersey and name:
            rows.append({"player": name, "jersey": jersey})
    if not rows:
        return None
    return pd.DataFrame(rows).drop_duplicates(subset=["player"], keep="first").reset_index(
        drop=True
    )


def _extract_json_array(html: str, key: str) -> list | None:
    marker = f'"{key}"'
    pos = html.find(marker)
    if pos < 0:
        return None
    bracket = html.find("[", pos)
    if bracket < 0:
        return None
    depth = 0
    end = bracket
    for i in range(bracket, len(html)):
        ch = html[i]
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    else:
        return None
    try:
        data = json.loads(html[bracket:end])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, list) else None


def _scrape_embedded_players_json(html: str) -> pd.DataFrame | None:
    """Embedded ``\"players\"`` JSON (George Mason, Bradley, some Sidearm SPAs)."""
    for key in ("players", "roster"):
        arr = _extract_json_array(html, key)
        if not arr:
            continue
        rows: list[dict[str, str]] = []
        for entry in arr:
            if not isinstance(entry, dict):
                continue
            first = str(
                entry.get("first_name") or entry.get("firstName") or ""
            ).strip()
            last = str(entry.get("last_name") or entry.get("lastName") or "").strip()
            if not first and not last:
                title = str(entry.get("roster_display_title") or "").strip()
                if title:
                    rows.append(
                        {
                            "player": title,
                            "jersey": entry.get("jersey_number")
                            or entry.get("jerseyNumber")
                            or "",
                        }
                    )
                continue
            name = f"{first} {last}".strip()
            jersey = entry.get("jersey_number") or entry.get("jerseyNumber") or ""
            rows.append({"player": name, "jersey": jersey})
        if not rows:
            continue
        return _finalize_jersey_frame(pd.DataFrame(rows))
    return None


def _collect_roster_candidates(html: str) -> list[pd.DataFrame]:
    candidates: list[pd.DataFrame] = []
    try:
        table_df = _extract_from_tables(_read_html_tables(html))
        if table_df is not None and not table_df.empty:
            candidates.append(table_df)
    except (ValueError, OverflowError):
        pass

    for scraper in (
        _scrape_sidearm_roster_list,
        _scrape_sidearm_list_players,
        _scrape_embedded_players_json,
    ):
        try:
            df = scraper(html)
        except (ValueError, OverflowError):
            continue
        if df is not None and not df.empty:
            candidates.append(df)
    return candidates


def scrape_jerseys(url: str, *, timeout: int = 30) -> pd.DataFrame:
    """Return a DataFrame with columns ``player``, ``jersey``."""
    html = _fetch_roster_html(url, timeout=timeout)
    candidates = _collect_roster_candidates(html)
    if not candidates:
        raise ValueError(
            "No roster data found (HTML tables, Sidearm cards/list, or embedded JSON)."
        )
    return max(candidates, key=len)


def scrape_jerseys_dict(url: str, *, timeout: int = 30) -> dict[str, str]:
    """Map roster display name -> jersey string."""
    df = scrape_jerseys(url, timeout=timeout)
    return {str(row["player"]).strip(): str(row["jersey"]).strip() for _, row in df.iterrows()}


def roster_url_from_baseball_link(link: str) -> str | None:
    """Build ``https://host/.../roster`` from index ``baseball_link`` values."""
    s = str(link or "").strip()
    if not s or s.lower() in ("nan", "none"):
        return None
    if not re.match(r"^https?://", s, re.I):
        s = "https://" + s.lstrip("/")
    s = s.rstrip("/")
    if not s.lower().endswith("/roster"):
        s = f"{s}/roster"
    return s


def probe_index_roster_links(
    index_csv: str,
    *,
    limit: int | None = None,
    trackman_codes: list[str] | None = None,
    timeout: int = 30,
) -> pd.DataFrame:
    """Try scraping each ``baseball_link`` in the team index; report success/failure."""
    df = pd.read_csv(index_csv, dtype=str)
    rows: list[dict] = []
    if trackman_codes:
        codes = {c.strip().upper() for c in trackman_codes}
        subset = df[df["trackman_code"].str.upper().isin(codes)]
    elif limit:
        subset = df.head(limit)
    else:
        subset = df
    for _, row in subset.iterrows():
        college = str(row.get("college_name", "")).strip()
        code = str(row.get("trackman_code", "")).strip()
        url = roster_url_from_baseball_link(str(row.get("baseball_link", "")))
        if not url:
            rows.append(
                {
                    "college_name": college,
                    "trackman_code": code,
                    "url": "",
                    "status": "no_link",
                    "players": 0,
                    "error": "",
                }
            )
            continue
        try:
            mapping = scrape_jerseys_dict(url, timeout=timeout)
            rows.append(
                {
                    "college_name": college,
                    "trackman_code": code,
                    "url": url,
                    "status": "ok",
                    "players": len(mapping),
                    "error": "",
                }
            )
        except Exception as err:
            rows.append(
                {
                    "college_name": college,
                    "trackman_code": code,
                    "url": url,
                    "status": "fail",
                    "players": 0,
                    "error": str(err),
                }
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Scrape roster jersey numbers.")
    parser.add_argument("--url", help="Single roster page URL")
    parser.add_argument(
        "--probe-index",
        metavar="CSV",
        help="Test all baseball_link values in trackman_d1_cube_index.csv",
    )
    parser.add_argument("--limit", type=int, help="Max rows when using --probe-index")
    parser.add_argument(
        "--codes",
        nargs="+",
        metavar="CODE",
        help="Only probe these trackman_code values (e.g. OLD_MON DAV_WIL)",
    )
    parser.add_argument("--out", help="Write probe results to CSV")
    parser.add_argument(
        "--failures-only",
        action="store_true",
        help="When probing, print only failed schools",
    )
    args = parser.parse_args()

    if args.probe_index:
        result = probe_index_roster_links(
            args.probe_index,
            limit=args.limit,
            trackman_codes=args.codes,
        )
        if args.out:
            result.to_csv(args.out, index=False)
            print(f"Wrote {len(result)} rows to {args.out}")
        view = result[result["status"] != "ok"] if args.failures_only else result
        if not view.empty:
            print(view.to_string(index=False))
        ok = (result["status"] == "ok").sum()
        fail = (result["status"] == "fail").sum()
        skip = (result["status"] == "no_link").sum()
        print(f"\nSummary: ok={ok}, fail={fail}, no_link={skip}")
    elif args.url:
        df = scrape_jerseys(args.url)
        print(df.to_string(index=False))
    else:
        parser.error("Provide --url or --probe-index")
