"""Adapter tests against small fixtures extracted from real roster pages."""

from pathlib import Path

from scraper.adapters.pipeline import scrape_roster_html
from scraper.adapters.sidearm import scrape_sidearm_list
from scraper.adapters.tables import scrape_tables
from scraper.detect import detect_platform

FIXTURES = Path(__file__).parent / "fixtures"


def _read(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def test_table_adapter_sidearm_headers():
    html = _read("sidearm_table.html")
    frame = scrape_tables(html, base_url="https://example.com/roster", trackman_code="TEN_VOL")
    assert len(frame) >= 2
    assert frame.iloc[0]["player"]
    assert frame.iloc[0]["jersey"] is not None
    assert frame["height"].notna().any()


def test_sidearm_list_adapter():
    html = _read("sidearm_list.html")
    frame = scrape_sidearm_list(html, base_url="https://hawaiiathletics.com/sports/baseball/roster", trackman_code="HAW_WAR")
    assert len(frame) >= 1
    row = frame.iloc[0]
    assert row["player"]
    assert row["bats"] in {"R", "L", "S"}
    assert row["headshot_url"] and row["headshot_url"].startswith("http")
    assert "data:" not in str(row["headshot_url"])


def test_detect_list_fixture():
    assert detect_platform(_read("sidearm_list.html")) == "sidearm_list"
