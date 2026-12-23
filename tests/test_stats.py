"""Stats table classification."""

import pandas as pd

from scraper.stats import classify_stats_table, normalize_stats_table


def test_classify_and_drop_totals():
    batting = pd.DataFrame(
        {
            "Player": ["Ramirez, Chris", "Totals", "Opponents"],
            "G": [10, 10, 10],
            "AB": [40, 300, 280],
            "H": [12, 80, 70],
            "RBI": [8, 40, 35],
            "AVG": [0.300, 0.267, 0.250],
        }
    )
    assert classify_stats_table(batting) == "batting"
    out = normalize_stats_table(batting, "batting", "TEN_VOL")
    assert list(out["player"]) == ["Ramirez, Chris"]
    assert out.iloc[0]["AB"] == "40" or out.iloc[0]["AB"] == 40

    pitching = pd.DataFrame({"Player": ["Appenzeller, Cam"], "IP": ["20.1"], "ER": [5], "SO": [22], "ERA": [2.25]})
    assert classify_stats_table(pitching) == "pitching"
    combined = pd.DataFrame({"Player": ["Ramirez, Chris"], "GP-GS": ["50-48"], "AB": [180], "H": [60], "RBI": [40], "SB-ATT": ["8-10"], "AVG": [0.333]})
    out = normalize_stats_table(combined, "batting", "TEN_VOL")
    assert out.iloc[0]["G"] == "50"
    assert out.iloc[0]["SB"] == "8"
