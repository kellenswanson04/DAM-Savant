"""Player-card join keeps missing stats null and matches normalized names."""

from pathlib import Path

import pandas as pd

from build_player_cards import build_cards


def test_build_cards_joins_last_first_stats(tmp_path: Path):
    players = tmp_path / "players.csv"
    batting = tmp_path / "batting.csv"
    pitching = tmp_path / "pitching.csv"
    pd.DataFrame(
        [
            {
                "trackman_code": "TEN_VOL",
                "player": "Garrett Wright",
                "jersey": "12",
                "position": "OF",
                "height": "6-1",
                "weight": "190",
                "bats": "R",
                "throws": "R",
                "class": "Jr.",
                "hometown": "Knoxville, Tenn.",
                "headshot_url": "https://example.com/wright.jpg",
                "bio_url": "https://example.com/wright",
            }
        ]
    ).to_csv(players, index=False)
    pd.DataFrame(
        [
            {
                "trackman_code": "TEN_VOL",
                "player": "Wright, Garrett",
                "player_norm": "garrett wright",
                "G": "49",
                "AB": "187",
                "R": "41",
                "H": "65",
                "2B": "17",
                "3B": "1",
                "HR": "9",
                "RBI": "30",
                "BB": "13",
                "SO": "37",
                "SB": "3",
                "AVG": "0.348",
            }
        ]
    ).to_csv(batting, index=False)
    pd.DataFrame(columns=["trackman_code", "player", "player_norm"]).to_csv(pitching, index=False)

    cards = build_cards(players, batting, pitching, index_csv=tmp_path / "missing.csv")
    assert len(cards) == 1
    card = cards[0]
    assert card["batting"]["AVG"] == "0.348"
    assert card["pitching"] is None
    assert card["headshot_url"] == "https://example.com/wright.jpg"
    assert card["role"] == "hitter"
