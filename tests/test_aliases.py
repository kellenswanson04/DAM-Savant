"""Header alias mapping tests."""

from scraper.aliases import map_columns, map_header


def test_common_roster_headers():
    assert map_header("Ht.") == "height"
    assert map_header("Wt.") == "weight"
    assert map_header("B/T") == "bats_throws"
    assert map_header("Cl.") == "class"
    assert map_header("Yr.") == "class"
    assert map_header("Pos.") == "position"
    assert map_header("#") == "jersey"
    assert map_header("Hometown / High School") == "hometown"
    assert map_header("Name") == "player"


def test_map_columns_keeps_original_labels():
    mapped = map_columns(["#", "Name", "Pos.", "Ht.", "B/T"])
    assert mapped["jersey"] == "#"
    assert mapped["player"] == "Name"
    assert mapped["height"] == "Ht."
