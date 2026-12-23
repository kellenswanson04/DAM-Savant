"""Normalization helpers."""

from scraper.schema import height_to_inches, normalize_person_name, parse_bats_throws, parse_weight_lbs


def test_bats_throws():
    assert parse_bats_throws("R/R") == ("R", "R")
    assert parse_bats_throws("L/R") == ("L", "R")
    assert parse_bats_throws("S/R") == ("S", "R")
    assert parse_bats_throws("") == (None, None)


def test_height_and_weight():
    assert height_to_inches("6-2") == 74
    assert height_to_inches("5'10\"") == 70
    assert parse_weight_lbs("170 lbs") == 170
    assert parse_weight_lbs("") is None


def test_name_normalization():
    assert normalize_person_name("Ramirez, Chris Jr.") == "chris ramirez"
    assert normalize_person_name("José Núñez") == "jose nunez"
