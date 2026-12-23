"""Chart helpers keep spray math, pitch codes, and season xwOBA start rules."""

import numpy as np

from build_player_charts import hit_result, pitch_code, season_xwoba_series, spray_xy


def test_pitch_and_hit_labels():
    assert pitch_code("Four-Seam") == "FF"
    assert pitch_code("Sinker") == "SI"
    assert pitch_code("Curveball") == "CU"
    assert hit_result("HomeRun") == "Home Run"
    assert hit_result("Out") is None


def test_spray_center_and_left_field():
    x, y = spray_xy(396, 0)
    assert abs(x) < 1e-6
    assert abs(y - 396) < 1e-6
    left_x, left_y = spray_xy(326, -45)
    assert left_x < 0
    assert left_y > 0


def test_season_xwoba_starts_after_five_pas():
    weights = np.array([0.0, 0.9, 0.0, 0.9, 0.0, 0.9, 1.4])
    points = season_xwoba_series(weights, start_after=5)
    assert [point[0] for point in points] == [6, 7]
    assert points[0][1] == round(float(weights[:6].mean()), 4)
    assert season_xwoba_series(weights[:5], start_after=5) == []
