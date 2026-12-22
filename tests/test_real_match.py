"""The real match (Metrica Sample_Game_1). Skipped when the files are not in data/raw.

The numbers were checked one by one on the days they were first computed. If
one of them changes, the code has changed its answer.
"""
import numpy as np
import pandas as pd
import pytest

from prometheus.metrica_adapter import AWAY_PATH, GOALKEEPERS, HOME_PATH, load_tracking
from prometheus.schema import BALL, validate
from prometheus.time_windows import MIN_COVERAGE, WINDOWS, LiveWindow, frames_in, noise_floor, window_means


def first_minute(table):
    return table[(table["period"] == 1) & (table["timestamp"] <= 60)]


def test_the_whole_match_is_loaded(real_match):
    assert validate(real_match)
    assert len(real_match) == 3_335_144
    assert (real_match["team"] != BALL).sum() == 3_190_138  # every player position in the two files


def test_team_shape_in_the_first_minute(real_tables):
    shape = first_minute(real_tables["home"])
    assert len(shape) == 1500
    assert shape["depth"].iloc[0] == pytest.approx(25.53, abs=0.005)
    assert shape["width"].iloc[0] == pytest.approx(34.96, abs=0.005)
    assert shape["depth"].agg(["mean", "min", "max"]).tolist() == pytest.approx([30.86, 18.79, 53.57], abs=0.005)
    assert shape["width"].agg(["mean", "min", "max"]).tolist() == pytest.approx([33.57, 24.51, 39.19], abs=0.005)


def test_back_line_per_half(real_tables):
    columns = ["line_height", "line_opp_gap"]
    home = real_tables["home"].groupby("period")[columns].mean()
    away = real_tables["away"].groupby("period")[columns].mean()
    assert home.to_numpy().ravel().tolist() == pytest.approx([42.30, 17.82, 36.45, 16.84], abs=0.006)
    assert away.to_numpy().ravel().tolist() == pytest.approx([34.63, 16.98, 40.80, 17.01], abs=0.006)


@pytest.mark.parametrize("team, path", [("home", HOME_PATH), ("away", AWAY_PATH)])
def test_goalkeeper_metrics_match_the_first_version_in_every_frame(real_tables, team, path):
    # first_days/metrics.py measures the same things in another way (wide table, one half at a time).
    from metrics import get_outfield_players, goalkeeper_distance, last_defender_gap, own_goal_x
    goalkeeper, wide = GOALKEEPERS[team], load_tracking(path)
    halves = []
    for period in (1, 2):
        half = wide[wide["Period"] == period]
        goal_x = own_goal_x(wide, goalkeeper, period)
        old = last_defender_gap(half, goalkeeper, get_outfield_players(wide, goalkeeper), goal_x)
        old["gk_goal_distance"] = goalkeeper_distance(half, goalkeeper, goal_x)
        halves.append(old.set_index(half["Frame"].to_numpy()))
    old = pd.concat(halves).rename(columns={"line_depth": "last_defender_depth", "gap": "gk_gap"})
    new = real_tables[team]
    columns = ["gk_goal_distance", "gk_depth", "last_defender_depth", "gk_gap"]
    assert np.allclose(new[columns], old[columns], rtol=0, atol=1e-9)
    assert (new["last_defender"] == old["last_defender"]).all()


@pytest.mark.parametrize("minutes", WINDOWS)
def test_a_live_match_gives_the_same_averages(real_tables, minutes):
    home = real_tables["home"]
    live = []
    for _, half in home.groupby("period"):
        window = LiveWindow(minutes, round(MIN_COVERAGE * frames_in(home, minutes)))
        live += [window.add(t, value) for t, value in zip(half["timestamp"], half["line_height"])]
    recorded = window_means(home, ["line_height"], minutes)["line_height"]
    assert np.allclose(live, recorded, rtol=0, atol=1e-9, equal_nan=True)


def test_noise_floor_of_the_back_line(real_tables):
    floor = noise_floor(real_tables["home"], ["line_height", "line_opp_gap"], 5)
    assert floor.tolist() == pytest.approx([15.4, 3.4], abs=0.05)
