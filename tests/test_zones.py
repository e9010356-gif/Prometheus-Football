"""Thirds and lanes, on positions whose zone can be read off a drawn pitch."""
import numpy as np
import pandas as pd
import pytest

from prometheus.pitch import GOAL_AREA_HALF_WIDTH, HALF_WIDTH, PENALTY_AREA_HALF_WIDTH
from prometheus.zones import LANE_EDGES, LANES, THIRD_EDGES, THIRDS, zone_shares, zones


def names(*places):
    found = zones(pd.DataFrame(places, columns=["x", "y"]))
    return [f"{third}, {lane}" for third, lane in found.itertuples(index=False)]


def test_places_everybody_knows():
    assert names((0, 0), (-41.5, 0), (41.5, 0)) == ["middle third, centre", "own third, centre", "last third, centre"]
    assert names((52, 33), (52, -33)) == ["last third, left wing", "last third, right wing"]      # the corner flags
    assert names((36, 15), (-36, -15)) == ["last third, left half-space", "own third, right half-space"]


def test_the_lanes_follow_the_painted_lines():
    just_in, just_out = 0.01, -0.01
    for edge, inner, outer in ((GOAL_AREA_HALF_WIDTH, "centre", "half-space"),
                               (PENALTY_AREA_HALF_WIDTH, "half-space", "wing")):
        for side, word in ((1, "left "), (-1, "right ")):
            found = zones(pd.DataFrame({"x": 0.0, "y": [side * (edge - just_in), side * (edge - just_out)]}))["lane"]
            assert found.tolist() == [inner if inner == "centre" else word + inner, word + outer]


def test_the_thirds_are_equally_long():
    assert np.diff(THIRD_EDGES).tolist() == [35, 35, 35]
    assert names((-17.6, 0), (-17.4, 0), (17.4, 0), (17.6, 0)) == [
        "own third, centre", "middle third, centre", "middle third, centre", "last third, centre"]
    assert LANE_EDGES[0] == -HALF_WIDTH and LANE_EDGES[-1] == HALF_WIDTH


def test_off_the_pitch_the_next_zone_counts_and_no_position_has_none():
    assert names((60, 40), (-60, -40)) == ["last third, left wing", "own third, right wing"]
    assert zones(pd.DataFrame({"x": [np.nan], "y": [np.nan]})).isna().all(axis=None)


def test_shares_look_like_the_pitch():
    places = pd.DataFrame({"x": [-40, -40, 0, 40, np.nan], "y": [30, 30, 0, -30, np.nan]}, index=[3, 5, 7, 9, 11])
    shares = zone_shares(places)
    assert shares.columns.tolist() == THIRDS and shares.index.tolist() == LANES[::-1]  # left wing on top
    assert shares.loc["left wing", "own third"] == 50 and shares.loc["centre", "middle third"] == 25
    assert shares.loc["right wing", "last third"] == 25
    assert shares.to_numpy().sum() == pytest.approx(100)


def test_no_ball_no_shares():
    assert zone_shares(pd.DataFrame({"x": [], "y": []}, dtype=float)).isna().all(axis=None)
