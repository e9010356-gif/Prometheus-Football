"""The common data format: broken tables are refused, the direction of play is right."""
import numpy as np
import pytest

from prometheus.metrica_adapter import GOALKEEPERS
from prometheus.schema import BALL, attack_direction, normalize_direction, validate


def test_a_good_match_passes(tiny_match):
    assert validate(tiny_match)


def test_a_visible_player_without_a_position_is_refused(tiny_match):
    tiny_match.loc[3, "x"] = np.nan
    with pytest.raises(ValueError, match="no x or y"):
        validate(tiny_match)


def test_the_same_player_twice_in_a_frame_is_refused(tiny_match):
    tiny_match.loc[2, "player_id"] = tiny_match.loc[1, "player_id"]
    with pytest.raises(ValueError, match="twice"):
        validate(tiny_match)


def test_a_missing_column_is_refused(tiny_match):
    with pytest.raises(ValueError, match="columns"):
        validate(tiny_match.drop(columns="confidence"))


def test_confidence_must_be_between_0_and_1(tiny_match):
    tiny_match.loc[0, "confidence"] = 1.5
    with pytest.raises(ValueError, match="confidence"):
        validate(tiny_match)


def test_attack_direction_changes_at_half_time(tiny_match):
    assert attack_direction(tiny_match, GOALKEEPERS["home"]) == {1: 1, 2: -1}
    assert attack_direction(tiny_match, GOALKEEPERS["away"]) == {1: -1, 2: 1}


def test_after_normalizing_both_halves_show_the_same_picture(tiny_match):
    view = normalize_direction(tiny_match, GOALKEEPERS["home"])
    first = view[view["period"] == 1].set_index("player_id")[["x", "y"]]
    second = view[view["period"] == 2].set_index("player_id")[["x", "y"]]
    # A mirror of x alone would swap the left and the right flank: y would not match.
    assert np.allclose(first, second)
    assert attack_direction(view, GOALKEEPERS["home"]) == {1: 1, 2: 1}


def test_a_missing_ball_stays_missing(tiny_match):
    ball = tiny_match["team"] == BALL
    tiny_match.loc[ball, ["x", "y"]] = np.nan
    tiny_match.loc[ball, "is_visible"] = False
    view = normalize_direction(tiny_match, GOALKEEPERS["home"])
    assert view.loc[ball, ["x", "y"]].isna().all().all()


def test_no_direction_without_the_goalkeeper(tiny_match):
    second_half_keeper = (tiny_match["period"] == 2) & (tiny_match["player_id"] == GOALKEEPERS["home"])
    with pytest.raises(ValueError, match="no visible position"):
        normalize_direction(tiny_match[~second_half_keeper], GOALKEEPERS["home"])
