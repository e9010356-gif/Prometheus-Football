"""The common data formats: broken tables are refused, the direction of play is right."""
import numpy as np
import pandas as pd
import pytest

from prometheus.schema import (BALL, EVENT_COLUMNS, attack_direction, normalize_direction, turn, validate,
                               validate_events)


def test_a_good_match_passes(tiny_match):
    assert validate(tiny_match)


def test_a_visible_player_without_a_position_is_refused(tiny_match):
    tiny_match.loc[3, "x"] = np.nan
    with pytest.raises(ValueError, match="no x or y"):
        validate(tiny_match)


@pytest.mark.parametrize("other", [2, 15])  # side by side in the table, or far apart
def test_the_same_player_twice_in_a_frame_is_refused(tiny_match, other):
    tiny_match.loc[other, "player_id"] = tiny_match.loc[1, "player_id"]
    with pytest.raises(ValueError, match="twice"):
        validate(tiny_match)


def test_rows_that_are_not_in_time_order_are_refused(tiny_match):
    within_a_frame = tiny_match.sort_values("player_id").sort_values("frame", kind="stable")  # that does not matter
    assert validate(within_a_frame)
    with pytest.raises(ValueError, match="time order"):
        validate(tiny_match.sort_values("player_id", ignore_index=True))


def test_a_missing_column_is_refused(tiny_match):
    with pytest.raises(ValueError, match="columns"):
        validate(tiny_match.drop(columns="confidence"))


def test_confidence_must_be_between_0_and_1(tiny_match):
    tiny_match.loc[0, "confidence"] = 1.5
    with pytest.raises(ValueError, match="confidence"):
        validate(tiny_match)


def test_attack_direction_changes_at_half_time(tiny_match):
    assert attack_direction(tiny_match, "home") == {1: 1, 2: -1}
    assert attack_direction(tiny_match, "away") == {1: -1, 2: 1}


def test_after_normalizing_both_halves_show_the_same_picture(tiny_match):
    view = normalize_direction(tiny_match, "home")
    first = view[view["period"] == 1].set_index("player_id")[["x", "y"]]
    second = view[view["period"] == 2].set_index("player_id")[["x", "y"]]
    # A mirror of x alone would swap the left and the right flank: y would not match.
    assert np.allclose(first, second)
    assert attack_direction(view, "home") == {1: 1, 2: 1}


def test_a_missing_ball_stays_missing(tiny_match):
    ball = tiny_match["team"] == BALL
    tiny_match.loc[ball, ["x", "y"]] = np.nan
    tiny_match.loc[ball, "is_visible"] = False
    view = normalize_direction(tiny_match, "home")
    assert view.loc[ball, ["x", "y"]].isna().all().all()


def test_no_direction_without_the_goalkeeper(tiny_match):
    second_half_keeper = (tiny_match["period"] == 2) & (tiny_match["player_id"] == "home_keeper")
    with pytest.raises(ValueError, match=r"no visible home goalkeeper in period\(s\) \[2\]"):
        normalize_direction(tiny_match[~second_half_keeper], "home")
    assert attack_direction(tiny_match[~second_half_keeper], "home") == {1: 1}  # the other half is still known


def test_a_guessed_place_of_the_goalkeeper_does_not_turn_the_team(tiny_match):
    later = tiny_match[tiny_match["period"] == 1].assign(frame=3, timestamp=0.08)  # one more moment, he is not seen
    later.loc[later["player_id"] == "home_keeper", ["x", "confidence", "is_visible"]] = [52.0, 0.1, False]
    match = pd.concat([tiny_match, later], ignore_index=True)
    assert validate(match)
    assert attack_direction(match, "home") == {1: 1, 2: -1}


def test_every_row_says_whether_it_is_a_goalkeeper(tiny_match):
    unknown = tiny_match.astype({"is_goalkeeper": object})
    unknown.loc[4, "is_goalkeeper"] = None
    with pytest.raises(ValueError, match="True or False"):
        validate(unknown)
    tiny_match.loc[tiny_match["team"] == BALL, "is_goalkeeper"] = True
    with pytest.raises(ValueError, match="ball is no goalkeeper"):
        validate(tiny_match)


@pytest.fixture
def two_events():
    """A pass, and the same pass played again in the second half (after changing sides)."""
    return pd.DataFrame([
        [1, "pass", "complete", "home", "Player5", "Player8", 25, 1.0, 10.0, 5.0, 50, 2.0, 30.0, -5.0],
        [2, "pass", "complete", "home", "Player5", "Player8", 125, 1.0, -10.0, -5.0, 150, 2.0, -30.0, 5.0],
    ], columns=EVENT_COLUMNS)


def test_events_turn_with_the_positions(two_events, tiny_match):
    assert validate_events(two_events)
    view = turn(two_events, attack_direction(tiny_match, "home"))
    places = view[["start_x", "start_y", "end_x", "end_y"]].to_numpy()
    assert places.tolist() == [[10, 5, 30, -5], [10, 5, 30, -5]]
    assert two_events["start_x"].tolist() == [10, -10]  # the original table is not touched


@pytest.mark.parametrize("column, value, message", [
    ("type", "dribble", "unknown event"),
    ("outcome", "saved", "unknown event"),     # a shot can be saved, a pass cannot
    ("end_frame", 24, "ends before it starts"),
    ("start_y", np.nan, "no start position"),
    ("end_x", np.nan, "half a position"),
    ("period", 3, "time order"),               # the first event after the second one
])
def test_broken_events_are_refused(two_events, column, value, message):
    two_events.loc[0, column] = value
    with pytest.raises(ValueError, match=message):
        validate_events(two_events)


def test_the_end_of_a_pass_may_be_unknown(two_events):
    two_events[["end_x", "end_y"]] = np.nan  # DFL does not tell it
    assert validate_events(two_events)


def test_events_with_a_missing_column_are_refused(two_events):
    with pytest.raises(ValueError, match="columns"):
        validate_events(two_events.drop(columns="receiver_id"))
