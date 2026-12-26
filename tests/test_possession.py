"""Who has the ball? Small scenes on a straight line, one for every part of the rule.

Four players stand still, the ball moves between them (x in meters, y = 0):

    home_1 at 0        away_1 at 15        home_2 at 30        away_2 at 45

A scene is written as the place of the ball in every frame, 25 frames per second.
"""
import numpy as np
import pandas as pd
import pytest

from prometheus.possession import nearest_distance, team_in_possession
from prometheus.schema import BALL, COLUMNS, validate

PLAYERS = [("home", "home_1", 0.0), ("away", "away_1", 15.0), ("home", "home_2", 30.0), ("away", "away_2", 45.0)]
HIDDEN = np.nan  # the ball is not in view


def scene(ball_x, players=PLAYERS, fps=25, period=1, first_frame=1):
    """A match in the common data format: the players stand still, the ball is at ball_x[0], ball_x[1], ..."""
    rows = []
    for i, x in enumerate(ball_x):
        now = (period, first_frame + i, (i + 1) / fps)
        rows += [(*now, team, player, False, player_x, 0.0, 1.0, True) for team, player, player_x in players]
        seen = not np.isnan(x)
        rows.append((*now, BALL, BALL, False, x, 0.0 if seen else np.nan, float(seen), seen))
    return pd.DataFrame(rows, columns=COLUMNS)


def answers(ball_x, rule={}, **how):
    """The answer in every frame as one letter: h = home, a = away, - = no answer."""
    match = scene(ball_x, **how)
    assert validate(match)
    return "".join(team_in_possession(match, **rule).map({"home": "h", "away": "a"}).fillna("-"))


def flight(start, end, frames):
    """The ball on its way from one place to another, without the first and the last frame."""
    return list(np.linspace(start, end, frames + 2)[1:-1])


def test_distance_to_the_nearest_player_of_each_team():
    match = scene([4.0, 28.0, HIDDEN])
    assert nearest_distance(match, "home").tolist()[:2] == pytest.approx([4, 2])
    assert nearest_distance(match, "away").tolist()[:2] == pytest.approx([11, 13])
    assert np.isnan(nearest_distance(match, "home").iloc[2])  # no ball, no distance


def test_a_pass_belongs_to_the_team_until_it_arrives():
    # 0.5 s at home_1, 1 s through the air past away_1, 0.5 s at home_2: home all the time
    assert answers([0] * 12 + flight(0, 30, 25) + [30] * 12) == "h" * 49


def test_a_lost_ball_changes_the_team_at_the_first_touch():
    # in the air it still belongs to home; away_1 keeps it, so it is his from the first frame at his feet
    assert answers([0] * 12 + [3, 6, 9, 12] + [15] * 12) == "h" * 16 + "a" * 12


def test_a_short_touch_is_not_enough():
    touch = [0] * 12 + [5, 10] + [15] * 9 + [20, 25] + [30] * 12       # 9 frames at away_1: 0.36 s
    keeps = [0] * 12 + [5, 10] + [15] * 10 + [20, 25] + [30] * 12      # 10 frames: 0.4 s
    assert answers(touch) == "h" * 37
    assert answers(keeps) == "h" * 14 + "a" * 12 + "h" * 12            # his pass goes to an opponent


def test_seconds_count_not_frames():
    # the same 10 frames at 50 frames per second are only 0.2 s
    assert answers([0] * 25 + [5, 10] + [15] * 10 + [20, 25] + [30] * 25, fps=50) == "h" * 64


def test_a_ball_that_rolls_past_an_opponent_is_not_his():
    # 4 m/s: the ball is near away_1 for 0.76 s, much longer than HOLD, but it goes straight on
    slow_pass = [0] * 12 + flight(0, 30, 187) + [30] * 12
    assert answers(slow_pass) == "h" * 211
    assert "a" * 19 in answers(slow_pass, rule={"touch": 0})  # without the touch he would get it


def test_the_ball_is_his_from_the_touch_on():
    comes = [0] * 12 + flight(0, 15.5, 96)                          # 4 m/s, to the feet of away_1 ...
    for goes in (flight(15.5, 0, 96), flight(15.5, 45, 73)):        # ... who sends it back, or on at 10 m/s
        answer = answers(comes + [15.5] + goes)
        touch = len(comes)
        assert answer[:touch - 5] == "h" * (touch - 5)              # near him for 0.3 s, but not his yet
        assert answer[touch:touch + 20] == "a" * 20
    twice_as_many = answers([0] * 24 + flight(0, 15.5, 193) + flight(15.5, 0, 193), fps=50)
    assert twice_as_many.index("a") / 50 == pytest.approx(answers(comes + flight(15.5, 0, 96)).index("a") / 25, abs=0.05)


def test_an_unknown_path_counts_as_a_touch():
    slow_pass = [0] * 12 + flight(0, 30, 187) + [30] * 12
    gone = [12.6 < x < 13.4 for x in slow_pass]                     # 0.2 s just before away_1 is reached
    near = next(i for i, x in enumerate(slow_pass) if x >= 13.5)
    hidden = [HIDDEN if out else x for x, out in zip(slow_pass, gone)]
    assert answers(hidden)[near] == "a"                             # nothing shows that it only went past him
    match = scene(slow_pass)                                        # a guess where it was in between is no proof either
    ball = match["team"] == BALL
    match.loc[ball, ["confidence", "is_visible"]] = [(0.2, False) if out else (1.0, True) for out in gone]
    assert team_in_possession(match).iloc[near] == "away"


def test_a_half_does_not_begin_with_the_path_of_the_other_one():
    path = [0] * 12 + flight(0, 30, 187) + [30] * 12                # a straight pass through half-time
    half_time = next(i for i, x in enumerate(path) if x >= 13.3)    # just before away_1 is reached
    second = scene(path[half_time:], period=2, first_frame=half_time + 1)
    answer = team_in_possession(pd.concat([scene(path[:half_time]), second], ignore_index=True))
    assert answer.iloc[half_time + 3] == "away"                     # in the second half its path is not known yet


def test_nobody_wins_the_ball_in_the_middle_of_a_duel():
    # home_1 brought the ball; away_1 stands next to him and the ball is nearer to one, then to the other
    players = [("home", "home_1", 0.0), ("away", "away_1", 1.0)]
    duel = [0.8, 0.8, 0.8, 0.2, 0.2, 0.2] * 5
    assert answers([0] * 12 + duel + [1.9] * 12, players=players) == "h" * 42 + "a" * 12


def test_no_answer_while_the_ball_is_not_in_view():
    assert answers([0] * 12 + [HIDDEN] * 5 + [2, 4, 6]) == "h" * 12 + "-" * 5 + "h" * 3  # a short gap changes nothing


def test_after_a_long_gap_everything_starts_again():
    gap = [HIDDEN] * 50  # 2 seconds
    # a throw-in by away_1: he plays the ball in the frame in which it comes back
    assert answers([0] * 12 + gap + [15, 18, 21]) == "h" * 12 + "-" * 50 + "a" * 3
    # nobody stands at the ball when it comes back: no answer until somebody keeps it
    assert answers([0] * 12 + gap + [8, 8, 8] + [15] * 12) == "h" * 12 + "-" * 53 + "a" * 12


def test_a_ball_that_nobody_goes_to_belongs_to_nobody():
    lies_there = [7] * 200  # 8 seconds
    after = "h" * 12 + "h" * 125 + "-" * 75  # 5 more seconds, then no answer
    assert answers([0] * 12 + lies_there) == after
    assert answers([0] * 12 + lies_there + [15] * 5 + [7] * 5) == after + "-" * 10  # somebody walks past it
    assert answers([0] * 12 + lies_there + [15] * 12) == after + "a" * 12           # somebody takes it


def test_the_second_half_starts_from_zero():
    first = scene([0] * 12)
    second = scene([8, 8, 8] + [15] * 12, period=2, first_frame=13)
    answer = team_in_possession(pd.concat([first, second], ignore_index=True))
    assert answer.iloc[:12].eq("home").all()
    assert answer.iloc[12:15].isna().all()
    assert answer.iloc[15:].eq("away").all()


def test_a_guessed_position_is_not_used():
    # A hidden player may carry an estimated position; he cannot have the ball (design rule: fresh data only).
    match = scene([0] * 12 + [3, 6, 9, 12] + [15] * 12)
    match.loc[match["player_id"] == "away_1", ["confidence", "is_visible"]] = [0.2, False]
    assert team_in_possession(match).eq("home").all()


def test_a_live_match_gives_the_same_answers_a_moment_later():
    ball = ([0] * 12 + flight(0, 15, 10) + [15] * 20 + flight(15, 30, 8) + [30] * 9 + [HIDDEN] * 30 + [15] * 3 + [7] * 150
            + [0] * 12 + flight(0, 30, 187) + [30] * 12 + flight(30, 15, 94) + [15] * 12)  # rolls past away_1, then comes to him
    match = scene(ball)
    whole = team_in_possession(match)
    for now in range(12, len(ball) + 1, 7):
        live = team_in_possession(match[match["frame"] <= now]).iloc[:-9]  # the last 0.36 s can still change
        pd.testing.assert_series_equal(live, whole.loc[live.index])
