"""A match as a camera would see it: who is not in the picture is gone."""
import numpy as np
import pandas as pd
import pytest

from prometheus.camera import hide, looks_at, through_camera
from prometheus.schema import BALL, COLUMNS, validate

FPS = 5


def a_match(ball, players, period=1, first=1):
    """The ball at one x in every frame (None = not in view), and players who stand still: {name: x}."""
    rows = []
    for frame, x in enumerate(ball):
        now = (period, first + frame, (frame + 1) / FPS)
        rows += [(*now, "home", name, name == "keeper", place, 5.0, 1.0, True) for name, place in players.items()]
        seen = x is not None
        rows.append((*now, BALL, BALL, False, x if seen else np.nan, 0.0 if seen else np.nan, float(seen), seen))
    return pd.DataFrame(rows, columns=COLUMNS)


def in_picture(match):
    return {name: rows["is_visible"].tolist() for name, rows in match[match["team"] != BALL].groupby("player_id")}


def test_somebody_is_out_of_view():
    match = a_match([10] * 3, {"h1": 1.0, "h2": 2.0})
    gone = hide(match, (match["player_id"] == "h1") | ((match["team"] == BALL) & (match["frame"] == 2)))
    assert validate(gone) and in_picture(gone) == {"h1": [False] * 3, "h2": [True] * 3}
    assert gone.loc[gone["team"] == BALL, "is_visible"].tolist() == [True, False, True]
    assert gone.loc[~gone["is_visible"], ["x", "y"]].isna().all(axis=None)
    assert (gone["confidence"] == gone["is_visible"]).all() and match["is_visible"].all()


def test_only_who_is_in_the_picture_is_visible():
    match = a_match([10] * 5, {"near": 34.9, "far": 35.1, "behind": -14.9})
    seen = through_camera(match, 50)                          # from -15 to 35
    assert validate(seen)
    assert in_picture(seen) == {"near": [True] * 5, "far": [False] * 5, "behind": [True] * 5}
    far = seen[seen["player_id"] == "far"]
    assert far[["x", "y"]].isna().all(axis=None) and (far["confidence"] == 0).all()  # nothing can peek at him
    assert match["is_visible"].all()                          # the match itself is not touched


def test_the_camera_never_looks_beyond_the_goal_line():
    match = a_match([50] * 5, {"keeper": -45.0, "h1": 3.0, "h2": 2.0})
    assert looks_at(match, 50).tolist() == [27.5] * 5         # from 2.5 to 52.5
    assert in_picture(through_camera(match, 50)) == {"keeper": [False] * 5, "h1": [True] * 5, "h2": [False] * 5}


def test_a_camera_that_shows_everything_changes_nothing():
    match = a_match([50, None, -50], {"keeper": -52.0, "h1": 52.0})
    pd.testing.assert_frame_equal(through_camera(match, 105), match)


def test_the_camera_does_not_jump():
    # A pass over 30 m in one frame: the picture needs two seconds for it.
    middle = looks_at(a_match([0] * 20 + [30] * 20, {"h1": 0.0}), 40)
    assert middle.iloc[:14].tolist() == [0] * 14 and middle.iloc[-14:].tolist() == [30] * 14
    assert middle.diff().max() == pytest.approx(3)
    # For a moment the ball is faster than the camera. It stays in the data: this is about the players.
    match = a_match([-30] * 20 + [30] * 20, {"h1": 0.0})
    assert (match["x"] - match["frame"].map(looks_at(match, 40))).abs().max() > 20
    assert through_camera(match, 40)["is_visible"][match["team"] == BALL].all()


def test_while_the_ball_is_gone_the_camera_moves_on_to_where_it_comes_back():
    middle = looks_at(a_match([0] * 10 + [None] * 40 + [20] * 10, {"h1": 0.0}), 40)
    assert middle.iloc[30] == pytest.approx(10, abs=0.3) and (middle.diff().dropna() >= 0).all()
    first_half = a_match([0] * 20, {"h1": 0.0})
    second_half = a_match([None] * 10 + [-20] * 10, {"h1": 0.0}, period=2, first=21)
    middle = looks_at(pd.concat([first_half, second_half], ignore_index=True), 40)
    assert middle.tolist() == [0] * 20 + [-20] * 20           # half-time is no way of the ball
    assert looks_at(a_match([None] * 5, {"h1": 0.0}), 40).tolist() == [0] * 5
