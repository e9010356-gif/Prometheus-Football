"""Open play, set pieces, stoppages, the two phases, balls won and turnovers, on small scenes.

Twenty outfield players and two goalkeepers stand still, only the ball moves.
A scene is the place of the ball in every frame, 25 frames per second, and
how many of the outfield players stand in the penalty area on the right.
"""
import numpy as np
import pandas as pd
import pytest

from prometheus.phases import balls_won, phase_tables, play_state, spells, turnovers
from prometheus.schema import BALL, COLUMNS, validate
from prometheus.time_windows import PHASE_COVERAGE, window_means

OUTFIELD = [(team, f"{team}_{i}") for team in ("home", "away") for i in range(10)]
HIDDEN = (np.nan, np.nan)  # the ball is not in view


def lies(place, seconds):
    return [place] * round(seconds * 25)


def moves(start, end, speed):
    """The ball on its way from one place to another at `speed` meters per second."""
    frames = round(np.hypot(end[0] - start[0], end[1] - start[1]) / speed * 25)
    return [(start[0] + (end[0] - start[0]) * i / frames, start[1] + (end[1] - start[1]) * i / frames)
            for i in range(frames)]


def passing(rounds):
    """4 seconds of play per round: 20 m to the right and 20 m back, at 10 m/s."""
    return (moves((-10, 0), (10, 0), 10) + moves((10, 0), (-10, 0), 10)) * rounds


def scene(ball, crowd=0, crowd_x=44.0, period=1, first_frame=1):
    """A match in the common data format. crowd: a number, or a list with one number per frame."""
    crowd = crowd if isinstance(crowd, list) else [crowd] * len(ball)
    rows = []
    for i, ((x, y), n) in enumerate(zip(ball, crowd)):
        now = (period, first_frame + i, (i + 1) / 25)
        for k, (team, player) in enumerate(OUTFIELD):
            place = (crowd_x, k - 10.0) if k < n else (0.0, 3.0 * k - 30.0)  # in the area, or on the halfway line
            rows.append((*now, team, player, False, *place, 1.0, True))
        rows += [(*now, "home", "home_gk", True, -50.0, 0.0, 1.0, True),
                 (*now, "away", "away_gk", True, 50.0, 0.0, 1.0, True)]
        seen = not np.isnan(x)
        rows.append((*now, BALL, BALL, False, x, y, float(seen), seen))
    return pd.DataFrame(rows, columns=COLUMNS)


def labels(state, start, end):
    """All labels between two moments (in seconds)."""
    return set(state.iloc[round(start * 25):round(end * 25)])


# ---------------------------------------------------------------- is the game on?

def test_a_half_begins_when_the_ball_is_kicked():
    match = scene(lies((-10, 0), 3) + passing(2))
    assert validate(match)
    state = play_state(match)
    assert labels(state, 0, 2.6) == {"stopped"}
    assert labels(state, 3, 11) == {"open play"}


def test_out_of_view_means_stopped_from_the_first_frame():
    state = play_state(scene(passing(2) + [HIDDEN] * 50 + passing(1)))
    assert (state == "stopped").tolist() == [False] * 200 + [True] * 50 + [False] * 100


def test_a_short_gap_does_not_stop_the_game():
    state = play_state(scene(passing(1) + [HIDDEN] * 24 + passing(1)))  # not seen for 1 second
    assert set(state) == {"open play"}


def test_the_goalkeeper_may_walk_to_his_goal_kick():
    walk = moves((-50, -10), (-50, 2), 2)  # 6 seconds at 2 m/s
    state = play_state(scene(passing(1) + [HIDDEN] * 50 + walk + passing(1)))
    assert labels(state, 4, 11.6) == {"stopped"}   # also while the ball is in view again
    assert labels(state, 12, 16) == {"open play"}


def test_a_ball_that_lies_still_stops_the_game_after_the_fact():
    rest = passing(1) + lies((-10, 0), 20) + passing(1)
    state = play_state(scene(rest))
    assert labels(state, 0, 3.4) == {"open play"}
    assert labels(state, 4, 23.6) == {"stopped"}  # from the start, not only after 8 seconds
    assert labels(state, 24.6, 28) == {"open play"}


def test_six_seconds_on_the_ball_are_still_play():
    assert set(play_state(scene(passing(1) + lies((-10, 0), 6) + passing(1)))) == {"open play"}


def test_small_steps_with_the_ball_are_no_play_but_a_slow_run_is():
    around = (moves((-10, 0), (-10, 4), 2) + moves((-10, 4), (-10, 0), 2)) * 4        # 16 s inside 4 m
    along = moves((-10, 0), (-10, 16), 1)                                             # 16 s, 16 m
    assert labels(play_state(scene(passing(1) + around + passing(1))), 5, 19) == {"stopped"}
    assert labels(play_state(scene(passing(1) + along + passing(1))), 5, 19) == {"open play"}


def test_a_guessed_ball_position_does_not_start_the_game_again():
    walk = moves((-50, -10), (-50, 2), 2)  # a goalkeeper with the ball, 6 seconds
    match = scene(passing(1) + lies((-10, 0), 14) + passing(1) + [HIDDEN] * 50 + walk + passing(1))
    for start in (10, 27):  # out of view for a moment: while it lies there, and during the walk
        gap = (match["team"] == BALL) & match["timestamp"].between(start, start + 0.6)
        match.loc[gap, ["x", "confidence", "is_visible"]] = [15.0, 0.2, False]  # a tracker may guess where it is
    assert validate(match)
    state = play_state(match)
    assert labels(state, 4, 17.6) == {"stopped"}
    assert labels(state, 22, 29.6) == {"stopped"}
    assert labels(state, 30, 34) == {"open play"}


def test_the_second_half_begins_from_zero():
    first = scene(passing(1))
    second = scene(lies((-10, 0), 2) + passing(1), period=2, first_frame=101)
    state = play_state(pd.concat([first, second], ignore_index=True))
    assert set(state.iloc[:100]) == {"open play"}
    assert set(state.iloc[100:140]) == {"stopped"}
    assert set(state.iloc[150:]) == {"open play"}


# ---------------------------------------------------------------- set pieces

def corner(crowd, **how):
    """Play, 2 seconds out of view, then a corner from the right; the crowd is there until the end of the scene."""
    kick = moves((52, 33), (44, 0), 15)
    return play_state(scene(passing(1) + [HIDDEN] * 50 + kick + passing(2), crowd=crowd, **how))


def test_a_corner_is_a_set_piece_until_the_area_is_empty_again():
    crowd = [0] * 100 + [11] * 150 + [6] * 50 + [5] * 57  # 11 of 20 players at the kick, later 6, then 5
    state = corner(crowd)
    assert labels(state, 4, 6) == {"stopped"}
    assert labels(state, 6, 12) == {"set piece"}
    assert labels(state, 12, 14.2) == {"open play"}


def test_half_of_the_players_are_not_enough():
    assert labels(corner([0] * 100 + [10] * 257), 6, 14) == {"open play"}


def test_players_who_wait_next_to_the_area_count_too():
    # At a penalty they have to stay outside. The area begins at x = 36.
    assert labels(corner(15, crowd_x=35.0), 6, 14) == {"set piece"}
    assert labels(corner(15, crowd_x=34.0), 6, 14) == {"open play"}


def test_both_penalty_areas_are_watched_but_not_added_up():
    match = scene(passing(1) + [HIDDEN] * 50 + passing(2), crowd=12)
    left = match["player_id"].isin([f"home_{i}" for i in range(6)])
    match.loc[left, "x"] = -44.0  # six on the left, six on the right
    assert labels(play_state(match), 6, 14) == {"open play"}
    match.loc[match["x"] == 44.0, "x"] = -44.0  # all twelve on the left
    assert labels(play_state(match), 6, 14) == {"set piece"}


def test_a_crowd_during_play_is_no_set_piece():
    state = play_state(scene(passing(4), crowd=[0] * 200 + [15] * 200))
    assert set(state) == {"open play"}


def test_goalkeepers_and_guessed_positions_do_not_count():
    match = scene(passing(1) + [HIDDEN] * 50 + passing(2), crowd=11)
    guessed = match["player_id"].isin(["home_0", "home_1"])  # 9 of 18 seen players are left in the area
    match.loc[guessed, ["confidence", "is_visible"]] = [0.2, False]
    match.loc[match["player_id"] == "home_gk", "x"] = 44.0   # both goalkeepers stand there too
    assert labels(play_state(match), 6, 14) == {"open play"}


def test_a_crowd_in_the_picture_is_not_the_crowd_of_the_whole_pitch():
    # 9 players are in the area, 6 are somewhere else in the picture and 5 are out of view: 9 of 20 are no set piece.
    match = scene(passing(1) + [HIDDEN] * 50 + passing(2), crowd=9)
    out = match["player_id"].isin([f"away_{i}" for i in range(5, 10)])
    match.loc[out, ["confidence", "is_visible"]] = [0.0, False]
    assert labels(play_state(match), 6, 14) == {"open play"}


def test_a_live_match_gives_the_same_labels_eight_seconds_later():
    ball = (lies((-10, 0), 2) + passing(2) + [HIDDEN] * 60 + moves((-50, -5), (-50, 5), 2) + passing(1)
            + lies((-10, 0), 12) + passing(1) + [HIDDEN] * 40 + moves((52, 33), (44, 0), 15) + passing(3))
    match = scene(ball, crowd=[0] * 900 + [14] * 150 + [3] * (len(ball) - 1050))
    whole = play_state(match)
    assert set(whole) == {"open play", "set piece", "stopped"}
    for now in range(250, len(ball) + 1, 83):
        live = play_state(match[match["frame"] <= now]).iloc[:-200]
        pd.testing.assert_series_equal(live, whole.loc[live.index])


# ---------------------------------------------------------------- with and without the ball

def test_the_tables_keep_only_open_play_with_and_without_the_ball():
    frames = pd.RangeIndex(1, 7, name="frame")
    clock = {"period": 1, "timestamp": frames / 25}
    tables = {"home": pd.DataFrame({**clock, "width": [10.0, 20, 30, 40, 50, 60]}, index=frames),
              "away": pd.DataFrame({**clock, "width": [1.0, 2, 3, 4, 5, 6]}, index=frames)}
    owner = pd.Series(["home", "away", "home", "away", np.nan, "home"], index=frames)
    state = pd.Series(["open play", "open play", "set piece", "stopped", "open play", "open play"], index=frames)
    split = phase_tables(tables, owner, state)
    empty = np.nan
    assert split["home"]["with"]["width"].tolist() == pytest.approx([10, empty, empty, empty, empty, 60], nan_ok=True)
    assert split["home"]["without"]["width"].tolist() == pytest.approx([empty, 20] + [empty] * 4, nan_ok=True)
    assert split["away"]["with"]["width"].tolist() == pytest.approx([empty, 2] + [empty] * 4, nan_ok=True)
    assert split["away"]["without"]["width"].tolist() == pytest.approx([1, empty, empty, empty, empty, 6], nan_ok=True)
    assert split["home"]["with"]["timestamp"].equals(tables["home"]["timestamp"])  # the clock goes on


def test_a_window_averages_only_the_moments_of_its_phase():
    n = 7500  # 5 minutes
    frames = pd.RangeIndex(1, n + 1, name="frame")
    seconds = np.arange(1, n + 1) / 25
    has_ball = seconds % 10 <= 1  # home has the ball for one second in ten
    table = pd.DataFrame({"period": 1, "timestamp": seconds, "width": np.where(has_ball, 50.0, 30.0)}, index=frames)
    split = phase_tables({"home": table, "away": table}, pd.Series(np.where(has_ball, "home", "away"), index=frames),
                         pd.Series("open play", index=frames))["home"]
    average = {phase: window_means(split[phase], ["width"], 5, PHASE_COVERAGE)["width"].iloc[-1] for phase in split}
    assert average == {"with": pytest.approx(50), "without": pytest.approx(30)}  # not 32, the average of all moments
    early = window_means(split["with"], ["width"], 5, PHASE_COVERAGE)["width"]
    assert early.iloc[:6000].isna().all()  # less than 30 s with the ball so far: no answer yet


# ---------------------------------------------------------------- balls won and turnovers

def told(story):
    """A match, who has the ball and the labels from a list of (seconds, who has the ball, label).

    The ball goes 1 m per second to the right, so its place tells the time: x = 5 after 5 seconds.
    """
    match = scene([(i / 25, 1.0) for i in range(sum(seconds for seconds, _, _ in story) * 25)])
    frames = pd.RangeIndex(1, match["frame"].max() + 1, name="frame")
    owner = pd.Series([team for seconds, team, _ in story for _ in range(seconds * 25)], index=frames, dtype=object)
    state = pd.Series([label for seconds, _, label in story for _ in range(seconds * 25)], index=frames)
    return match, owner, state


def test_a_ball_is_won_from_the_opponents_and_kept():
    match, owner, state = told([  # (seconds, who has the ball, label)
        (5, "home", "open play"),
        (4, "away", "open play"),   # won by away
        (1, "home", "open play"),   # only a touch ...
        (5, "away", "open play"),   # ... so away did not win it again
        (3, None, "stopped"),
        (5, "home", "open play"),   # a free kick is not a ball won
        (5, "away", "set piece"),   # neither is a header after a corner
        (4, "home", "open play"),   # won by home
        (2, "away", "open play"),   # not kept for 3 seconds
    ])
    won = balls_won(match, owner, state)
    assert list(zip(won["team"], won["timestamp"])) == [("away", 5.04), ("home", 28.04)]  # the first frame at his feet
    assert won["x"].tolist() == pytest.approx([5, 28])
    assert won["period"].tolist() == [1, 1]


def test_no_ball_is_won_or_lost_over_half_time():
    match = pd.concat([scene(passing(1)), scene(passing(1), period=2, first_frame=101)], ignore_index=True)
    frames = pd.RangeIndex(1, 201, name="frame")
    owner = pd.Series(["home"] * 100 + ["away"] * 100, index=frames)
    state = pd.Series("open play", index=frames)
    assert len(balls_won(match, owner, state)) == 0
    assert len(turnovers(match, owner, state)) == 0


def test_a_spell_ends_when_the_other_team_gets_the_ball_or_the_game_stops():
    match, owner, state = told([(5, "home", "open play"), (2, "away", "open play"), (3, None, "stopped"),
                                (4, "away", "set piece"), (1, None, "open play"), (2, "away", "open play")])
    every = spells(match, owner, state)
    assert list(zip(every["team"], every["state"], every["stretch"])) == [
        ("home", "open play", 1), ("away", "open play", 1), ("away", "set piece", 2)]  # nobody near it: still away's ball
    assert every["seconds"].tolist() == pytest.approx([4.96, 1.96, 6.96])              # first to last frame


def test_a_turnover_tells_who_lost_the_ball_and_what_came_next():
    match, owner, state = told([  # (seconds, who has the ball, label)
        (5, "home", "open play"),
        (4, "away", "open play"),   # home loses it and has it back 4 s later
        (1, "home", "open play"),   # away loses it and has it back at once: that counts too
        (5, "away", "open play"),   # home had it for only 1 s: nothing to lose
        (3, None, "stopped"),
        (5, "home", "open play"),   # a free kick
        (5, "away", "set piece"),   # not in open play
        (4, "home", "open play"),   # away loses it
        (2, "away", "open play"),   # home loses it, and 2 s later the game is stopped
        (3, None, "stopped"),
        (4, "home", "open play"),
        (1, "away", "open play"),   # home loses it, and then the data ends
    ])
    changes = turnovers(match, owner, state)
    assert list(zip(changes["lost_by"], changes["won_by"], changes["timestamp"])) == [
        ("home", "away", 5.04), ("away", "home", 9.04), ("away", "home", 28.04), ("home", "away", 32.04),
        ("home", "away", 41.04)]
    assert changes["lasts"].tolist()[:4] == [4, 1, 4, 2] and np.isnan(changes["lasts"].iloc[4])  # to the millisecond
    assert changes["then"].tolist()[:4] == ["won back", "won back", "won back", "stopped"]
    assert pd.isna(changes["then"].iloc[4])
    assert changes["x"].tolist() == pytest.approx([5, 9, 28, 32, 41])
    assert changes["frame"].tolist() == [126, 226, 701, 801, 1026]


def test_a_stoppage_in_the_second_half_does_not_end_a_turnover_of_the_first():
    first = scene([(i / 25, 1.0) for i in range(150)])                                   # 4 s home, 2 s away, half-time
    second = scene([(i / 25, 1.0) for i in range(100)], period=2, first_frame=151)
    frames = pd.RangeIndex(1, 251, name="frame")
    owner = pd.Series(["home"] * 100 + ["away"] * 50 + [None] * 100, index=frames, dtype=object)
    state = pd.Series(["open play"] * 150 + ["stopped"] * 100, index=frames)
    changes = turnovers(pd.concat([first, second], ignore_index=True), owner, state)
    assert len(changes) == 1 and np.isnan(changes["lasts"].iloc[0]) and pd.isna(changes["then"].iloc[0])
