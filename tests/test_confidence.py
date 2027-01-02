"""What nobody measured, and how sure an answer is: on small hand-made paths."""
import numpy as np
import pandas as pd
import pytest

from prometheus.confidence import CHANCE, GAP, LEVELS, MISSING, filled_in, guess_confidence, level, mark_guesses
from prometheus.normal_profile import METRICS
from prometheus.schema import BALL, COLUMNS, validate

FPS = 10
ROUNDING = (0.001, 0.001)  # the last digit of the data: 1 mm in x and in y


def shaking(seconds, seed=1, speed=(3.0, 1.0)):
    """A measured path: the player runs, and every measurement shakes a little."""
    clock = np.arange(round(seconds * FPS))[:, None] / FPS
    return clock * speed + np.random.default_rng(seed).normal(0, 0.05, (len(clock), 2))


def a_match(*paths, period=1, first=1):
    """The common data format. paths: one for each player, the ball lies on the centre spot. NaN = not on the pitch."""
    rows = []
    for frame in range(len(paths[0])):
        now = (period, first + frame, (frame + 1) / FPS)
        rows += [(*now, "home", f"h{number}", False, *np.round(path[frame], 3), 1.0, True)
                 for number, path in enumerate(paths, start=1) if not np.isnan(path[frame][0])]
        rows.append((*now, BALL, BALL, False, 0.0, 0.0, 1.0, True))
    return pd.DataFrame(rows, columns=COLUMNS)


def drawn(path, begin, end):
    """The same path, but from frame number `begin` to `end` it is a straight line at a steady speed."""
    path, part = path.copy(), np.linspace(0, 1, end - begin + 1)[:, None]
    path[begin:end + 1] = path[begin] * (1 - part) + path[end] * part
    return path


def gaps(match, player="h1"):
    """The answer of filled_in() for one player, in time order."""
    return filled_in(match, ROUNDING)[match["player_id"] == player].tolist()


# ---------------------------------------------------------------- positions that nobody measured

def test_a_line_across_a_gap_is_found():
    match = a_match(drawn(shaking(10), 30, 55), shaking(10, seed=2))
    assert gaps(match) == [0.0] * 30 + [2.5] * 26 + [0.0] * 44  # both ends of the line belong to it
    assert set(gaps(match, "h2")) == {0.0}                      # who was measured all the time
    assert set(gaps(match, BALL)) == {0.0}                      # the ball does not count, although it lies still


def test_a_line_shorter_than_a_second_is_not_enough():
    assert max(gaps(a_match(drawn(shaking(10), 30, 39)))) == 0
    assert max(gaps(a_match(drawn(shaking(10), 30, 40)))) == 1


@pytest.mark.parametrize("frame", range(21, 60))
def test_one_frame_beside_the_line_is_enough(frame):
    # A long line is looked at in some places first. But every single frame has to be on it.
    path = drawn(shaking(10), 20, 60)
    assert filled_in(a_match(path), ROUNDING, straight=4).max() == 4
    path[frame] += (0.02, -0.02)
    assert filled_in(a_match(path), ROUNDING, straight=4).max() == 0


def test_the_speed_on_the_line_may_change():
    # Some gaps were filled in on the video picture: the far side of the pitch is smaller there.
    path, part = shaking(10), np.linspace(0, 1, 51)
    path[20:71] = path[20] + (path[70] - path[20]) * (part / (1 + 0.5 * (1 - part)))[:, None]
    assert gaps(a_match(path)) == [0.0] * 20 + [5.0] * 51 + [0.0] * 29


def test_who_stands_still_to_the_millimeter_was_not_measured():
    path = shaking(10)
    path[40:81] = path[40]
    # The last frame before and the first one after it count too: from there a straight line leads to this place.
    assert gaps(a_match(path)) == [0.0] * 39 + [4.2] * 43 + [0.0] * 18
    assert max(gaps(a_match(shaking(10, speed=(0, 0))))) == 0  # a real player shakes even when he stands
    assert max(gaps(a_match(np.tile(shaking(1), (10, 1))))) == 0  # and who is back every second was not on a line


def test_a_bend_makes_two_gaps():
    # Where he turns, somebody has looked. That frame belongs to both lines, and the longer one counts.
    for bend, expected in ((45, [2.5] * 25 + [3.0] * 31), (50, [3.0] * 31 + [2.5] * 25)):
        path = shaking(10)
        path[bend] += (0, 3)
        path = drawn(drawn(path, 20, bend), bend, 75)
        assert gaps(a_match(path)) == [0.0] * 20 + expected + [0.0] * 24


def test_two_players_never_share_a_line():
    # The first one is out of view until frame 30, the second one from frame 21 on.
    match = a_match(drawn(shaking(10), 10, 30), drawn(shaking(10, seed=2), 21, 41))
    assert gaps(match) == [0.0] * 10 + [2.0] * 21 + [0.0] * 69
    assert gaps(match, "h2") == [0.0] * 21 + [2.0] * 21 + [0.0] * 58


def test_no_gap_goes_over_half_time_or_begins_on_the_bench():
    # He stands on the same line before and after half-time, and another player only comes on in the second half.
    line, late = drawn(shaking(4), 20, 39), shaking(4, seed=3)
    late[:10] = np.nan
    halves = [a_match(line, line * np.nan), a_match(drawn(shaking(4), 0, 19), late, period=2, first=41)]
    match = pd.concat(halves, ignore_index=True)
    assert gaps(match) == [0.0] * 20 + [1.9] * 40 + [0.0] * 20
    assert set(gaps(match, "h2")) == {0.0}


def test_a_match_that_has_just_begun():
    for frames in (1, 2, 10):
        assert gaps(a_match(drawn(shaking(10), 0, 60)[:frames])) == [0.0] * frames
    assert gaps(a_match(drawn(shaking(10), 0, 60)[:11])) == [1.0] * 11


@pytest.mark.parametrize("order", range(8))
def test_the_order_and_the_names_of_the_rows_do_not_matter(order):
    match = a_match(drawn(shaking(10), 30, 55), shaking(10, seed=2))
    match["player_id"] = match["player_id"].astype("category")
    mixed = match.sample(frac=1, random_state=order)
    pd.testing.assert_series_equal(filled_in(mixed, ROUNDING).sort_index(), filled_in(match, ROUNDING))


def test_a_guess_is_worth_less_the_longer_the_gap_is():
    assert guess_confidence(0.5) == 1 and guess_confidence(60) == CHANCE[-1]
    assert guess_confidence(GAP).tolist() == list(CHANCE)
    assert guess_confidence(4.5) >= 0.5 > guess_confidence(4.6)


def test_a_long_guess_stays_in_the_table_but_is_not_used():
    match = a_match(drawn(shaking(20), 20, 50), drawn(shaking(20, seed=2), 20, 100))  # gaps of 3 s and of 8 s
    marked = mark_guesses(match, ROUNDING)
    assert validate(marked)
    pd.testing.assert_frame_equal(marked[["x", "y"]], match[["x", "y"]])
    short, long = (marked[marked["player_id"] == player].iloc[20:51] for player in ("h1", "h2"))
    assert set(short["confidence"]) == {0.76} and short["is_visible"].all()
    assert set(long["confidence"]) == {0.22} and not long["is_visible"].any()
    rest = marked[(marked["player_id"] == "h1") & ~marked.index.isin(short.index)]
    assert (rest["confidence"] == 1).all() and rest["is_visible"].all()


def test_a_ball_out_of_view_stays_out_of_view():
    match = a_match(shaking(3))
    ball = match["team"] == BALL
    match.loc[ball, ["x", "y"]] = np.nan
    match.loc[ball, ["confidence", "is_visible"]] = [0.0, False]
    marked = mark_guesses(match, ROUNDING)
    assert not marked.loc[ball, "is_visible"].any() and (marked.loc[ball, "confidence"] == 0).all()


# ---------------------------------------------------------------- how sure is an answer?

@pytest.mark.parametrize("seen, seconds, expected", [
    (1.0, 60, "high"), (0.9, 300, "high"), (0.89, 300, "medium"), (1.0, 59, "medium"), (0.7, 45, "medium"),
    (0.69, 300, "low"), (1.0, 44, "low"), (0.5, 30, "low"), (0.49, 300, None), (1.0, 29, None), (0.0, 0, None)])
def test_an_answer_needs_both_the_team_in_view_and_enough_play(seen, seconds, expected):
    assert level(seen, seconds) == expected


def test_the_levels_go_down():
    for part in (0, 1):
        needed = [both[part] for both in LEVELS.values()]
        assert needed == sorted(needed, reverse=True)
    assert MISSING < 10 and len(METRICS) == 13
