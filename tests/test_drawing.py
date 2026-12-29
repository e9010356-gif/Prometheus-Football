"""Do the figures of the score show what the numbers say? Nobody looks at them here, only their parts are compared."""
import matplotlib

matplotlib.use("Agg")  # no windows

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgb

from hand_made import a_match
from prometheus.deviation import KINDS, PARTS, WHERE, by_kind
from prometheus.drawing import AS_USUAL, COLORS, LANES, draw_count, draw_lanes, draw_reasons, draw_score, in_short_lines

LEARNING, LITTLE = "normal not known yet", "too little play"


def a_half(*moments):
    """The table of deviation() for one half, one moment per minute from 5:00 on.

    Each moment is a reason for no decision, or (score, confidence). The metric behind every score is the width:
    now it is 40 m times the score, normally 40 m.
    """
    rows = []
    for minute, moment in enumerate(moments, start=5):
        row = dict.fromkeys(PARTS, np.nan) | {"period": 1, "timestamp": 60.0 * minute, "score": np.nan,
                                              "confidence": None, "no_decision": None, "what": None}
        if isinstance(moment, str):
            row["no_decision"] = moment
        else:
            score, sure = moment
            row |= {**dict.fromkeys(PARTS, 0.0), "width": score, "score": score, "confidence": sure, "what": "width",
                    "now": 40.0 * score, "normal": 40.0}
        rows.append(row)
    columns = ["period", "timestamp", "confidence", "no_decision", *PARTS, "score", "what", "now", "normal"]
    return pd.DataFrame(rows, columns=columns, index=range(1, len(rows) + 1))


@pytest.fixture
def ax():
    figure, axes = plt.subplots()
    yield axes
    plt.close(figure)


def columns(ax):
    """Every column that was drawn: {minute: (height, colour inside, colour of the edge or None)}."""
    return {round(bar.get_x() + bar.get_width() / 2, 6):
            (bar.get_height(), bar.get_facecolor()[:3], bar.get_edgecolor()[:3] if bar.get_linewidth() else None)
            for bars in ax.containers for bar in bars}


def hatched(ax):
    """The spans without a decision, from one minute to another."""
    return sorted((patch.get_x(), patch.get_x() + patch.get_width()) for patch in ax.patches if patch.get_hatch())


def texts(ax):
    return [text.get_text() for text in ax.texts]


# ---------------------------------------------------------------- the score

@pytest.mark.parametrize("team", ["home", "away"])
def test_one_column_per_answer(ax, team):
    half = a_half((0.4, "high"), (1.0, "high"), (1.2, "high"), LITTLE, (0.7, "high"))
    draw_score(ax, half, team)
    grey, colour = to_rgb(AS_USUAL), to_rgb(COLORS[team])
    assert columns(ax) == {5: (0.4, grey, None), 6: (1.0, grey, None), 7: (1.2, colour, None), 9: (0.7, grey, None)}


@pytest.mark.parametrize("score, colour", [(0.5, AS_USUAL), (1.5, COLORS["home"])])
def test_the_less_sure_the_paler(ax, score, colour):
    draw_score(ax, a_half(*((score, sure) for sure in ("high", "medium", "low"))), "home")
    full, pale, empty = (columns(ax)[minute] for minute in (5, 6, 7))
    assert full[1] == to_rgb(colour) and full[2] is None
    assert all(a <= b for a, b in zip(full[1], pale[1])) and sum(full[1]) < sum(pale[1]) < 3 and pale[2] is None
    assert empty[1:] == ((1, 1, 1), to_rgb(colour))  # white, with a line around it


def test_no_decision_is_hatched_and_says_why(ax):
    draw_score(ax, a_half(*[LEARNING] * 15, (0.5, "high"), LITTLE, (0.5, "high"), *[LITTLE] * 2, "nothing new"), "home")
    # The first moment is at 5:00, but before it there is no decision, either. One minute is too narrow for words.
    assert hatched(ax) == [(0, 19.5), (20.5, 21.5), (22.5, 25.5)]
    assert texts(ax) == [LEARNING, LITTLE]


def test_a_second_half_begins_with_five_minutes_without_a_decision(ax):
    draw_score(ax, a_half((0.5, "high"), (0.5, "high")), "home")
    assert hatched(ax) == [(0, 4.5)] and texts(ax) == []


def test_only_a_long_run_beyond_the_edge_says_why(ax):
    draw_score(ax, a_half(*[(1.2, "high")] * 2, (0.9, "high"), *[(1.1, "high"), (1.3, "low"), (1.4, "high")]), "away")
    assert texts(ax) == ["Width\n52.0 m, normally 40.0 m"]  # the middle one of the three
    reason, = ax.texts
    assert reason.xy == (9, 1.4)                             # over the middle of the run and the highest column near it


def test_a_reason_at_the_end_of_the_half_stays_inside(ax):
    draw_score(ax, a_half(*[(0.5, "high")] * 39, *[(1.2, "high")] * 4), "away")
    reason, = ax.texts
    assert reason.xy[0] < 50 and reason.get_horizontalalignment() == "right"


@pytest.mark.parametrize("why, lines", [
    ("The ten places: moved by 5.1 m", "The ten places\nmoved by 5.1 m"),
    ("Nearest player to the ball: 7.6 m, normally 5.2 m", "Nearest player\nto the ball\n7.6 m, normally 5.2 m"),
    ("Centre of the team: 10.9 m to the right, normally 1.4 m to the left",
     "Centre of the team\n10.9 m to the right\nnormally 1.4 m to the left")])
def test_a_reason_in_short_lines(why, lines):
    assert in_short_lines(why) == lines


@pytest.mark.parametrize("played", [0, 1, 15, 17, 25])
def test_a_live_match_has_the_same_columns_so_far(played):
    whole = a_half(*[LEARNING] * 15, *[(0.8 + 0.05 * minute, "high") for minute in range(15)])
    figure, (so_far, later) = plt.subplots(1, 2)
    draw_score(so_far, whole.iloc[:played], "home")
    draw_score(later, whole, "home")
    assert columns(so_far) == {minute: column for minute, column in columns(later).items() if minute < 5 + played}
    assert so_far.get_xlim() == later.get_xlim() == (0, 50)
    draw_reasons(later, whole.iloc[:played])  # nothing to see yet is no error, either
    plt.close(figure)


# ---------------------------------------------------------------- the reasons

def test_the_reasons_in_the_picture_are_those_of_the_table(ax):
    half = a_half((0.4, "high"), LITTLE, (1.2, "high"), (0.8, "high"))
    half.loc[4, ["gk_depth", "line_height"]] = -1.3, 0.9  # less than normal by more than the other one is more
    image = draw_reasons(ax, half)
    shown = np.ma.filled(image.get_array().astype(float), np.nan)
    assert np.array_equal(shown, by_kind(half).T.to_numpy(), equal_nan=True)
    assert image.get_extent() == [4.5, 8.5, 5.5, -0.5]    # the minutes from left to right, the first kind on top
    up, size = (list(KINDS).index(kind) for kind in ("Up the pitch", "Size of the team"))
    assert ax.collections[0].get_offsets().tolist() == [[7, size], [8, up]]
    assert [label.get_text() for label in ax.get_yticklabels()] == list(KINDS)
    assert (5.5, 6.5) in hatched(ax)
    # The wide gap is between where the game is and how the team plays.
    widths = {line.get_ydata()[0]: line.get_linewidth() for line in ax.lines}
    assert max(widths, key=widths.get) == len(WHERE) - 0.5


# ---------------------------------------------------------------- does it last?

def bricks(ax):
    """Every brick that was drawn: {(minute, how many are under it): "new", "old", or "grey" for the game}."""
    names = {to_rgb(COLORS["home"]): "new", to_rgb(AS_USUAL): "grey"}
    return {(round(bar.get_x() + bar.get_width() / 2, 6), bar.get_y()): names.get(bar.get_facecolor()[:3], "old")
            for bars in ax.containers for bar in bars if bar.get_height() == 1}


def test_every_answer_is_a_brick(ax):
    draw_count(ax, a_match("..TT. .", "...Tt T"), "home", 1)  # nothing of the other half
    assert bricks(ax) == {(7, 0): "new", (8, 0): "old", (8, 1): "new", (8, 2): "new", (9, 0): "old", (9, 1): "old",
                          (9, 2): "old"}


def test_a_game_that_has_moved_is_grey(ax):
    draw_count(ax, a_match("GG.", "..."), "home", 1)
    assert bricks(ax) == {(5, 0): "grey", (6, 0): "old", (6, 1): "grey"}


def test_only_a_large_count_says_why(ax):
    draw_count(ax, a_match("TTTT.TTTTT. TTTTT", "........... ....."), "home", 1)
    label, = ax.texts                                                # and nothing about the other half
    assert label.get_text() == "with the ball: width 45.1 m, normally 40.0 m"
    assert label.xy == (10 - 5, 5)                                   # over the count, from where its minutes begin


def test_long_words_get_a_line_more_and_stay_inside(ax):
    scores = a_match("." * 37 + "TTTTT", "." * 42)
    scores["home", "with"]["what"] = "ball_distance"
    draw_count(ax, scores, "home", 1)
    label, = ax.texts
    assert label.get_text() == "with the ball: nearest player to the ball\n45.4 m, normally 40.0 m"
    assert label.xy[0] < 50 and label.get_horizontalalignment() == "right"


def test_a_count_without_an_answer_is_hatched(ax):
    draw_count(ax, a_match("T--T.", "---.."), "home", 1)
    assert hatched(ax) == [(0, 4.5), (5.5, 7.5)]                     # and the count waits: its bricks stay
    assert bricks(ax) == {(5, 0): "new", (6, 0): "old", (7, 0): "old", (8, 0): "old", (8, 1): "new"}


@pytest.mark.parametrize("played", [0, 1, 4, 9])
def test_the_bricks_of_a_live_match_are_the_same_so_far(played):
    scores = a_match(".TT.TTPTT", "..T..GGT.")
    figure, (so_far, later) = plt.subplots(1, 2)
    draw_count(so_far, {key: table.iloc[:played] for key, table in scores.items()}, "home", 1)
    draw_count(later, scores, "home", 1)
    assert bricks(so_far) == {brick: color for brick, color in bricks(later).items() if brick[0] < 5 + played}
    plt.close(figure)


# ---------------------------------------------------------------- what happens around the game

@pytest.fixture
def around():
    """Half a minute per frame: the away team scores after 10 minutes, and the game is stopped from 20 to 23."""
    clock = pd.DataFrame({"period": 1, "timestamp": 30.0 * np.arange(1, 91)}, index=range(1, 91))
    stopped = (clock["timestamp"] > 1200) & (clock["timestamp"] < 1380)
    state = pd.Series("open play", clock.index).mask(stopped, "stopped")
    context = pd.DataFrame([(1, 20, 600.0, "goal", "away", 0, 1), (1, 46, 1380.0, "long_stoppage", None, 0, 1),
                            (2, 95, 60.0, "goal", "home", 1, 1)],
                           columns=["period", "frame", "timestamp", "kind", "team", "home", "away"])
    return clock, context, state


def test_the_lanes_show_what_happens_to_each_team(ax, around):
    draw_lanes(ax, *around, period=1)
    goals = [line for line in ax.lines if line.get_marker() == "o" and len(line.get_xdata())]
    assert [(*line.get_xydata()[0], line.get_color()) for line in goals] == [(10, LANES["away"], COLORS["away"])]
    assert texts(ax) == ["0-1"]                                        # the goal of the other half is not here
    stop, = ax.patches
    assert (stop.get_x(), stop.get_x() + stop.get_width()) == (20, 23)
    assert "home is ahead" not in ax.get_legend_handles_labels()[1]


def test_the_colour_behind_the_lanes_shows_who_is_ahead(ax, around):
    clock, context, state = around
    score = pd.DataFrame({"home_state": np.where(clock.index < 20, "level", "behind")}, index=clock.index)
    draw_lanes(ax, clock, context, state, 1, score)
    assert [label for label in ax.get_legend_handles_labels()[1] if "ahead" in label or label == "level"] == [
        "level", "away is ahead"]
