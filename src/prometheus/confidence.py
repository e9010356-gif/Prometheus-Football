"""How sure can the system be? Guessed positions, players out of view, old data (Day 24), another view (Day 37).

"No decision" is better than a guess. So before anything is decided, four questions are asked:

  1. Was it measured? When a player is out of view, the data source draws a straight line across the gap. That is a
     good guess for a second or two and a bad one after that. So every guess gets a `confidence`: the chance that it
     is right to within RIGHT meters. When it is more likely wrong than right, the player counts as out of view.
  2. Was the team in view? A frame counts for a team when at most MISSING of its outfield players are out of view.
     A metric needs half of the play, and so does an answer (LEVELS).
  3. Is it still true? When nothing new has been seen for TOO_OLD seconds, the last answer is no news.
  4. Is it the same view as before? Somebody zooms in, and now a team is only complete in the picture when it stands
     close together. It has not closed up, but every average says so. So two parts of a match are only compared when
     everybody was in view for about the same share of the play in both (SAME_VIEW).

What is a high confidence worth? As long as the view stays the same, fewer players in it do not give more false alarms.
The score goes blind: a real change stays hidden. So the level tells how likely the system is to notice one. It was
measured with a change that is known: one team plays 5 m deeper from some minute on (checks/plot_confidence.py).

  filled_in()         how long is the gap in which a position was only filled in? 0 = measured
  guess_confidence()  how likely is a position in such a gap to be right?
  mark_guesses()      writes the answer into the common data format: `confidence` and `is_visible`
  level()             "high", "medium" or "low", or None: no decision
"""
import numpy as np
import pandas as pd

from prometheus.schema import BALL
from prometheus.time_windows import frames_in

STRAIGHT = 1.0  # seconds: nobody runs for so long without leaving a straight line by more than a few millimeters

# A line between two measured places, compared with where the players really were, in the open play of the two sample
# matches: how often it is right to within RIGHT meters, for gaps of this many seconds. Both matches say the same.
RIGHT = 1.0  # meter
GAP = (1, 2, 3, 4, 5, 6, 8, 10)
CHANCE = (1.0, 0.95, 0.76, 0.58, 0.44, 0.34, 0.22, 0.16)

MISSING = 1  # outfield players of a team
LEVELS = {   # an answer needs both: the share of the play in which the team is in view, and the seconds of that play
    "high": (0.9, 60),    # a team that drops by 5 m is noticed in 9 of 10 moments
    "medium": (0.7, 45),  # 3 of 4
    "low": (0.5, 30),     # 3 of 10. With less in view it is hardly ever noticed: no decision
}
ENOUGH_SEEN = LEVELS["low"][0]
# How much less, or more, may be in view: a share of the play. When a camera that shows the whole pitch begins to show
# 60 m of it, that costs a quarter, and the averages are hardly wrong (0.3 usual distances of one minute of play). With
# 50 m it is half of the play, and they are wrong by 1.0. And with the same camera all the time the last 5 minutes differ
# by more than this from the first 15 of a half in less than 1 of 100 cases, and by luck (Day 37, seven matches).
SAME_VIEW = 0.4
TOO_OLD = 120  # seconds: after a stoppage of 2 minutes the coach may have talked to his players (match_context.py)


# ---------------------------------------------------------------- positions that nobody measured

def near_the_line(begin, end, here):
    """Is a place on the straight line between two others, but for the rounding? Each is an array of x and one of y.

    In units of the last digit of the data. Rounding moves every point by up to half a unit in x and in y, so a drawn
    point is at most the square root of 2 beside the line. All distances are squared here, that is faster.
    """
    (way_x, way_y), (gone_x, gone_y) = end - begin, here - begin
    length, limit = way_x ** 2 + way_y ** 2, 2.0004  # a little more than 2: computers round, too
    beside = (way_x * gone_y - way_y * gone_x) ** 2 <= limit * length
    return np.where(length > 1.5 ** 2, beside, gone_x ** 2 + gone_y ** 2 <= limit)  # he stands still: no direction


def on_a_line(places, steps):
    """How long is the straight line on which a player goes? In steps, for every frame and player; 0 = on none.

    places: 2 (x and y) x frame x player, in units of the last digit of the data
    steps:  a shorter line does not count
    """
    # Which stretches of this length are straight? Every frame can be the first one of such a stretch. Hardly any of
    # them passes the middle, so only a few are left for the other steps.
    middle = steps // 2
    first, player = np.nonzero(
        near_the_line(places[:, :-steps], places[:, steps:], places[:, middle:middle - steps]))
    for every in (max(steps // 8, 1), 1):  # some of the steps first: whoever passes them is asked for all
        begin, end = places[:, first, player], places[:, first + steps, player]
        straight = np.ones(len(first), dtype=bool)
        for step in range(every, steps, every):
            straight &= near_the_line(begin, end, places[:, first + step, player])
        first, player = first[straight], player[straight]

    # Straight stretches that begin one frame after the other are one long line. At a bend there are none.
    order = np.lexsort((first, player))
    first, player = first[order], player[order]
    lines = np.flatnonzero((np.diff(first, prepend=-2) != 1) | (np.diff(player, prepend=-1) != 0))
    line = np.zeros(places.shape[1:], dtype=int)
    for one, stretches in zip(lines, np.diff(lines, append=len(first))):
        length = stretches - 1 + steps
        here = line[first[one]:first[one] + length + 1, player[one]]
        here[:] = np.maximum(here, length)
    return line


def filled_in(match, rounding, straight=STRAIGHT):
    """How long is the gap in which a position was only filled in? In seconds, one value per row; 0 = measured.

    match:    the common data format, at a steady frame rate
    rounding: the last digit of the data in meters, for x and for y
    straight: how many seconds on a line prove that it was drawn. The coarser the rounding, the longer: a real player
              does not leave a line by a centimeter as soon as by a millimeter

    A real player is never on a perfectly straight line, and every measurement shakes by some millimeters. So whoever
    stays on a line to the last digit for so long was drawn there. His speed may change a little: some gaps
    were filled in on the video picture, and there the far side of the pitch is smaller than the near side. Where two
    lines meet, somebody has looked: these are two gaps, not one.

    The ball is left out. In the sample data its whole path is drawn from one touch to the next, and a pass does go
    along a straight line.
    """
    seconds, ball = pd.Series(0.0, index=match.index), match["team"] == BALL
    period, frame = match["period"].to_numpy(), match["frame"].to_numpy()
    x, y = (match[side].to_numpy() / unit for side, unit in zip("xy", rounding))
    player, names = pd.factorize(match["player_id"])
    for half in np.unique(period):
        clock = match[ball & (period == half)].sort_values("frame")
        if len(clock) < 2:
            continue  # one frame is no path
        steps, rows = frames_in(clock, straight / 60), np.flatnonzero(~ball & (period == half))
        cell = frame[rows] - frame[rows].min(), player[rows]  # of every row, in a grid of frames and players
        places = np.full((2, cell[0].max() + 1, len(names)), np.nan)
        places[0][cell], places[1][cell] = x[rows], y[rows]
        seconds.iloc[rows] = on_a_line(places, steps)[cell] * straight / steps
    return seconds


def guess_confidence(gap):
    """The chance that a filled-in position is right to within RIGHT meters. gap: its length in seconds."""
    return np.interp(gap, GAP, CHANCE)


def mark_guesses(match, rounding, straight=STRAIGHT):
    """The same match, but every filled-in position says so. rounding, straight: as in filled_in().

    `confidence` becomes the chance that the position is right. A guess that is more likely wrong than right (a gap
    of more than about 4.6 s) is no longer `is_visible`: it stays in the table, but nothing is measured with it.
    """
    gap = filled_in(match, rounding, straight)
    confidence = match["confidence"].where(gap == 0, guess_confidence(gap))
    return match.assign(confidence=confidence, is_visible=match["is_visible"] & ((gap == 0) | (confidence >= 0.5)))


# ---------------------------------------------------------------- how sure is an answer?

def level(seen, seconds):
    """"high", "medium", "low", or None: no decision.

    seen:    the share of the play in which the team was in view
    seconds: how much play that is
    """
    return next((name for name, (share, play) in LEVELS.items() if seen >= share and seconds >= play), None)
