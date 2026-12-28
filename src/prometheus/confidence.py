"""How sure can the system be? Guessed positions, players out of view, old data (Day 24).

"No decision" is better than a guess. So before anything is decided, three questions are asked:

  1. Was it measured? When a player is out of view, the data source draws a straight line across the gap. That is a
     good guess for a second or two and a bad one after that. So every guess gets a `confidence`: the chance that it
     is right to within RIGHT meters. When it is more likely wrong than right, the player counts as out of view.
  2. Was the team in view? A frame counts for a team when at most MISSING of its outfield players are out of view.
     A metric needs half of the play, and so does an answer (LEVELS).
  3. Is it still true? When nothing new has been seen for TOO_OLD seconds, the last answer is no news.

What is a high confidence worth? When players are missing, the score does not give more false alarms. It goes blind:
a real change stays hidden. So the level tells how likely the system is to notice one. It was measured with a change
that is known: one team plays 5 m deeper from some minute on (checks/plot_confidence.py).

  filled_in()         how long is the gap in which a position was only filled in? 0 = measured
  guess_confidence()  how likely is a position in such a gap to be right?
  mark_guesses()      writes the answer into the common data format: `confidence` and `is_visible`
  level()             "high", "medium" or "low", or None: no decision
"""
import math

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
TOO_OLD = 120  # seconds: after a stoppage of 2 minutes the coach may have talked to his players (match_context.py)


# ---------------------------------------------------------------- positions that nobody measured

def beside_the_line(begin, end, here):
    """How far is a place from the straight line between two others? All of them are (..., 2) arrays."""
    way, gone = end - begin, here - begin
    length = np.hypot(way[..., 0], way[..., 1])
    with np.errstate(divide="ignore", invalid="ignore"):
        beside = np.abs(way[..., 0] * gone[..., 1] - way[..., 1] * gone[..., 0]) / length
    return np.where(length > 1.5, beside, np.hypot(gone[..., 0], gone[..., 1]))  # he stands still: no direction


def on_a_line(places, steps):
    """How long is the straight line on which a player goes? In steps, for every frame and player; 0 = on none.

    places: frame x player x 2, in units of the last digit of the data. Rounding moves every point by up to half a
            unit in x and in y, so a drawn point is at most 1.42 units (the square root of 2) beside the line.
    steps:  a shorter line does not count
    """
    # Which stretches of this length are straight? Every frame can be the first one of such a stretch. Hardly any of
    # them passes the middle, so only a few are left for the other steps.
    limit, middle = 1.0001 * math.sqrt(2), steps // 2
    first, player = np.nonzero(
        beside_the_line(places[:-steps], places[steps:], places[middle:middle - steps]) <= limit)
    for step in set(range(1, steps)) - {middle}:
        stays = beside_the_line(*(places[first + later, player] for later in (0, steps, step))) <= limit
        first, player = first[stays], player[stays]

    # Straight stretches that begin one frame after the other are one long line. At a bend there are none.
    straight = np.zeros((max(len(places) - steps, 0) + 1, places.shape[1]), dtype=bool)  # one empty row at the end
    straight[first, player] = True
    begins = straight & ~np.roll(straight, 1, axis=0)
    number = np.where(straight, begins.T.cumsum().reshape(straight.T.shape).T, 0)
    length = (np.bincount(number.ravel()) - 1 + steps)[number] * straight
    line = np.zeros(places.shape[:2], dtype=int)
    for step in range(min(steps + 1, len(places))):
        line[step:step + len(length) - 1] = np.maximum(line[step:step + len(length) - 1], length[:-1])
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
    seconds = pd.Series(0.0, index=match.index)
    clock = match[match["team"] == BALL].groupby("period")
    for period, half in match[match["team"] != BALL].groupby("period"):
        if len(clock.get_group(period)) < 2:
            continue  # one frame is no path
        steps = frames_in(clock.get_group(period), straight / 60)
        frames, row = np.unique(half["frame"], return_inverse=True)
        column, names = pd.factorize(half["player_id"])
        places = np.full((len(frames), len(names), 2), np.nan)
        places[row, column] = half[["x", "y"]].to_numpy() / rounding

        seconds[half.index] = on_a_line(places, steps)[row, column] * straight / steps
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
