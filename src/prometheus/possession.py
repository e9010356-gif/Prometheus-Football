"""Which team has the ball, in every frame (Day 16, with the touch since Day 18).

Only positions are used, no events. A camera or a phone (V1 to V3) will give
the positions of the players and the ball, but nobody there writes down who
passed to whom. The event data is only used to check the answers.

The rule in words:

  1. The ball is at a player's feet when he is the nearest player to it and
     not more than REACH away.
  2. A team gets the ball when it stays at its players' feet for HOLD seconds
     and one of them touches it: its speed or direction changes there. It is
     theirs from that touch on. A pass that flies past an opponent is gone much
     sooner, or it goes straight on, so he does not get the ball.
  3. The team keeps the ball until the other team gets it: also while a pass
     is in the air, and when an opponent only gets a foot in.
  4. After the ball was out of view for more than MAX_GAP (out of play, a goal,
     a whistle) everything starts again. The player who stands at the ball when
     it comes back has it at once: it is his throw-in or his free kick.
  5. No answer (NaN) while the ball is out of view, and when nobody has been
     near it for MAX_LOOSE seconds: the game has probably been stopped.

A live match gives the same answers, only HOLD seconds later: that is how long
it takes to be sure.
"""
import numpy as np
import pandas as pd

from prometheus.schema import BALL
from prometheus.time_windows import frames_in

# HOLD and TOUCH were chosen again on Day 27, with five Bundesliga matches: there the ball is really measured, and DFL
# has written down in every frame who has it. Before (0.4 s, 3 m/s) first-time passes and headers were missed: the rule
# agreed with DFL in 89.6% of the frames and found half of the balls that change hands. Now it is 92.2% and three
# quarters, and in both Metrica matches 98.0% of the frames that can be checked are right (before: 97.0 and 97.7%).
# Around these values little changes. But a camera that measures the ball half a meter wrong needs a longer time again
# (checks/plot_possession.py).
REACH = 1.5       # meters
HOLD = 0.2        # seconds
TOUCH = 4.0       # m/s: a touch changes the speed or the direction of the ball by at least this much
TOUCH_TIME = 0.2  # seconds before and after over which this change is measured
MAX_GAP = 1.0     # seconds
MAX_LOOSE = 5.0   # seconds

HOME, AWAY, NOBODY = 1, -1, 0
TEAM_NAMES = {HOME: "home", AWAY: "away"}


def nearest_distance(match, team):
    """Distance from the ball to the team's nearest player in every frame (the goalkeeper counts too)."""
    ball, players = (match.loc[(match["team"] == whose) & match["is_visible"], ["frame", "x", "y"]]
                     for whose in (BALL, team))
    ball = ball.set_index("frame")
    dx = players["x"] - players["frame"].map(ball["x"])  # every player row gets the ball of its own frame
    dy = players["y"] - players["frame"].map(ball["y"])
    return np.hypot(dx, dy).groupby(players["frame"]).min()


def path_change(ball):
    """How much the ball changes its speed and direction in every frame, in m/s; 0 = it goes straight on.

    The way it takes in the next TOUCH_TIME seconds is compared with the way it came.
    No value (NaN) where one of the two is not in view. ball: its rows, one per frame.
    """
    frames = frames_in(ball, TOUCH_TIME / 60)
    place = ball[["x", "y"]].where(ball["is_visible"])  # a guessed position proves nothing
    half = place.groupby(ball["period"])
    came, goes = place - half.shift(frames), half.shift(-frames) - place
    return np.hypot(goes["x"] - came["x"], goes["y"] - came["y"]) / TOUCH_TIME


def team_in_possession(match, touch=TOUCH):
    """Return "home", "away" or NaN (no answer) for every frame.

    touch: 0 turns that part of rule 2 off, to see what it is good for (checks/plot_possession.py).
    """
    ball = match[match["team"] == BALL].set_index("frame")  # one row per frame
    clock, seen, period = ball["timestamp"], ball["is_visible"], ball["period"]

    # Rule 1: at whose feet is the ball? Frames without a distance count as "far away".
    home = nearest_distance(match, "home").reindex(ball.index).fillna(np.inf)
    away = nearest_distance(match, "away").reindex(ball.index).fillna(np.inf)
    at_feet = pd.Series(NOBODY, index=ball.index)
    at_feet[(home <= REACH) & (home < away)] = HOME
    at_feet[(away <= REACH) & (away < home)] = AWAY

    # Rule 4: the ball comes back after a long gap (or appears for the first time in this half).
    last_seen = clock.where(seen).groupby(period).ffill().groupby(period).shift()
    comes_back = seen & ~(clock - last_seen <= MAX_GAP)

    # Rule 5: nobody has been near the ball for too long.
    last_near = clock.where(at_feet != NOBODY).groupby(comes_back.cumsum()).ffill()
    loose = clock - last_near > MAX_LOOSE

    # Both of them end a spell of play. cumsum() counts the starts, so every frame gets the number of its spell.
    spell = (comes_back | (loose & ~loose.shift(fill_value=False))).cumsum()

    # Rule 2: how long is each unbroken run at the same team's feet, and in which frames is the ball touched?
    # Where its path is not known, nothing shows that it only went past, so that counts as a touch.
    run = (comes_back | (at_feet != at_feet.shift())).cumsum()
    long_enough = run.groupby(run).transform("size") >= frames_in(ball, HOLD / 60)
    touched = ~(path_change(ball) < touch)
    gets_it = (at_feet != NOBODY) & ((long_enough & touched) | comes_back)

    # Rule 3: the last team that got the ball keeps it until the end of the spell.
    owner = at_feet.where(gets_it).groupby(spell).ffill()
    return owner.where(seen).map(TEAM_NAMES).rename("possession")
