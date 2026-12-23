"""Open play, set pieces and stoppages, and each team with and without the ball (Day 17).

possession.py tells which team has the ball. That is not enough to learn how a
team plays: for almost half of a match the game is stopped, and at a corner
both teams crowd into one penalty area. So every frame first gets one of three
labels, again from the positions alone, without events:

  "stopped"    The ball is out of view for more than MAX_GAP, or it has not
               left a square of LIES_IN x LIES_IN for LIES_FOR (a foul, an
               injury, a goalkeeper who holds it). The game goes on when the
               ball is kicked: when it moves faster than KICK. Until then a
               goalkeeper may walk to his goal kick with it.
  "set piece"  The game goes on while more than half of the outfield players
               stand in or next to one penalty area: a corner, a penalty, a
               free kick near the goal. It is over when only a quarter of them
               are left there.
  "open play"  Everything else.

A live match gives the same labels LIES_FOR seconds later: that is how long it
takes to be sure that the ball lies still.

  play_state()    the label of every frame
  phase_tables()  the metric tables of both teams, split into the moments with
                  and without the ball; only open play is left in them
  balls_won()     where and when each team wins the ball in open play
"""
import numpy as np
import pandas as pd

from prometheus.possession import MAX_GAP
from prometheus.schema import BALL
from prometheus.team_metrics import OPPONENT
from prometheus.time_windows import frames_in

# The exact values matter little: with 3.5 to 5 m/s, 4 to 6 m and 7 to 10 s, about 99% of the
# frames or more keep their label in both sample matches.
KICK = 4.0       # m/s: the slowest restart of the two matches has 4.1, a walk with the ball 1 to 3
KICK_TIME = 0.4  # seconds over which this speed is measured
LIES_IN = 5.0    # meters
LIES_FOR = 8.0   # seconds
LIES_SEEN = 0.8  # the ball must be in view for this share of that time

# In or next to a penalty area: 1.5 m wider than the area itself on all sides, because at a
# penalty the players have to wait outside.
CROWD_X = 34.5   # meters from the halfway line (the area begins at 36.0)
CROWD_Y = 21.66  # meters from the middle of the pitch (it ends at 20.16)
CROWDED = 1 / 2  # share of all outfield players: a set piece begins above this ...
EMPTY = 1 / 4    # ... and is over at this

KEEPS = 3.0      # seconds: a ball is won when the team then has it for at least this long


def ball_lies(ball):
    """True in all frames of a time in which the ball stays in a small square for LIES_FOR seconds or longer."""
    frames = frames_in(ball, LIES_FOR / 60)
    halves = []
    for _, half in ball.groupby("period"):
        place = half[["x", "y"]].where(half["is_visible"])  # a guessed position proves nothing
        window = place.rolling(frames, min_periods=round(LIES_SEEN * frames))
        small = (window.max() - window.min() <= LIES_IN).all(axis=1)  # known in the last frame of that time ...
        halves.append(small[::-1].rolling(frames, min_periods=1).max()[::-1] > 0)  # ... but true in all of them
    return pd.concat(halves)


def play_is_on(ball):
    """True while the game goes on, False while it is stopped. ball: its rows, one per frame."""
    clock, seen, period = ball["timestamp"], ball["is_visible"], ball["period"]
    last_seen = clock.where(seen).groupby(period).ffill()
    next_seen = clock.where(seen).groupby(period).bfill()
    out_of_view = ~seen & ~(next_seen - last_seen <= MAX_GAP)  # also when it never comes back

    place = ball[["x", "y"]].where(seen)
    way = place.groupby(period).shift(-frames_in(ball, KICK_TIME / 60)) - place
    kicked = np.hypot(way["x"], way["y"]) > KICK * KICK_TIME

    # Put a mark in the frames where something is certain; it holds until the next mark.
    mark = pd.Series(np.nan, index=ball.index)
    mark[kicked] = 1.0
    mark[out_of_view | ball_lies(ball)] = 0.0
    return mark.groupby(period).ffill() == 1  # no mark yet: the half has not been kicked off


def starts(on, period):
    """True in the first frame of play after every stoppage (and of every half)."""
    return on & (~on.shift(fill_value=False) | (period != period.shift()))


def crowd_at_goal(match, goalkeepers):
    """Share of the visible outfield players in or next to a penalty area (the fuller one), in every frame."""
    outfield = match[match["is_visible"] & (match["team"] != BALL) & ~match["player_id"].isin(goalkeepers.values())]
    here = outfield["y"].abs() < CROWD_Y
    left = (here & (outfield["x"] < -CROWD_X)).groupby(outfield["frame"]).mean()  # mean of True/False = share
    right = (here & (outfield["x"] > CROWD_X)).groupby(outfield["frame"]).mean()
    return np.maximum(left, right)


def play_state(match, goalkeepers):
    """Return "open play", "set piece" or "stopped" for every frame.

    goalkeepers: {"home": player_id, "away": player_id}
    """
    ball = match[match["team"] == BALL].set_index("frame")  # one row per frame
    on = play_is_on(ball)
    goes_on = starts(on, ball["period"])
    crowd = crowd_at_goal(match, goalkeepers).reindex(ball.index).fillna(0)

    # Marks again: a set piece can only begin when the game goes on, and it is over when the area empties.
    mark = pd.Series(np.nan, index=ball.index)
    mark[crowd <= EMPTY] = 0.0
    mark[goes_on] = (crowd[goes_on] > CROWDED).astype(float)
    set_piece = mark.ffill() == 1

    state = pd.Series("open play", index=ball.index, name="state")
    state[set_piece] = "set piece"
    state[~on] = "stopped"
    return state


def phase_tables(tables, owner, state):
    """Split the metric tables: {"home": {"with": table, "without": table}, "away": ...}.

    tables: from match_metrics(), owner: from team_in_possession(), state: from play_state()

    "with" keeps the open play in which the team has the ball, "without" the open
    play in which the opponents have it. All other frames stay in the table but
    are empty (NaN). The windows skip empty frames, so they work as before.
    """
    has_ball = owner.where(state == "open play")
    split = {}
    for team, table in tables.items():
        clock, metrics = table[["period", "timestamp"]], table.drop(columns=["period", "timestamp"])
        team_with_ball = has_ball.reindex(table.index)
        split[team] = {phase: clock.join(metrics.where(team_with_ball == side))
                       for phase, side in (("with", team), ("without", OPPONENT[team]))}
    return split


def balls_won(match, owner, state):
    """One row per ball won in open play: period, frame, timestamp, team, and its place x, y.

    Won means: the game goes on, the opponents had the ball, now the team has it
    and keeps it for KEEPS seconds or longer. Two quick headers are no win.
    """
    ball = match[match["team"] == BALL].set_index("frame", drop=False)
    on = state != "stopped"
    stretch = starts(on, ball["period"]).cumsum()  # the play between two stoppages gets one number
    rows = ball[["period", "frame", "timestamp", "x", "y"]].assign(team=owner, stretch=stretch)
    rows = rows[on & owner.notna()]

    # One spell = the time in which one team has the ball without a stoppage.
    changes = (rows["team"] != rows["team"].shift()) | (rows["stretch"] != rows["stretch"].shift())
    spells = rows.groupby(changes.cumsum())
    first = spells.head(1).reset_index(drop=True)
    long_enough = (spells["timestamp"].last() - spells["timestamp"].first() >= KEEPS).to_numpy()

    kept = first[long_enough]
    won = (kept["team"] != kept["team"].shift()) & (kept["stretch"] == kept["stretch"].shift())
    in_open_play = state.reindex(kept["frame"]).to_numpy() == "open play"
    return kept.loc[won & in_open_play, ["period", "frame", "timestamp", "team", "x", "y"]].reset_index(drop=True)
