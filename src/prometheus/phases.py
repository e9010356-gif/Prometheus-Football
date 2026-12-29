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
  balls_won()     where and when each team wins the ball in open play and keeps it
  turnovers()     every moment in which the ball changes hands in open play, and what
                  comes next (Day 18; the seconds around it: event_windows.py)
"""
import numpy as np
import pandas as pd

from prometheus.pitch import HALF_LENGTH, PENALTY_AREA_DEPTH, PENALTY_AREA_HALF_WIDTH
from prometheus.possession import MAX_GAP
from prometheus.schema import BALL, OPPONENT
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
CROWD_X = HALF_LENGTH - PENALTY_AREA_DEPTH - 1.5  # 34.5 m from the halfway line
CROWD_Y = PENALTY_AREA_HALF_WIDTH + 1.5           # 21.66 m from the middle of the pitch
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


def crowd_at_goal(match):
    """Share of the outfield players in or next to a penalty area (the fuller one), in every frame.

    Who is out of view does not stand there: the camera follows the ball, so it looks at a crowd around it.
    """
    outfield = match.loc[(match["team"] != BALL) & ~match["is_goalkeeper"], ["frame", "x", "y", "is_visible"]]
    here = outfield["is_visible"] & (outfield["y"].abs() < CROWD_Y)
    sides = pd.DataFrame({"left": here & (outfield["x"] < -CROWD_X), "right": here & (outfield["x"] > CROWD_X)})
    return sides.groupby(outfield["frame"]).mean().max(axis=1)  # the mean of True and False is a share


def play_state(match):
    """Return "open play", "set piece" or "stopped" for every frame."""
    ball = match[match["team"] == BALL].set_index("frame")  # one row per frame
    on = play_is_on(ball)
    goes_on = starts(on, ball["period"])
    crowd = crowd_at_goal(match).reindex(ball.index).fillna(0)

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
    So `missing` has a value in every frame of the phase, and `n_players` only
    where enough of the team is in view: that is the play that counts.
    """
    has_ball = owner.where(state == "open play")
    split = {}
    for team, table in tables.items():
        clock, metrics = table[["period", "timestamp"]], table.drop(columns=["period", "timestamp"])
        team_with_ball = has_ball.reindex(table.index)
        split[team] = {phase: clock.join(metrics.where(team_with_ball == side))
                       for phase, side in (("with", team), ("without", OPPONENT[team]))}
    return split


def spells(match, owner, state):
    """One row per spell: the time in which one team has the ball without a stoppage.

    period, frame, timestamp, team, x, y and state are taken from its first frame, `stretch`
    is the number of the play between two stoppages, `seconds` is how long the team has the ball.
    """
    ball = match[match["team"] == BALL].set_index("frame", drop=False)
    on = state != "stopped"
    rows = ball[["period", "frame", "timestamp", "x", "y"]].assign(
        team=owner, state=state, stretch=starts(on, ball["period"]).cumsum())
    rows = rows[on & owner.notna()]
    changes = (rows["team"] != rows["team"].shift()) | (rows["stretch"] != rows["stretch"].shift())
    by_spell = rows.groupby(changes.cumsum())
    lasted = by_spell["timestamp"].last() - by_spell["timestamp"].first()
    return by_spell.head(1).assign(seconds=lasted.to_numpy()).reset_index(drop=True)


def balls_won(match, owner, state):
    """One row per ball won in open play: period, frame, timestamp, team, and its place x, y.

    Won means: the game goes on, the opponents had the ball, now the team has it
    and keeps it for KEEPS seconds or longer. Two quick headers are no win.
    """
    every = spells(match, owner, state)
    kept = every[every["seconds"] >= KEEPS]
    won = (kept["team"] != kept["team"].shift()) & (kept["stretch"] == kept["stretch"].shift())
    in_open_play = kept["state"] == "open play"
    return kept.loc[won & in_open_play, ["period", "frame", "timestamp", "team", "x", "y"]].reset_index(drop=True)


def turnovers(match, owner, state):
    """One row per ball that changes hands in open play: when, where (x, y), who lost it, who won it, what came next.

    Lost means: a team had the ball for KEEPS seconds or longer, and then the
    opponents get it while the game goes on. Here they do not have to keep it:
    whether the ball comes straight back is one of the things we want to know.
    (balls_won() leaves out exactly these balls.)

      lasts  seconds until the next change
      then   that change: "won back" (the team that lost the ball has it again) or "stopped"
             (the game is stopped). Both are empty when the data ends before.
    """
    every = spells(match, owner, state)
    before, after = every.shift(), every.shift(-1)

    # A stretch of play ends with a stoppage. Inside of it, the next spell always belongs to the other team.
    ball = match[match["team"] == BALL].set_index("frame")
    next_stop = ball["timestamp"].where(state == "stopped").groupby(ball["period"]).bfill()
    comes_back = after["timestamp"].where(after["stretch"] == every["stretch"])
    until = comes_back.fillna(every["frame"].map(next_stop))
    then = pd.Series("won back", index=every.index).where(comes_back.notna(), "stopped").where(until.notna())

    changes_hands = (before["stretch"] == every["stretch"]) & (before["seconds"] >= KEEPS)
    table = every[["period", "frame", "timestamp", "x", "y"]].assign(
        lost_by=before["team"], won_by=every["team"], lasts=(until - every["timestamp"]).round(3), then=then)
    return table[changes_hands & (every["state"] == "open play")].reset_index(drop=True)
