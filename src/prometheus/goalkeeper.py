"""The goalkeeper: who he is, and where he stands (Day 12, any number of goalkeepers since Day 21).

  time_at_the_back()   how often every player is the deepest one of his team
  find_goalkeepers()   which rows are a goalkeeper, for data that does not tell
  goalkeeper_series()  his metrics in every frame

The metrics are measured on the common schema like those of shape.py: one row per frame for one team,
the whole match in one go, no loop over frames. Call it on normalize_direction(match, team), so the
team's own goal line is at x = -52.5 in both halves:

  gk_goal_distance     straight-line distance from the goalkeeper to the centre of his own goal, in meters
  gk_depth             the goalkeeper's distance from his own goal line, along the pitch (slightly below
                       0 = on the line)
  last_defender_depth  the same distance for the deepest outfield player
  gk_gap               last_defender_depth - gk_depth: the space between the goalkeeper and his last
                       defender (negative = the goalkeeper stands in front of him)
  last_defender        player_id of the deepest outfield player

A frame without a visible goalkeeper (or without outfield players) gets NaN in those columns: missing
data is never filled in (design rule 4).
"""
import numpy as np
import pandas as pd

from prometheus.schema import BALL
from prometheus.shape import OWN_GOAL_X, by_frame

LOOKS = 5000  # frames, spread evenly over the match: more of them do not change who stands at the back


def time_at_the_back(match):
    """For what share of his time is a player the deepest one of his team? One value per team, half and player.

    Guessed positions count here. A goalkeeper is often out of view while the ball is far away, and the question is
    only who stands behind the others.
    """
    frames = np.sort(match["frame"].unique())
    seen = match[match["frame"].isin(frames[::max(1, len(frames) // LOOKS)])]
    seen = seen[seen["x"].notna() & (seen["team"] != BALL)]
    team, half = seen["team"], seen["period"]
    together = seen["x"].groupby([team, seen["frame"]], observed=True)
    left, right, centre = (together.transform(which) for which in ("min", "max", "mean"))

    # Which end of the team is the back? The goalkeeper is far away from everybody else, so the back is
    # the end that is farther from the centre. Below 0: that is the left end.
    back = (left + right - 2 * centre).groupby([team, half], observed=True).transform("mean")
    deepest = seen["x"] == left.where(back < 0, right)
    return deepest.groupby([team, half, seen["player_id"]], observed=True).mean()


def find_goalkeepers(match):
    """Who is a goalkeeper? True or False for every row, from the positions alone.

    The goalkeeper stands behind all his teammates nearly all the time: 97 to 99% of it in the two sample
    matches, and no other player more than 1.4% (checks/plot_goalkeeper.py). So a goalkeeper is whoever is
    the deepest player of his team for more than half of his own time on the pitch, each half on its own.
    Then it does not matter how many there are: a substitute goalkeeper is found in the same way.

    In a live match the answer is right 2 s after the kick-off. It needs data with the whole team in view,
    and it does not find an outfield player who has to go in goal during a half.
    """
    share, found = time_at_the_back(match), pd.Series(False, index=match.index)
    for _, period, player in share.index[share > 0.5]:
        found |= (match["period"] == period) & (match["player_id"] == player)
    return found


def goalkeeper_series(df, team):
    """Return a DataFrame indexed by frame with one team's goalkeeper metrics."""
    rows = df[(df["team"] == team) & df["is_visible"]]
    order, begins, _ = by_frame(rows)
    out = rows[["frame", "period", "timestamp"]].iloc[order[begins]].set_index("frame")

    # The goalkeeper: one row per frame, indexed by frame. Assigning a column
    # matches rows by frame, so frames without him become NaN (not filled in).
    keeper = deepest_rows(rows[rows["is_goalkeeper"]])
    out["gk_goal_distance"] = np.hypot(keeper["x"] - OWN_GOAL_X, keeper["y"])
    out["gk_depth"] = keeper["x"] - OWN_GOAL_X

    last_defender = deepest_rows(rows[~rows["is_goalkeeper"]])
    out["last_defender_depth"] = last_defender["x"] - OWN_GOAL_X
    out["gk_gap"] = out["last_defender_depth"] - out["gk_depth"]
    out["last_defender"] = last_defender["player_id"].astype(str)
    return out


def deepest_rows(players):
    """The row of the deepest player in every frame, indexed by frame.

    Two goalkeepers can be there for a moment, when one comes on for the other. Then the one nearer to the goal counts.
    """
    players = players[["frame", "player_id", "x", "y"]].reset_index(drop=True)
    # idxmin per frame returns the index label of the row with the smallest x, here its number.
    return players.iloc[players.groupby("frame")["x"].idxmin()].set_index("frame")
