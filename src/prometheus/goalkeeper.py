"""Goalkeeper metrics on the common schema (Day 12).

Days 5-6 measured the goalkeeper on the wide Metrica table
(first_days/metrics.py), one team and one half at a time. This module does the same on the common schema,
like shape.py: one row per frame for one team, the whole match in one go,
no loop over frames. Call it on normalize_direction(match, gk), so the
team's own goal line is at x = -52.5 in both halves:

  gk_goal_distance     straight-line distance from the goalkeeper to the
                       centre of his own goal, in meters (Day 5)
  gk_depth             the goalkeeper's distance from his own goal line,
                       along the pitch (Day 6); slightly below 0 = on the line
  last_defender_depth  the same distance for the deepest outfield player
  gk_gap               last_defender_depth - gk_depth: the space between the
                       goalkeeper and his last defender (negative = the
                       goalkeeper stands in front of him)
  last_defender        player_id of the deepest outfield player

A frame without a visible goalkeeper (or without outfield players) gets NaN
in those columns: missing data is never filled in (design rule 4).
"""
import numpy as np
import pandas as pd

from prometheus.shape import OWN_GOAL_X, outfield_rows


def goalkeeper_series(df, team, goalkeeper):
    """Return a DataFrame indexed by frame with one team's goalkeeper metrics."""
    rows = df[(df["team"] == team) & df["is_visible"]]
    by_frame = rows.groupby("frame")
    out = pd.DataFrame({
        "period": by_frame["period"].first(),
        "timestamp": by_frame["timestamp"].first(),
    })

    # The goalkeeper: one row per frame, indexed by frame. Assigning a column
    # matches rows by frame, so frames without him become NaN (not filled in).
    gk = rows[rows["player_id"] == goalkeeper].set_index("frame")
    out["gk_goal_distance"] = np.hypot(gk["x"] - OWN_GOAL_X, gk["y"])
    out["gk_depth"] = gk["x"] - OWN_GOAL_X

    # The last defender: in every frame, the row of the outfield player with
    # the smallest x (idxmin per frame returns that row's index label).
    players = outfield_rows(df, team, goalkeeper)
    deepest = players.loc[players.groupby("frame")["x"].idxmin()].set_index("frame")
    out["last_defender_depth"] = deepest["x"] - OWN_GOAL_X
    out["gk_gap"] = out["last_defender_depth"] - out["gk_depth"]
    out["last_defender"] = deepest["player_id"].astype(str)
    return out
