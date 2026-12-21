"""Goalkeeper metrics on the common schema (Day 12).

Days 5-6 measured the goalkeeper on the wide Metrica table (metrics.py), one
team and one half at a time. This module does the same on the common schema,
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

from shape import OWN_GOAL_X, outfield_rows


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


if __name__ == "__main__":
    import time

    from metrica_adapter import (AWAY_GK, AWAY_PATH, HOME_GK, HOME_PATH,
                                 load_tracking, to_common_schema)
    from metrics import get_outfield_players, goalkeeper_distance, last_defender_gap, own_goal_x
    from schema import normalize_direction

    COLUMNS = ["gk_goal_distance", "gk_depth", "last_defender_depth", "gk_gap"]

    print("Loading the match...", flush=True)
    wide = {"home": load_tracking(HOME_PATH), "away": load_tracking(AWAY_PATH)}
    match = to_common_schema(wide["home"], wide["away"])

    for team, gk in (("home", HOME_GK), ("away", AWAY_GK)):
        start = time.perf_counter()
        new = goalkeeper_series(normalize_direction(match, gk), team, gk)
        print(f"\n{team}: {len(new):,} frames in {time.perf_counter() - start:.1f} s")

        # Independent check: the old wide-table functions of Days 5-6, one half at a time.
        df = wide[team]
        players = get_outfield_players(df, gk)
        halves = []
        for period in (1, 2):
            half = df[df["Period"] == period]
            goal_x = own_goal_x(df, gk, period)
            old_half = last_defender_gap(half, gk, players, goal_x)
            old_half["gk_goal_distance"] = goalkeeper_distance(half, gk, goal_x)
            old_half.index = half["Frame"].to_numpy()
            halves.append(old_half)
        old = pd.concat(halves).rename(columns={"line_depth": "last_defender_depth", "gap": "gk_gap"})

        same_frames = new.index.equals(old.index)
        old = old.reindex(new.index)
        largest_diff = max((new[c] - old[c]).abs().max() for c in COLUMNS)
        same_values = all(np.allclose(new[c], old[c], rtol=0, atol=1e-9, equal_nan=True) for c in COLUMNS)
        names, old_names = new["last_defender"], old["last_defender"]
        same_names = ((names == old_names) | (names.isna() & old_names.isna())).all()
        print(f"Same as the old wide-table code in every frame: {same_frames and same_values and same_names} "
              f"(largest difference {largest_diff:.1e} m)")

        if team == "home":
            # The Day 5-6 numbers (first 60 s of period 1) must come out unchanged.
            first = new[(new["period"] == 1) & (new["timestamp"] <= 60)]
            print(f"Day 5-6 check, first 60 s: {len(first)} frames")
            for c in COLUMNS:
                print(f"  {c:<20} avg/min/max {first[c].mean():.2f} / {first[c].min():.2f} / {first[c].max():.2f}")
            shares = first["last_defender"].value_counts(normalize=True).round(2)
            print("  last defender (share of frames):", shares.to_dict())

        print("Average per half (phases mixed until Day 17):")
        print(new.groupby("period")[COLUMNS].mean().round(2).to_string())
        print("Frames without a visible goalkeeper:", int(new["gk_depth"].isna().sum()))