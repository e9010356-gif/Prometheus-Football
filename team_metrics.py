"""All metrics of a match in one table per team (Day 13).

Everything after this (windows, phases, normal profile, change detection)
starts from the same table: one row per frame, one column per metric, each
team in its own view (own goal on the left, attacking to the right). The
table joins shape.py and goalkeeper.py and adds one metric that needs both
teams:

  line_opp_gap  distance along the pitch from the team's back line up to the
                centre of the opponents' outfield players, in meters.
                line_height tells where the back line is on the pitch, and
                that mostly follows the ball. line_opp_gap tells how far
                behind the play the line stays: smaller = the line has
                pushed up, larger = it has dropped off.
"""
from goalkeeper import goalkeeper_series
from schema import normalize_direction
from shape import OWN_GOAL_X, shape_series

OPPONENT = {"home": "away", "away": "home"}


def match_metrics(match, goalkeepers):
    """Return {"home": table, "away": table} with every metric in every frame.

    goalkeepers: {"home": player_id, "away": player_id}
    """
    tables = {}
    for team, goalkeeper in goalkeepers.items():
        view = normalize_direction(match, goalkeeper)  # this team attacks to the right
        shape = shape_series(view, team, goalkeeper)
        keeper = goalkeeper_series(view, team, goalkeeper)
        # Same frames in both tables, so join() puts them side by side (matched by frame).
        tables[team] = shape.join(keeper.drop(columns=["period", "timestamp"]))

    for team, table in tables.items():
        # The opponents' table is in their own view, turned by 180 degrees: their centre
        # at x is at -x for this team. Then measure it from this team's own goal line.
        opponents_centre = -tables[OPPONENT[team]]["centroid_x"] - OWN_GOAL_X
        table["line_opp_gap"] = opponents_centre - table["line_height"]
    return tables


if __name__ == "__main__":
    import time

    import numpy as np

    from metrica_adapter import AWAY_GK, AWAY_PATH, HOME_GK, HOME_PATH, load_match
    from shape import BACK_LINE, outfield_rows

    print("Loading the match and computing every metric for both teams...", flush=True)
    match = load_match(HOME_PATH, AWAY_PATH)
    goalkeepers = {"home": HOME_GK, "away": AWAY_GK}
    start = time.perf_counter()
    tables = match_metrics(match, goalkeepers)
    print(f"Done in {time.perf_counter() - start:.1f} s")

    for team, table in tables.items():
        opponent = OPPONENT[team]
        print(f"\n{team}: {len(table):,} frames, {len(table.columns)} columns")

        # Independent check of line_opp_gap, straight from the positions in this
        # team's view: average x of the opponents minus average x of the 4 deepest.
        view = normalize_direction(match, goalkeepers[team])
        own = outfield_rows(view, team, goalkeepers[team]).sort_values(["frame", "x"])
        back_x = own.groupby("frame").head(BACK_LINE).groupby("frame")["x"].mean()
        opponents_x = outfield_rows(view, opponent, goalkeepers[opponent]).groupby("frame")["x"].mean()
        same = np.allclose(table["line_opp_gap"], opponents_x - back_x, rtol=0, atol=1e-9)
        print("line_opp_gap, same as a second calculation from the positions in every frame:", same)

        print("Average per half (m):")
        print(table.groupby("period")[["line_height", "line_opp_gap"]].mean().round(2).to_string())