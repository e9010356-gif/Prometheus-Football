"""Numbers from the event table: passes, shots, goals and the score (Day 15).

  half_totals()     passes, pass accuracy, shots and goals per team and half
  score_timeline()  one row per goal, with the score after it
  event_counts()    the same events frame by frame, next to the team metrics,
                    so that the 1-, 3- and 5-minute windows work on them too
"""
import pandas as pd

from prometheus.team_metrics import OPPONENT

ON_TARGET = ("goal", "saved")


def score_timeline(events):
    """One row per goal in time order: when, for which team, by whom, and the score after it."""
    goals = events[events["outcome"] == "goal"]
    own_goal = goals["type"] == "own_goal"
    team = goals["team"].mask(own_goal, goals["team"].map(OPPONENT))  # an own goal counts for the other team
    return pd.DataFrame({
        "period": goals["period"],
        "frame": goals["frame"],
        "timestamp": goals["timestamp"],
        "team": team,
        "player_id": goals["player_id"],
        "own_goal": own_goal,
        "home": (team == "home").cumsum(),
        "away": (team == "away").cumsum(),
    }).reset_index(drop=True)


def half_totals(events):
    """One row per team and half: how many passes and shots, how many of them good, and the goals."""
    passes = events[events["type"] == "pass"]
    shots = events[events["type"] == "shot"]
    counted = {
        "passes": passes,
        "passes_complete": passes[passes["outcome"] == "complete"],
        "shots": shots,
        "shots_on_target": shots[shots["outcome"].isin(ON_TARGET)],
        "goals": score_timeline(events),
    }
    halves = pd.MultiIndex.from_product([["home", "away"], sorted(events["period"].unique())],
                                        names=["team", "period"])
    totals = pd.DataFrame({name: rows.groupby(["team", "period"]).size().reindex(halves, fill_value=0)
                           for name, rows in counted.items()})
    totals.insert(2, "pass_accuracy", 100 * totals["passes_complete"] / totals["passes"])
    return totals


def event_counts(events, table, team):
    """How many passes, completed passes and shots of the team start in each frame (almost always 0).

    table: the metric table of the same team. The counts get the same rows, so
    window_means() works on them: average per frame x frames per minute =
    passes per minute.
    """
    own = events[events["team"] == team]
    passes = own[own["type"] == "pass"]
    counted = {
        "passes": passes,
        "passes_complete": passes[passes["outcome"] == "complete"],
        "shots": own[own["type"] == "shot"],
    }
    return pd.DataFrame({name: rows.groupby("frame").size().reindex(table.index, fill_value=0)
                         for name, rows in counted.items()})
