"""Numbers from the event table: passes, shots, goals and the score (Day 15), pressing (Day 17).

  half_totals()     passes, pass accuracy, shots and goals per team and half
  score_timeline()  one row per goal, with the score after it
  event_counts()    the same events frame by frame, next to the team metrics,
                    so that the 1-, 3- and 5-minute windows work on them too
  pressing()        PPDA: how many passes a team allows before it steps in
"""
import pandas as pd

from prometheus.team_metrics import OPPONENT
from prometheus.time_windows import frames_in

ON_TARGET = ("goal", "saved")

PRESS_FROM_X = -10.5  # 40% of the pitch from the own goal line: from here on lies the opponents' own 60%
JUST_BEFORE = 0.4     # seconds: who had the ball this long before a player stepped in?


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


def pressing_events(view, table, owner, team):
    """The events that pressing() counts: the opponents' passes, and the team's defensive actions against them.

    view:  the events with the team attacking to the right (schema.turn)
    table: the metric table of the team, for its frames and clock
    owner: who has the ball in every frame (possession.py)
    """
    zone = view[view["start_x"] > PRESS_FROM_X]
    passes = zone[(zone["team"] == OPPONENT[team]) & (zone["type"] == "pass")]

    takes_it = (zone["team"] == team) & (zone["type"] == "recovery") & zone["outcome"].isin(["interception", "tackle"])
    foul = (zone["team"] == OPPONENT[team]) & (zone["type"] == "fouled")  # written down for the player who was fouled
    actions = zone[takes_it | foul]
    before = owner.reindex(actions["frame"] - frames_in(table, JUST_BEFORE / 60))
    return passes, actions[before.to_numpy() == OPPONENT[team]]


def pressing(view, table, owner, team):
    """PPDA per half: passes the opponents can play per defensive action of the team. Low = it presses hard.

    Both are counted in the opponents' own 60% of the pitch. A defensive action
    is an interception, a tackle that wins the ball, or a foul, and only while
    the opponents have the ball: without that last rule every header back and
    forth would count as pressing.

    A half has only about 10 to 25 such actions, so this number is good for a half
    or a match. For the last 5 minutes there is ball_distance (team_metrics.py).
    """
    passes, actions = pressing_events(view, table, owner, team)
    halves = sorted(view["period"].unique())
    counted = pd.DataFrame({name: rows.groupby("period").size().reindex(halves, fill_value=0)
                            for name, rows in (("passes_allowed", passes), ("defensive_actions", actions))})
    ppda = counted["passes_allowed"] / counted["defensive_actions"]
    return counted.assign(ppda=ppda.where(counted["defensive_actions"] > 0))  # no action, no answer
