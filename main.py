"""Prometheus - entry point: one command runs the whole pipeline.

    python main.py

Load the match and its events, check both, measure both teams in every frame,
average the last minutes, tell who has the ball, and count passes, shots and
goals. The next steps (possession phases without dead balls, normal profile,
deviation, change detection, report) will plug in here.
"""
import time

import pandas as pd

from prometheus.display import mmss
from prometheus.event_metrics import half_totals, score_timeline
from prometheus.metrica_adapter import AWAY_PATH, GOALKEEPERS, HOME_PATH, load_match
from prometheus.metrica_events import EVENTS_PATH, load_events
from prometheus.possession import team_in_possession
from prometheus.schema import BALL, validate, validate_events
from prometheus.team_metrics import OPPONENT, match_metrics
from prometheus.time_windows import window_means

SUMMARY = {  # column -> name in the printed table
    "line_height": "Back line from own goal line (m)",
    "line_opp_gap": "Back line to opponents' centre (m)",
    "def_mid_gap": "Back line to midfield (m)",
    "mid_att_gap": "Midfield to attack (m)",
    "depth": "Depth (m)",
    "width": "Width (m)",
    "stretch_index": "Stretch index (m)",
    "hull_area": "Hull area (m2)",
    "gk_depth": "Goalkeeper from own goal line (m)",
}
EVENT_SUMMARY = {
    "passes": "Passes",
    "pass_accuracy": "Passes completed (%)",
    "shots": "Shots",
    "shots_on_target": "Shots on target",
    "goals": "Goals",
}


def describe(match):
    """Print how long each half is and how often the ball is visible."""
    for period, rows in match.groupby("period"):
        ball = rows[rows["team"] == BALL]  # one ball row per frame
        print(f"  period {period}: {mmss(rows['timestamp'].max())}, {len(ball):,} frames, "
              f"ball visible in {ball['is_visible'].mean():.0%} of them")


def half_averages(tables):
    """One table for both teams: the average of every metric in each half."""
    halves = {team: table.groupby("period")[list(SUMMARY)].mean().T for team, table in tables.items()}
    summary = pd.concat(halves, axis=1).rename(index=SUMMARY)
    summary.columns = [f"{team} P{period}" for team, period in summary.columns]
    return summary


def with_and_without_ball(tables, owner):
    """One table for both teams: the average of every metric while the team has the ball, and while the opponents do."""
    summary = {}
    for team, table in tables.items():
        has_ball = owner.reindex(table.index)
        summary[f"{team} with"] = table.loc[has_ball == team, list(SUMMARY)].mean()
        summary[f"{team} without"] = table.loc[has_ball == OPPONENT[team], list(SUMMARY)].mean()
    return pd.DataFrame(summary).rename(index=SUMMARY)


def event_totals(events):
    """One table for both teams: passes, shots and goals in each half."""
    summary = half_totals(events)[list(EVENT_SUMMARY)].round().astype(int).T.rename(index=EVENT_SUMMARY)
    summary.columns = [f"{team} P{period}" for team, period in summary.columns]
    return summary


def main():
    start = time.perf_counter()
    print("Loading the match...", flush=True)
    match = load_match(HOME_PATH, AWAY_PATH)
    validate(match)
    print(f"Common data format OK: {len(match):,} rows")
    describe(match)
    events = load_events(EVENTS_PATH, match)
    validate_events(events)
    print(f"Common event format OK: {len(events):,} events")

    print("\nMeasuring both teams in every frame...", flush=True)
    tables = match_metrics(match, GOALKEEPERS)
    print("Average per half (P1, P2), each team in its own view:")
    print(half_averages(tables).round(1).to_string())

    print("\nBack line, average of the last 5 minutes:")
    for team, table in tables.items():
        line = window_means(table, ["line_height"], 5)["line_height"]
        for word, frame in (("highest", line.idxmax()), ("deepest", line.idxmin())):
            moment = table.loc[frame]
            print(f"  {team} {word}: {line[frame]:.1f} m from own goal line "
                  f"at period {int(moment['period'])}, {mmss(moment['timestamp'])}")

    print("\nWho has the ball, from the positions alone:")
    owner = team_in_possession(match)
    for period, answers in owner.groupby(tables["home"]["period"]):
        share = answers.value_counts(normalize=True)  # of the time that somebody has it
        print(f"  period {period}: home {share['home']:.0%}, away {share['away']:.0%}")
    print("Average with and without the ball (stoppages with the ball in view still included):")
    print(with_and_without_ball(tables, owner).round(1).to_string())

    print("\nPasses, shots and goals per half:")
    print(event_totals(events).to_string())

    print("\nScore:")
    for goal in score_timeline(events).itertuples():
        scorer = f"own goal by {goal.player_id}" if goal.own_goal else goal.player_id
        print(f"  {goal.home}-{goal.away} at period {goal.period}, {mmss(goal.timestamp)}: {goal.team} ({scorer})")

    print(f"\nDone in {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
