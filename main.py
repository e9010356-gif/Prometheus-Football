"""Prometheus - entry point: one command runs the whole pipeline.

    python main.py

Load the match and its events, check both, measure both teams in every frame,
tell who has the ball and when the game is stopped, compare each team with and
without the ball in open play, and count passes, shots and goals. The next
steps (normal profile, deviation, change detection, report) will plug in here.
"""
import time

import pandas as pd

from prometheus.display import mmss
from prometheus.event_metrics import half_totals, pressing, score_timeline
from prometheus.metrica_adapter import AWAY_PATH, GOALKEEPERS, HOME_PATH, load_match
from prometheus.metrica_events import EVENTS_PATH, load_events
from prometheus.phases import balls_won, phase_tables, play_state
from prometheus.possession import team_in_possession
from prometheus.schema import BALL, attack_direction, turn, validate, validate_events
from prometheus.shape import OWN_GOAL_X
from prometheus.team_metrics import match_metrics
from prometheus.time_windows import PHASE_COVERAGE, frames_in, window_means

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
    "ball_distance": "Nearest player to the ball (m)",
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


def describe_play(state, owner, table):
    """Print how much of each half is really played, and who has the ball in open play."""
    for period, labels in state.groupby(table["period"]):
        minutes = labels.value_counts() / frames_in(table, 1)
        has_ball = owner[labels.index[labels == "open play"]].value_counts(normalize=True)
        print(f"  period {period}: open play {minutes.get('open play', 0):.1f} min "
              f"(home has the ball in {has_ball.get('home', 0):.0%} of it), "
              f"set pieces {minutes.get('set piece', 0):.1f} min, stopped {minutes.get('stopped', 0):.1f} min")


def phase_averages(phases):
    """One table for one team: the average of every metric with and without the ball, in each half."""
    return pd.DataFrame({f"{phase} P{period}": rows[list(SUMMARY)].mean()
                         for phase, table in phases.items()
                         for period, rows in table.groupby("period")}).rename(index=SUMMARY)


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
    owner = team_in_possession(match)
    state = play_state(match, GOALKEEPERS)
    phases = phase_tables(tables, owner, state)
    direction = {team: attack_direction(match, goalkeeper) for team, goalkeeper in GOALKEEPERS.items()}

    print("How much of the match is played, from the positions alone:")
    describe_play(state, owner, tables["home"])

    print("\nOpen play, average with and without the ball in each half (P1, P2), each team in its own view:")
    for team in phases:
        print(phase_averages(phases[team]).round(1).rename_axis(columns=team).to_string())

    print("\nBack line without the ball, average of the last 5 minutes:")
    for team in phases:
        table = phases[team]["without"]
        line = window_means(table, ["line_height"], 5, PHASE_COVERAGE)["line_height"]
        for word, frame in (("highest", line.idxmax()), ("deepest", line.idxmin())):
            moment = table.loc[frame]
            print(f"  {team} {word}: {line[frame]:.1f} m from own goal line "
                  f"at period {int(moment['period'])}, {mmss(moment['timestamp'])}")

    won = balls_won(match, owner, state)
    print("\nBalls won in open play:")
    for team in phases:
        place = turn(won, direction[team]).loc[won["team"] == team, "x"] - OWN_GOAL_X
        print(f"  {team}: {len(place)}, on average {place.mean():.1f} m from own goal line")

    print("\nPassing, shots and goals per half:")
    print(event_totals(events).to_string())

    print("\nPressing, first half -> second half, measured in two ways (both: smaller = harder):")
    for team in phases:
        ppda = pressing(turn(events, direction[team]), tables[team], owner, team)["ppda"]
        nearest = phases[team]["without"].groupby("period")["ball_distance"].mean()
        print(f"  {team}: opponents' passes per defensive action (PPDA) {ppda.iloc[0]:.1f} -> {ppda.iloc[-1]:.1f}, "
              f"nearest player to the ball {nearest.iloc[0]:.1f} -> {nearest.iloc[-1]:.1f} m")

    print("\nScore:")
    for goal in score_timeline(events).itertuples():
        scorer = f"own goal by {goal.player_id}" if goal.own_goal else goal.player_id
        print(f"  {goal.home}-{goal.away} at period {goal.period}, {mmss(goal.timestamp)}: {goal.team} ({scorer})")

    print(f"\nDone in {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
