"""Prometheus - entry point: one command runs the whole pipeline.

    python main.py

Load the match, check it, measure both teams in every frame, and average the
last minutes. The next steps (possession phases, normal profile, deviation,
change detection, report) will plug in here.
"""
import time

import pandas as pd

from prometheus.display import mmss
from prometheus.metrica_adapter import AWAY_PATH, GOALKEEPERS, HOME_PATH, load_match
from prometheus.schema import BALL, validate
from prometheus.team_metrics import match_metrics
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


def main():
    start = time.perf_counter()
    print("Loading the match...", flush=True)
    match = load_match(HOME_PATH, AWAY_PATH)
    validate(match)
    print(f"Common data format OK: {len(match):,} rows")
    describe(match)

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

    print(f"\nDone in {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
