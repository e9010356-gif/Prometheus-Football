"""Play the recorded match as if it were live, second by second, and time it.

A live system gets 25 new frames every second. Only those are measured (both
teams, every metric) and added to the 1-, 3- and 5-minute windows; nothing
is computed twice. It keeps up with the match as long as one second of play
takes less than one second to compute.

    python checks/play_live.py       plays the first 10 minutes
    python checks/play_live.py 47    plays the first 47 minutes
"""
import sys
import time

import numpy as np

from prometheus.display import mmss
from prometheus.metrica_adapter import AWAY_PATH, FPS, HOME_PATH, load_match
from prometheus.schema import TEAMS, attack_direction
from prometheus.team_metrics import match_metrics
from prometheus.time_windows import MIN_COVERAGE, WINDOWS, LiveWindow, window_means

METRICS = ["line_height", "line_opp_gap", "width", "depth", "stretch_index",
           "hull_area", "def_mid_gap", "mid_att_gap", "gk_depth"]


if __name__ == "__main__":
    minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 10
    print("Loading the recorded match...", flush=True)
    match = load_match(HOME_PATH, AWAY_PATH)
    match = match[(match["period"] == 1) & (match["timestamp"] <= minutes * 60)]
    second = ((match["timestamp"] * FPS).round().astype(int) - 1) // FPS  # 0 = the first second of play
    direction = {team: attack_direction(match[second == 0], team) for team in TEAMS}  # the same for the whole half

    windows = {(team, metric, length): LiveWindow(length, round(MIN_COVERAGE * length * 60 * FPS))
               for team in TEAMS for metric in METRICS for length in WINDOWS}
    latest = {}  # the newest average of every window
    took = []    # computing time of every second of play

    print("clock | back line, average of the last minute | computing time")
    for number, new_frames in match.groupby(second):
        start = time.perf_counter()
        for team, table in match_metrics(new_frames, direction).items():
            for metric in METRICS:
                for timestamp, value in zip(table["timestamp"], table[metric]):
                    for length in WINDOWS:
                        latest[team, metric, length] = windows[team, metric, length].add(timestamp, value)
        took.append(time.perf_counter() - start)

        if (number + 1) % 60 == 0:
            print(f"{mmss(number + 1)} | home {latest['home', 'line_height', 1]:4.1f} m, "
                  f"away {latest['away', 'line_height', 1]:4.1f} m | "
                  f"60 s of play in {sum(took[-60:]):.1f} s", flush=True)

    # The same minutes measured in one go must end with the same averages.
    recorded = match_metrics(match)
    same = all(np.isclose(latest[team, metric, length], window_means(recorded[team], [metric], length)[metric].iloc[-1],
                          rtol=0, atol=1e-9, equal_nan=True) for team, metric, length in latest)

    print(f"\n{mmss(len(took))} of play computed in {sum(took):.1f} s: "
          f"{len(took) / sum(took):.0f} times faster than the match itself")
    print(f"One second of play takes {np.mean(took):.3f} s on average (slowest {max(took):.2f} s)")
    print("Same averages as measuring the recording in one go:", same)
