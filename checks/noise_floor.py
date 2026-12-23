"""How much does every metric move in normal play? (Day 13, with and without the ball since Day 17)

For each metric and window length: 95% of the differences between one window
and the window just before it are smaller than the printed number. A change
has to be larger than this (or last long enough) before it means anything.

"all moments" mixes everything, stoppages too. The other two only look at
open play and have a quarter of the data each. Even so, the shape of the team
moves less there (stretch index, and the width without the ball), because it
is only compared with itself in the same situation. Where the back line stands
on the pitch does not become calmer: it follows the ball in both phases.
"""
import pandas as pd

from prometheus.metrica_adapter import AWAY_PATH, GOALKEEPERS, HOME_PATH, load_match
from prometheus.phases import phase_tables, play_state
from prometheus.possession import team_in_possession
from prometheus.team_metrics import match_metrics
from prometheus.time_windows import MIN_COVERAGE, NOISE_SHARE, PHASE_COVERAGE, WINDOWS, noise_floor

COLUMNS = ["line_height", "line_opp_gap", "width", "depth", "stretch_index",
           "hull_area", "def_mid_gap", "mid_att_gap", "gk_depth", "ball_distance"]

if __name__ == "__main__":
    print("Loading the match and computing every metric for both teams...", flush=True)
    match = load_match(HOME_PATH, AWAY_PATH)
    tables = match_metrics(match, GOALKEEPERS)
    phases = phase_tables(tables, team_in_possession(match), play_state(match, GOALKEEPERS))

    # Is the noise a trembling measurement? No: a frame hardly differs from the
    # middle of its two neighbours. The ups and downs below are the game itself.
    x = tables["home"]["line_height"]
    jitter = (x - (x.shift(1) + x.shift(-1)) / 2).abs().quantile(NOISE_SHARE)
    print(f"Tracking jitter from frame to frame, home back line: {jitter * 100:.1f} cm")

    for team, table in tables.items():
        result = {}
        for name, rows, coverage in (("all moments", table, MIN_COVERAGE),
                                     ("with the ball", phases[team]["with"], PHASE_COVERAGE),
                                     ("without the ball", phases[team]["without"], PHASE_COVERAGE)):
            result[name, "average"] = rows[COLUMNS].mean()
            for minutes in WINDOWS:
                result[name, f"{minutes} min"] = noise_floor(rows, COLUMNS, minutes, coverage)
        print(f"\n{team} (m, hull_area in m^2):")
        print(pd.DataFrame(result).round(1).to_string())
