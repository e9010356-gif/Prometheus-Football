"""Day 13: how much does every metric move in normal play?

For each metric and window length: 95% of the differences between one window
and the window just before it are smaller than the printed number. A change
has to be larger than this (or last long enough) before it means anything.
Phases are still mixed and dead balls are still in (Day 17).
"""
import pandas as pd

from prometheus.metrica_adapter import AWAY_PATH, GOALKEEPERS, HOME_PATH, load_match
from prometheus.team_metrics import match_metrics
from prometheus.time_windows import NOISE_SHARE, WINDOWS, noise_floor

COLUMNS = ["line_height", "line_opp_gap", "width", "depth", "stretch_index",
           "hull_area", "def_mid_gap", "mid_att_gap", "gk_depth"]

if __name__ == "__main__":
    print("Loading the match and computing every metric for both teams...", flush=True)
    tables = match_metrics(load_match(HOME_PATH, AWAY_PATH), GOALKEEPERS)

    # Is the noise a trembling measurement? No: a frame hardly differs from the
    # middle of its two neighbours. The ups and downs below are the game itself.
    x = tables["home"]["line_height"]
    jitter = (x - (x.shift(1) + x.shift(-1)) / 2).abs().quantile(NOISE_SHARE)
    print(f"Tracking jitter from frame to frame, home back line: {jitter * 100:.1f} cm")

    for team, table in tables.items():
        result = pd.DataFrame({"average": table[COLUMNS].mean()})
        for minutes in WINDOWS:
            result[f"{minutes} min"] = noise_floor(table, COLUMNS, minutes)
        print(f"\n{team} (m, hull_area in m^2):")
        print(result.round(1).to_string())
