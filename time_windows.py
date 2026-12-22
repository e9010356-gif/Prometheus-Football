"""Time windows over the per-frame metrics (Day 13).

One frame is a snapshot: half a minute later the back line can be 40 m
further up. A window asks a calmer question: what was the average over the
last 1, 3 or 5 minutes? The rules, so that it also works in a live match:

  - only the past: the 5-minute value at 20:00 covers 15:00 to 20:00
  - a window never crosses half-time
  - missing frames are not filled in; when less than half of the window has
    data there is no answer (NaN) instead of a guess

What is in here:
  window_means()  the averages for a whole recorded match in one go
  LiveWindow      the same average, fed frame by frame like a live match
  noise_floor()   how much the averages move in normal play; a change has
                  to be larger than this before it can mean anything
"""
import math
from collections import deque

import pandas as pd

WINDOWS = (1, 3, 5)   # minutes
MIN_COVERAGE = 0.5    # share of the window that must have data
NOISE_SHARE = 0.95    # noise floor: 95% of the normal ups and downs are smaller


def frames_in(table, minutes):
    """Number of frames in a window (Metrica: 1 minute = 1500 frames)."""
    seconds_per_frame = table["timestamp"].diff().median()
    return round(minutes * 60 / seconds_per_frame)


def window_means(table, columns, minutes):
    """Average of each column over the last `minutes`, at every frame of the match."""
    needed = round(MIN_COVERAGE * frames_in(table, minutes))
    halves = []
    for _, half in table.groupby("period"):  # each half on its own: no window crosses half-time
        # Whole milliseconds, so that window edges are exact (0.1 + 0.2 != 0.3 with floats).
        clock = pd.to_timedelta((half["timestamp"] * 1000).round(), unit="ms")
        rolling = half[columns].set_axis(clock).rolling(pd.Timedelta(minutes=minutes), min_periods=needed)
        halves.append(rolling.mean().set_axis(half.index))
    return pd.concat(halves)


class LiveWindow:
    """The same average for one metric, fed one frame at a time (one object per half)."""

    def __init__(self, minutes, needed):
        self.length = minutes * 60 * 1000  # in milliseconds
        self.needed = needed               # fewer values than this: no answer
        self.values = deque()              # (time, value) pairs, the oldest on the left
        self.total = 0.0

    def add(self, timestamp, value):
        """Take in the newest frame, drop what is now too old, return the average."""
        now = round(timestamp * 1000)
        if not math.isnan(value):
            self.values.append((now, value))
            self.total += value
        while self.values and self.values[0][0] <= now - self.length:
            self.total -= self.values.popleft()[1]
        if len(self.values) < self.needed:
            return math.nan
        return self.total / len(self.values)


def noise_floor(table, columns, minutes):
    """How large are the changes that normal play produces all the time?

    At every moment: the average of the last window minus the average of the
    window just before it. 95% of these differences are smaller than the
    returned value (one per column), so a smaller "change" proves nothing.
    """
    means = window_means(table, columns, minutes)
    before = means.groupby(table["period"]).shift(frames_in(table, minutes))
    both_full = table["timestamp"] >= 2 * minutes * 60  # two complete windows have been played
    return (means - before)[both_full].abs().quantile(NOISE_SHARE)


if __name__ == "__main__":
    import numpy as np

    from metrica_adapter import AWAY_GK, AWAY_PATH, HOME_GK, HOME_PATH, load_match
    from team_metrics import match_metrics

    COLUMNS = ["line_height", "line_opp_gap", "width", "depth", "stretch_index",
               "hull_area", "def_mid_gap", "mid_att_gap", "gk_depth"]

    print("Loading the match and computing every metric for both teams...", flush=True)
    match = load_match(HOME_PATH, AWAY_PATH)
    tables = match_metrics(match, {"home": HOME_GK, "away": AWAY_GK})
    home = tables["home"]

    # Check: play the match frame by frame, as if it were live. The averages must
    # be the same as the ones computed for the whole recorded match in one go.
    print(f"\nLive check, home back line, {len(home):,} frames one after the other:", flush=True)
    for minutes in WINDOWS:
        recorded = window_means(home, ["line_height"], minutes)["line_height"]
        needed = round(MIN_COVERAGE * frames_in(home, minutes))
        live = []
        for _, half in home.groupby("period"):
            window = LiveWindow(minutes, needed)
            for timestamp, value in zip(half["timestamp"], half["line_height"]):
                live.append(window.add(timestamp, value))
        same = np.allclose(live, recorded, rtol=0, atol=1e-9, equal_nan=True)
        print(f"  {minutes}-minute window: live = recorded in every frame: {same}")

    # Is the noise a trembling measurement? No: a frame hardly differs from the
    # middle of its two neighbours. The ups and downs below are the game itself.
    x = home["line_height"]
    jitter = (x - (x.shift(1) + x.shift(-1)) / 2).abs().quantile(NOISE_SHARE)
    print(f"\nTracking jitter from frame to frame, home back line: {jitter * 100:.1f} cm")

    print("\nNoise floor: a change from one window to the next has to be larger than this")
    for team, table in tables.items():
        result = pd.DataFrame({"average": table[COLUMNS].mean()})
        for minutes in WINDOWS:
            result[f"{minutes} min"] = noise_floor(table, COLUMNS, minutes)
        print(f"\n{team} (m, hull_area in m^2):")
        print(result.round(1).to_string())