"""Time windows over the per-frame metrics (Day 13).

One frame is a snapshot: half a minute later the back line can be 40 m
further up. A window asks a calmer question: what was the average over the
last 1, 3 or 5 minutes? The rules, so that it also works in a live match:

  - only the past: the 5-minute value at 20:00 covers 15:00 to 20:00
  - a window never crosses half-time
  - missing frames are not filled in; when less than half of the window has
    data there is no answer (NaN) instead of a guess
  - with or without the ball (phases.py) a team spends only about a quarter of
    the time each, so there a tenth of the window is enough: 30 s in 5 minutes

What is in here:
  between()         the rows from one minute of a half to another
  window_means()    the averages for a whole recorded match in one go
  window_seconds()  how much play is behind each of them
  LiveWindow        the same average, fed frame by frame like a live match
  noise_floor()     how much the averages move in normal play; a change has
                    to be larger than this before it can mean anything
"""
import math
from collections import deque

import numpy as np
import pandas as pd

WINDOWS = (1, 3, 5)   # minutes
MIN_COVERAGE = 0.5    # share of the window that must have data
PHASE_COVERAGE = 0.1  # the same for the tables of phases.py
NOISE_SHARE = 0.95    # noise floor: 95% of the normal ups and downs are smaller


def frames_in(table, minutes):
    """Number of frames in a window (Metrica: 1 minute = 1500 frames)."""
    seconds_per_frame = table["timestamp"].diff().median()
    return round(minutes * 60 / seconds_per_frame)


def milliseconds(rows):
    """The clock in whole milliseconds, so that the edges of a window are exact (0.1 + 0.2 != 0.3 with floats)."""
    return (1000 * rows["timestamp"]).round().to_numpy()


def rows_until(clock, minutes):
    """How many rows there are up to these minutes. clock: from milliseconds(), of one half."""
    return np.searchsorted(clock, np.round(60_000 * np.asarray(minutes)), side="right")


def between(rows, begin, end):
    """The rows of one half after minute `begin` and up to minute `end`. rows: in time order, with a timestamp."""
    first, last = rows_until(milliseconds(rows), [begin, end])
    return rows.iloc[first:last]


def windows(table, columns, minutes, needed):
    """The last `minutes` at every frame, one half after the other: its frames, and its windows (pandas rolling)."""
    for _, half in table.groupby("period"):  # each half on its own: no window crosses half-time
        clock = pd.to_timedelta(milliseconds(half), unit="ms")
        yield half.index, half[columns].set_axis(clock).rolling(pd.Timedelta(minutes=minutes), min_periods=needed)


def window_means(table, columns, minutes, coverage=MIN_COVERAGE):
    """Average of each column over the last `minutes`, at every frame of the match."""
    needed = round(coverage * frames_in(table, minutes))
    return pd.concat([window.mean().set_axis(frames) for frames, window in windows(table, columns, minutes, needed)])


def window_seconds(table, minutes):
    """How many seconds of the last `minutes` count, at every frame. In a table of phases.py: seconds of that phase."""
    counts = pd.concat([window.count().set_axis(frames) for frames, window in windows(table, "n_players", minutes, 0)])
    return counts / frames_in(table, 1 / 60)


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


def noise_floor(table, columns, minutes, coverage=MIN_COVERAGE):
    """How large are the changes that normal play produces all the time?

    At every moment: the average of the last window minus the average of the
    window just before it. 95% of these differences are smaller than the
    returned value (one per column), so a smaller "change" proves nothing.
    """
    means = window_means(table, columns, minutes, coverage)
    before = means.groupby(table["period"]).shift(frames_in(table, minutes))
    both_full = table["timestamp"] >= 2 * minutes * 60  # two complete windows have been played
    return (means - before)[both_full].abs().quantile(NOISE_SHARE)
