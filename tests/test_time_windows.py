"""Windows: only the past, never over half-time, no guessing, the same live as recorded."""
import math

import numpy as np
import pandas as pd
import pytest

from prometheus.time_windows import (MIN_COVERAGE, LiveWindow, between, frames_in, noise_floor, window_means,
                                     window_seconds)


def two_halves(values, minutes=8, fps=25):
    """A table with one metric 'a' over two halves; values(seconds, period) gives the metric."""
    n = minutes * 60 * fps
    clock = np.tile(np.arange(1, n + 1) / fps, 2)
    period = np.repeat([1, 2], n)
    return pd.DataFrame({"period": period, "timestamp": clock, "a": values(clock, period)})


def play_live(table, minutes):
    """Feed the table to LiveWindow frame by frame, with a new window for each half."""
    averages = []
    for _, half in table.groupby("period"):
        window = LiveWindow(minutes, round(MIN_COVERAGE * frames_in(table, minutes)))
        averages += [window.add(t, value) for t, value in zip(half["timestamp"], half["a"])]
    return averages


def test_the_rows_between_two_minutes():
    table = two_halves(lambda seconds, period: seconds, minutes=3)
    half = table[table["period"] == 1]
    last = between(half, 1, 2)
    assert (last["timestamp"].iloc[0], last["timestamp"].iloc[-1], len(last)) == (60.04, 120, 1500)
    assert between(half, 0, 0).empty and between(half, 2.5, 9)["timestamp"].iloc[-1] == 180
    parts = pd.concat([between(half, minute, minute + 0.1) for minute in np.arange(30) / 10])
    pd.testing.assert_frame_equal(parts, half)  # no frame twice, none is lost, although 0.1 + 0.2 != 0.3


def test_the_window_looks_back_only():
    table = two_halves(lambda seconds, period: np.where(seconds > 240, 10.0, 0.0))  # jumps at 4:00
    means = window_means(table, ["a"], 1)["a"]
    at = {round(t, 2): m for t, m in zip(table["timestamp"][:12000], means[:12000])}
    assert at[240.0] == 0                   # not a second of the future is used
    assert at[270.0] == pytest.approx(5)    # half of the change after half a window
    assert at[300.0] == pytest.approx(10)   # all of it after a whole window


def test_no_window_crosses_half_time():
    table = two_halves(lambda seconds, period: np.where(period == 1, 1000.0, 1.0))
    means = window_means(table, ["a"], 3)["a"]
    assert means[table["period"] == 2].dropna().eq(1.0).all()


def test_no_answer_until_half_of_the_window_has_data():
    table = two_halves(lambda seconds, period: np.ones_like(seconds))
    first = window_means(table, ["a"], 5)["a"].first_valid_index()
    assert table.loc[first, "timestamp"] == pytest.approx(150)  # 2:30 of a 5-minute window


@pytest.mark.parametrize("fps", [25, 30])
@pytest.mark.parametrize("minutes", [1, 3, 5])
def test_live_gives_the_same_averages_with_holes_in_the_data(minutes, fps):
    rng = np.random.default_rng(minutes)
    table = two_halves(lambda seconds, period: rng.normal(40, 15, len(seconds)), fps=fps)
    table.loc[rng.random(len(table)) < 0.2, "a"] = np.nan  # single frames without a value
    table.loc[3000:7000, "a"] = np.nan                     # and a long hole
    table = table[rng.random(len(table)) > 0.1]            # and frames that are not there at all
    assert np.allclose(play_live(table, minutes), window_means(table, ["a"], minutes)["a"],
                       rtol=0, atol=1e-9, equal_nan=True)


def test_how_much_play_is_behind_a_window():
    table = two_halves(lambda seconds, period: np.ones_like(seconds))
    clock = table["timestamp"]
    plays = ((clock % 60 > 45) | (clock % 60 == 0)) & (clock <= 240)  # the last quarter of the first four minutes
    table["n_players"] = np.where(plays, 10.0, np.nan)
    seconds = window_seconds(table, 3)
    for period in (1, 2):                                             # the second half begins to count from 0
        at = seconds[table["period"] == period].set_axis(clock[table["period"] == period])
        assert at[[45.0, 50.0, 60.0, 120.0, 180.0, 230.0, 300.0, 420.0]].tolist() == [0, 5, 15, 30, 45, 45, 30, 0]


def test_noise_floor_of_known_series():
    flat = two_halves(lambda seconds, period: np.full_like(seconds, 7.0), minutes=12)
    drift = two_halves(lambda seconds, period: 0.3 * seconds / 60, minutes=12)
    assert noise_floor(flat, ["a"], 5)["a"] == pytest.approx(0)
    # A drift of 0.3 m per minute is only 1.5 m from one 5-minute window to the next.
    assert noise_floor(drift, ["a"], 5)["a"] == pytest.approx(1.5)


def test_a_missing_value_is_not_counted_as_zero():
    window = LiveWindow(minutes=1, needed=1)
    assert math.isnan(window.add(0.04, math.nan))
    assert window.add(0.08, 40.0) == 40.0
    assert window.add(0.12, math.nan) == 40.0
