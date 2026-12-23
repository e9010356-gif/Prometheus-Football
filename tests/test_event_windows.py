"""Event windows: every value can be read off the clock of a small table."""
import numpy as np
import pandas as pd
import pytest

from prometheus.event_windows import MIN_EVENTS, around, average, change


def two_halves(fps=25, seconds=20):
    """Two halves. "a" goes up by 1 per second: 0, 1, 2, ... in the first half and 100, 101, ... in the second."""
    n = seconds * fps
    clock = np.tile(np.arange(1, n + 1) / fps, 2)
    period = np.repeat([1, 2], n)
    return pd.DataFrame({"period": period, "timestamp": clock, "a": clock + 100 * (period - 1), "b": 7.0},
                        index=pd.RangeIndex(1, 2 * n + 1, name="frame"))


def events(*moments, fps=25, seconds=20, numbers=None):
    """Events at (period, second), with the frame that belongs to them."""
    rows = [(period, (period - 1) * seconds * fps + round(second * fps)) for period, second in moments]
    return pd.DataFrame(rows, columns=["period", "frame"], index=numbers)


@pytest.mark.parametrize("fps", [25, 50])
def test_windows_are_lined_up_on_the_event(fps):
    windows = around(two_halves(fps), events((1, 5), (2, 8), fps=fps), ["a"], before=1, after=3)
    assert windows.index.names == ["event", "seconds"]
    assert len(windows) == 2 * (4 * fps + 1)
    assert windows["a"].loc[[(0, -1.0), (0, 0.0), (0, 3.0)]].tolist() == pytest.approx([4, 5, 8])
    assert windows["a"].loc[[(1, -1.0), (1, 0.0), (1, 3.0)]].tolist() == pytest.approx([107, 108, 111])


def test_only_the_asked_columns_and_the_numbers_of_the_events():
    windows = around(two_halves(), events((1, 5), (1, 9), numbers=[12, 40]), ["b", "a"], 0, 1)
    assert list(windows.columns) == ["b", "a"]
    assert windows.index.get_level_values("event").unique().tolist() == [12, 40]
    assert windows["b"].eq(7).all()


def test_a_window_ends_with_the_half():
    windows = around(two_halves(), events((1, 19), (2, 1)), ["a"], before=2, after=2)["a"]
    assert windows.loc[(0, 1.0)] == pytest.approx(20)       # the last frame of the first half
    assert windows.loc[0].loc[1.04:].isna().all()           # nothing from the second half
    assert windows.loc[1].loc[:-1.0].isna().all()           # nothing from the first half
    assert windows.loc[(1, -0.96)] == pytest.approx(100.04)


def test_a_window_ends_with_the_situation():
    windows = around(two_halves(), events((1, 5), (1, 6), (1, 7)), ["a"], 1, 4, lasts=[2.0, np.nan, 0.5])["a"]
    assert windows.loc[0].notna().sum() == 25 + 50          # before it, and up to 1.96 s
    assert windows.loc[0].loc[2.0:].isna().all()            # at 2.0 s the ball is back
    assert windows.loc[1].notna().all()                     # not over yet: everything counts
    assert windows.loc[2].last_valid_index() == pytest.approx(0.48)


def test_the_edge_of_a_situation_is_exact():
    frames = np.arange(1, 100)
    lasts = (3 + frames) / 25 - 3 / 25                      # as from two timestamps: 0.28 may come out as 0.28000000000000003
    windows = around(two_halves(), events(*[(1, 5)] * 99), ["a"], 0, 5, lasts)["a"]
    assert windows.groupby(level="event").count().tolist() == frames.tolist()


def test_missing_frames_stay_missing():
    table = two_halves().drop(index=[130, 131])             # 5.20 and 5.24 on the clock
    windows = around(table, events((1, 5)), ["a"], 0, 1)["a"].loc[0]
    assert windows.index[windows.isna()].tolist() == pytest.approx([0.2, 0.24])
    assert windows.loc[0.28] == pytest.approx(5.28)         # the rest is not shifted


def test_change_compares_every_event_with_its_own_start():
    follows = change(around(two_halves(), events((1, 5), (2, 8)), ["a", "b"], 1, 3))
    for event in (0, 1):
        assert follows["a"].loc[[(event, -1.0), (event, 0.0), (event, 2.0)]].tolist() == pytest.approx([-1, 0, 2])
    assert follows["b"].eq(0).all()


def test_no_start_no_change():
    table = two_halves()
    table.loc[125, "a"] = np.nan                            # not measured at the event itself
    follows = change(around(table, events((1, 5), (1, 9)), ["a"], 0, 1))["a"]
    assert follows.loc[0].isna().all() and follows.loc[1].notna().all()


def test_the_average_says_how_many_are_left_and_gives_no_answer_for_a_few():
    many = events(*[(1, 2 + i / 5) for i in range(MIN_EVENTS + 5)])
    lasts = [1.0] * 5 + [2.0] + [np.nan] * (MIN_EVENTS - 1)
    summary = average(around(two_halves(), many, ["a"], 0, 3, lasts))
    assert summary["events"].loc[[0, 0.96, 1.0, 1.96, 2.0]].tolist() == [15, 15, 10, 10, 9]
    assert summary["a"].loc[0] == pytest.approx(2 + 7 / 5)                   # the middle one of 15
    assert summary["a"].loc[1.0] == pytest.approx(2 + np.arange(5, 15).mean() / 5 + 1)
    assert summary["a"].loc[2.0:].isna().all()                               # nine events: no answer


def test_the_change_does_not_fall_for_the_events_that_end_early():
    # Ten high balls and ten low ones, nothing ever moves, but the high ones are over after 1 s.
    n = 20 * 25
    table = pd.DataFrame({"period": 1, "timestamp": np.arange(1, n + 1) / 25, "line": np.repeat([60.0, 20.0], n // 2)},
                         index=pd.RangeIndex(1, n + 1, name="frame"))
    balls = events(*[(1, 1 + i / 2) for i in range(10)], *[(1, 11 + i / 2) for i in range(10)])
    windows = around(table, balls, ["line"], 0, 2, lasts=[1.0] * 10 + [np.nan] * 10)
    assert average(windows)["line"].loc[[0, 2.0]].tolist() == [40, 20]       # looks like a drop of 20 m
    assert average(change(windows))["line"].loc[[0, 2.0]].tolist() == [0, 0]
