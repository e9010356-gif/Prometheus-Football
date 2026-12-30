"""When did it change, and did it take its time? Small series whose answers can be worked out on paper.

With one minute of play behind every value, a step of size d between a and b minutes brings the line nearer by
d² · a · b / (a + b). It has to be worth more than its price, 8.28 for one column.
"""
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from prometheus.steps import (DOUBT, GOES_ON, LUCK, SHORTEST, SLOW, TELL, as_columns, every_change, find_changes,
                              find_steps, usual_price)


def rows(steps):
    return [tuple(row) for row in steps[["minute", "earliest", "latest"]].itertuples(index=False)]


def a_step(before, after, size):
    return np.repeat([0.0, size], [before, after])


# ---------------------------------------------------------------- on paper

def test_what_a_step_costs():
    assert (LUCK, SHORTEST, DOUBT) == (0.004, 3, 7)
    assert usual_price(1) == pytest.approx(8.28, abs=0.005)
    # 5 minutes before and 5 after: 2.5 d². 1.8 brings 8.1, not enough, and 1.9 brings 9.0.
    assert rows(find_steps(a_step(5, 5, 1.8), np.ones(10))) == []
    assert rows(find_steps(a_step(5, 5, 1.8), np.ones(10), price=8)) == [(5, 3, 7)]
    assert [minute for minute, _, _ in rows(find_steps(a_step(5, 5, 1.9), np.ones(10)))] == [5]


def test_a_step_has_to_bring_more_than_its_price():
    values = np.repeat([0.0, 2.0], 5)                                     # d² · 25/10 = 10
    assert find_steps(values, np.ones(10), price=10).empty
    assert find_steps(values, np.ones(10), price=9.9)["minute"].tolist() == [5]
    six = np.repeat([0.0, 9.0], 3)                                        # no shorter half can have a step
    assert find_steps(six, np.ones(6))["minute"].tolist() == [3] and find_steps(six[:5], np.ones(5)).empty


def test_every_minute_can_have_a_price_of_its_own():
    # 10 minutes before and 10 after: 1.2² · 5 = 7.2. That is too little everywhere, but not where a step costs 7.
    values, prices = a_step(10, 10, 1.2), np.full(21, usual_price(1))
    assert find_steps(values, np.ones(20), prices).empty
    prices[10] = 7
    step, = find_steps(values, np.ones(20), prices).itertuples()
    assert step.minute == 10 and step.strength == pytest.approx(7.2)
    # One minute too early it brings less: one of eleven values is off, and that takes away 1.2² · 10 / 11.
    prices[9:11] = 5, 8
    step, = find_steps(values, np.ones(20), prices).itertuples()
    assert step.minute == 9 and step.strength == pytest.approx(7.2 - 1.44 * 10 / 11)
    assert step.earliest <= 9 < 10 < step.latest                            # the price says nothing about the moment
    # A larger step brings 3² · 5 = 45, and 8.2 less at that minute. When only this one is cheap, it is still possible.
    assert rows(find_steps(a_step(10, 10, 3), np.ones(20), np.where(np.arange(21) == 9, 20, 40))) == [(9, 8, 12)]
    # With the same price everywhere it is the search with one price.
    noise = np.random.default_rng(7).normal(size=40) + a_step(15, 25, 2)
    pd.testing.assert_frame_equal(find_steps(noise, np.ones(40), np.full(41, 6.0)), find_steps(noise, np.ones(40), 6))


def test_the_strength_is_what_a_step_brings():
    # 9 minutes before and 5 after: d² · 45/14. There and back, 10 and 5 and 10 minutes: every step alone d² · 50/15.
    assert find_steps(a_step(9, 5, 3), np.ones(14))["strength"].tolist() == pytest.approx([9 * 45 / 14])
    values = np.repeat([0.0, 4.0, 0.0], [10, 5, 10])
    assert find_steps(values, np.ones(25))["strength"].tolist() == pytest.approx([16 * 50 / 15] * 2)
    assert find_steps(values, np.ones(25) / 2)["strength"].tolist() == pytest.approx([8 * 50 / 15] * 2)
    # Up and down by 1 around both levels: that is left over with the step, too, and does not belong to it.
    waves = np.repeat([0.0, 5.0], 10) + np.tile([1.0, -1.0], 10)
    assert find_steps(waves, np.ones(20))["strength"].tolist() == pytest.approx([25 * 5])


def test_how_sure_the_moment_is():
    # Nine minutes and then five in another way. With the step one minute too early the second level has one value of
    # the old kind: the line is worse by d² · 5/6. Two minutes too early by d² · 10/7, three by d² · 15/8.
    # DOUBT is 7. (3² · 5/6 = 7.5, 2.8² · 5/6 = 6.5, 2.1² · 10/7 = 6.3, 1.9² · 15/8 = 6.8)
    for too_early, d in enumerate([3, 2.8, 2.1, 1.9]):
        step, = rows(find_steps(a_step(9, 5, d), np.ones(14)))
        assert step[:2] == (9, 9 - too_early)
        step, = rows(find_steps(a_step(5, 9, d), np.ones(14)))  # the same the other way round
        assert step[::2] == (5, 5 + too_early)


def test_a_level_shift_or_the_sign_changes_nothing():
    values = np.random.default_rng(1).normal(size=40) + a_step(22, 18, 3)
    expected = find_steps(values, np.ones(40))
    assert len(expected) == 1
    for other in (values + 20, -values, 5 - values):
        pd.testing.assert_frame_equal(find_steps(other, np.ones(40)), expected)


def test_there_and_back():
    values = np.repeat([0.0, 4.0, 0.0], [10, 5, 10])
    assert rows(find_steps(values, np.ones(25))) == [(10, 10, 10), (15, 15, 15)]


@pytest.mark.parametrize("lasts, found", [(2, []), (3, [10, 13]), (4, [10, 14])])
def test_what_is_over_soon_is_no_change(lasts, found):
    # Two steps cost 16.6. Two minutes alone would bring 3.5² · 2 · 20 / 22 = 22.3, but a level has at least three.
    values = np.repeat([0.0, 3.5, 0.0], [10, lasts, 10])
    assert find_steps(values, np.ones(len(values)))["minute"].tolist() == found
    assert find_steps(values, np.ones(len(values)), shortest=1)["minute"].tolist() == [10, 10 + lasts]


def test_a_step_needs_some_minutes_on_both_sides():
    for before in range(12):
        steps = find_steps(a_step(before, 11 - before, 100), np.ones(11))["minute"].tolist()
        if SHORTEST <= before <= 11 - SHORTEST:
            assert steps == [before]
        else:  # as near to it as it can be, or none when there is only one level
            assert steps == [] if before in (0, 11) else steps == [np.clip(before, SHORTEST, 11 - SHORTEST)]


@pytest.mark.parametrize("length", range(6))
def test_too_short_for_a_step(length):
    steps = find_steps(np.arange(length) * 100, np.ones(length))
    assert steps.empty and steps.columns.tolist() == ["minute", "earliest", "latest", "strength"]


# ---------------------------------------------------------------- how much play is behind a value

def test_a_minute_with_little_play_counts_little():
    # 5 minutes with half a minute of play each, before and after: 1.25 d². That is worth 8.28 from 2.57 on.
    play = np.full(10, 0.5)
    assert rows(find_steps(a_step(5, 5, 2.5), play)) == []
    assert len(find_steps(a_step(5, 5, 2.6), play)) == 1
    # One wild value with 6 seconds of play is no reason for anything, with a whole minute it is.
    values = np.zeros(30)
    values[12:15] = 5
    assert rows(find_steps(values, np.where(values > 0, 0.1, 1))) == []
    assert find_steps(values, np.ones(30))["minute"].tolist() == [12, 15]


@pytest.mark.parametrize("nothing", [np.nan, 0, 1000])
def test_a_minute_without_play_does_not_count(nothing):
    # The game is stopped from 10:00 to 14:00, and after that the team plays in another way. Nobody can say when in
    # these minutes that was decided.
    values, play = np.repeat([0, nothing, 4], [10, 4, 10]), np.repeat([1.0, 0, 1], [10, 4, 10])
    assert rows(find_steps(values, play)) == [(10, 10, 14)]


def test_a_missing_value_does_not_count():
    values = np.repeat([0, np.nan, 4], [10, 4, 10])  # there was play, but too few players were in view
    assert rows(find_steps(values, np.ones(24))) == [(10, 10, 14)]
    assert rows(find_steps(np.full(24, np.nan), np.ones(24))) == []


# ---------------------------------------------------------------- several columns

def test_columns_make_their_steps_together():
    # 10 minutes before and 10 after: 5 d² for each column. 1.2 brings 7.2, no column alone is worth 8.28.
    alone = a_step(10, 10, 1.2)
    assert rows(find_steps(alone, np.ones(20))) == []
    assert usual_price(3) == pytest.approx(13.3, abs=0.05)  # three of them have to bring more than one, and do: 21.6
    three = np.column_stack([alone, -alone, 7 + alone])
    assert find_steps(three, np.ones(20))["minute"].tolist() == [10]
    assert find_steps(pd.DataFrame(three), pd.Series(np.ones(20)))["minute"].tolist() == [10]
    # With two columns that stay level it is harder to find: 5 · 1.5² = 11.3.
    one_of_three = np.column_stack([a_step(10, 10, 1.5), np.zeros((20, 2))])
    assert rows(find_steps(one_of_three, np.ones(20))) == []
    assert find_steps(one_of_three[:, 0], np.ones(20))["minute"].tolist() == [10]


def test_every_column_can_have_play_of_its_own():
    # With and without the ball: never in the same minute, and the step is seen in both.
    with_ball = np.tile([1.0, 0], 10)
    values = np.column_stack([a_step(10, 10, 4), a_step(10, 10, -4)])
    play = np.column_stack([with_ball, 1 - with_ball])
    assert rows(find_steps(values, play)) == [(10, 10, 10)]
    values[play == 0] = np.nan
    assert rows(find_steps(values, play)) == [(10, 10, 10)]
    # From one column alone nobody can tell whether it was one minute earlier: it has no play there.
    assert rows(find_steps(values[:, 0], play[:, 0])) == [(9, 9, 10)]


# ---------------------------------------------------------------- the same in another way

def worth(values, play, borders, price):
    """What a line costs, one level after the other: the distances of all values, and the price of every step."""
    cost = price * (len(borders) - 2)
    for begin, end in zip(borders, borders[1:]):
        for column, weights in zip(values[begin:end].T, play[begin:end].T):
            if weights.sum():
                cost += (weights * (column - np.average(column, weights=weights)) ** 2).sum()
    return cost


def test_no_other_line_is_cheaper():
    rng = np.random.default_rng(2)
    found = 0
    for _ in range(60):
        length, columns = rng.integers(6, 14), rng.integers(1, 4)
        values = rng.normal(size=(length, columns)) + rng.normal(0, 3) * (np.arange(length) >= 6)[:, None]
        play = np.where(rng.random((length, columns)) < 0.2, 0, rng.random((length, columns)))
        price = usual_price(columns)
        every = {(0, *steps, length): None for count in range(5) for steps in combinations(range(length), count)
                 if all(b - a >= SHORTEST for a, b in zip((0, *steps), (*steps, length)))}
        cheapest = min(worth(values, play, line, price) for line in every)
        steps = find_steps(values, play)["minute"].tolist()
        assert worth(values, play, (0, *steps, length), price) == pytest.approx(cheapest)
        found += len(steps)
    assert found > 10


def test_ruptures_finds_the_same_steps():
    ruptures = pytest.importorskip("ruptures")  # pip install -e ".[dev]"

    class WithPlay(ruptures.base.BaseCost):
        """Its squared distances, but every value counts as much as its play. The signal has both, side by side."""
        model, min_size = "with play", 1

        def fit(self, signal):
            self.signal = signal
            self.values, self.play = np.hsplit(signal, 2)
            return self

        def error(self, begin, end):
            return worth(self.values, self.play, (begin, end), 0)

    rng = np.random.default_rng(3)
    counts = []
    for _ in range(80):
        length, columns = rng.integers(10, 50), rng.integers(1, 4)
        values = rng.normal(size=(length, columns))
        for begin in rng.integers(0, length, rng.integers(0, 4)):
            values[begin:] += rng.normal(0, 3, columns)
        play = rng.uniform(0.1, 1, (length, columns))
        search = ruptures.Pelt(custom_cost=WithPlay(), min_size=SHORTEST, jump=1).fit(np.hstack([values, play]))
        ours = find_steps(values, play)["minute"].tolist()
        assert [*ours, length] == search.predict(pen=usual_price(columns))
        counts.append(len(ours))
    assert set(counts) >= {0, 1, 2}


# ---------------------------------------------------------------- how good it is

def halves(rng, times, columns=1, size=0.0):
    """Made-up halves of 47 minutes with a step after 25: their steps. 16 s of play per minute, in 1 of 9 none."""
    for _ in range(times):
        play = np.where(rng.random(47) < 1 / 9, 0, rng.exponential(0.3, 47).clip(max=1))
        strays = rng.normal(size=(47, columns)) / np.sqrt(np.maximum(play, 1e-9))[:, None]
        yield find_steps(strays + a_step(25, 22, size)[:, None], play)


@pytest.mark.parametrize("columns", [1, 4, 20])
def test_nothing_changes(columns):
    rng = np.random.default_rng(4)
    assert 0.02 < np.mean([len(steps) > 0 for steps in halves(rng, 300, columns)]) < 0.09  # 1 of 20


@pytest.mark.parametrize("columns, size, share, off", [(1, 2, 0.81, 11), (1, 4, 1, 4), (4, 2, 1, 4)])
def test_a_step_is_found(columns, size, share, off):
    # share: how often. off: 9 of 10 of them are not farther from the true minute. And that one is among the possible.
    rng = np.random.default_rng(5)
    found = [steps.loc[(steps["minute"] - 25).abs().idxmin()] for steps in halves(rng, 150, columns, size)
             if len(steps)]
    assert len(found) / 150 == pytest.approx(share, abs=0.08)
    found = pd.DataFrame(found)
    assert (found["minute"] - 25).abs().quantile(0.9) <= off
    assert ((found["earliest"] <= 25) & (found["latest"] >= 25)).mean() > 0.93


# ---------------------------------------------------------------- a change may take its time (Day 31)

def a_slope(before, during, after, size):
    """Level, then always equally fast to the new level, and level again. One value per minute: its average."""
    way = np.clip((np.arange(before + during + after) + 0.5 - before) / during, 0, 1)
    return size * way


def only(changes):
    one, = changes
    return one


def test_a_step_is_a_change_that_takes_no_time():
    # 15 minutes before and 15 after: d² · 7.5.
    one = only(find_changes(a_step(15, 15, 4), np.ones(30)))
    assert (one.begin, one.end, one.minute, one.pace) == (15, 15, 15, "suddenly")
    assert one.strength == pytest.approx(16 * 7.5)
    assert find_changes(np.zeros(30), np.ones(30)) == []
    assert find_changes(a_step(15, 15, 1.05), np.ones(30)) == []                 # 8.27, and a change costs 8.28
    for before in (SHORTEST, 20 - SHORTEST):                                     # as near to both ends as it can be
        assert only(find_changes(a_step(before, 20 - before, 9), np.ones(20)))[:2] == (before, before)


@pytest.mark.parametrize("before, during, after", [(10, 10, 10), (5, 20, 5), (8, 13, 12), (12, 25, 0)])
def test_a_slope_is_found_from_its_first_to_its_last_minute(before, during, after):
    values = 7 - a_slope(before, during, after, 6)
    one = only(find_changes(values, np.ones(len(values))))
    assert (one.begin, one.end, one.pace) == (before, before + during, "little by little")
    assert one.minute == before + during / 2 and one.earliest <= one.minute <= one.latest
    assert one.strength == pytest.approx(((values - values.mean()) ** 2).sum())  # this line meets every value


def test_a_slow_change_can_be_too_small_for_a_step():
    # From minute 10 to the end, to a level that is 1.7 higher. The best step brings 10.0, and the slope 12.6.
    values = a_slope(10, 30, 0, 1.7)
    assert find_steps(values, np.ones(40), price=11).empty
    one = only(find_changes(values, np.ones(40), price=11))
    assert (one.begin, one.end) == (10, 40)
    assert find_changes(values, np.ones(40), price=12.7) == []


def test_a_large_slow_change_is_no_staircase():
    # With steps alone it takes four of them, and it is still one change.
    values = a_slope(10, 20, 10, 12)
    assert len(find_steps(values, np.ones(40))) == 4
    one = only(find_changes(values, np.ones(40)))
    assert (one.begin, one.end, one.pace) == (10, 30, "little by little")
    # But two steps with a long level between them stay two.
    stairs = np.repeat([0.0, 5, 10], [14, 14, 14])
    assert [(one.begin, one.end) for one in find_changes(stairs, np.ones(42))] == [(14, 14), (28, 28)]
    # With a short one it is cheaper to pay for one change, although the line does not meet all values then.
    stairs = np.repeat([0.0, 2, 4], [10, 6, 10])
    assert len(find_steps(stairs, np.ones(26))) == 2
    one = only(find_changes(stairs, np.ones(26)))
    assert (one.minute, one.pace) == (13, "little by little")


def test_sometimes_nobody_can_tell_how_fast_it_was():
    # The same change three times as large is clear in both cases.
    assert (SLOW, TELL) == (10, 4)
    for values, pace in ((a_step(15, 15, 1.3), "suddenly"), (a_slope(5, 20, 5, 1.6), "little by little")):
        assert only(find_changes(values, np.ones(30))).pace == ""
        assert only(find_changes(3 * values, np.ones(30))).pace == pace
    assert only(find_changes(a_step(5, 4, 9), np.ones(9))).pace == ""            # too short for a slow one


def test_a_change_that_has_just_begun_has_to_go_on():
    # Level for 20 minutes, and then up by 3 every minute.
    values = np.maximum(np.arange(26) + 0.5 - 20, 0) * 3
    assert GOES_ON == 5
    begin, end, _ = every_change(*as_columns(values[:24], np.ones(24)))
    assert (end == 24).any() and begin[end == 24].max() == 24 - GOES_ON          # the last minutes alone say nothing
    assert begin.min() == SHORTEST and end[end < 24].max() == 24 - SHORTEST
    one = only(find_changes(values, np.ones(26)))
    assert (one.begin, one.end) == (20, 26)


def test_each_of_several_changes_may_take_its_time():
    values = np.concatenate([a_slope(6, 12, 8, 8), 8 - a_step(3, 12, 8)])
    first, second = find_changes(values, np.ones(41))
    assert (first.begin, first.end, first.pace) == (6, 18, "little by little")
    assert (second.begin, second.end, second.pace) == (29, 29, "suddenly")
    assert second.strength == pytest.approx(8 ** 2 * 11 * 12 / 23)               # from the end of the first one on
    # Far ones do not reach over the change between them: the possible middles stay on their own side.
    assert first.latest < 29 and second.earliest > 18


def test_one_row_can_stand_for_a_whole_half():
    # The first row counts like four minutes. After it a step is possible at once, otherwise not before SHORTEST rows.
    values, play = np.array([0.0] + [3.0] * 20), np.array([4.0] + [1.0] * 20)
    assert only(find_changes(values, play, first=1))[:2] == (1, 1)
    assert only(find_changes(values, play, first=1)).strength == pytest.approx(9 * 4 * 20 / 24)
    assert only(find_changes(values, play)).begin == SHORTEST
    assert only(find_changes(values[:4], play[:4], first=1))[:2] == (1, 1)       # three minutes are enough then
    there_and_back = np.array([0.0] + [5.0] * 14 + [0.0] * 14)
    for price in (None, 60):  # with 60 only the line that makes its first step at once is worth two of them
        found = find_changes(there_and_back, np.array([4.0] + [1.0] * 28), price, first=1)
        assert [one[:2] for one in found] == [(1, 1), (15, 15)]


@pytest.mark.parametrize("length", range(6))
def test_too_short_for_any_change(length):
    assert find_changes(np.arange(length) * 100, np.ones(length)) == []


def test_every_change_is_the_best_line_of_its_kind():
    # The same with a library: weighted least squares for the way of the line, one change after the other.
    rng = np.random.default_rng(6)
    for columns in (1, 2):
        values = rng.normal(size=(14, columns)) + np.linspace(0, 3, 14)[:, None]
        play = np.where(rng.random((14, columns)) < 0.2, 0, rng.random((14, columns)))
        clock = np.arange(14) + 0.5
        for begin, end, nearer in zip(*every_change(values, play)):
            way = np.interp(clock, [begin, end], [0, 1]) if end > begin else (clock > begin).astype(float)
            better = 0
            for column, weight in zip(values.T, np.sqrt(play).T):
                level, line = (np.linalg.lstsq(weight[:, None] * np.column_stack(parts), weight * column)[0]
                               for parts in ([np.ones(14)], [np.ones(14), way]))
                off = [(weight ** 2 * (column - fit) ** 2).sum() for fit in (level[0], line[0] + line[1] * way)]
                better += off[0] - off[1]
            assert nearer == pytest.approx(better, abs=1e-9)


def test_a_missing_minute_does_not_count_in_a_slope():
    values, play = a_slope(8, 15, 7, 6), np.ones(30)
    play[[3, 12, 13, 25]] = 0
    values[[3, 12]], values[[13, 25]] = np.nan, 1000
    one = only(find_changes(values, play))
    assert (one.begin, one.end) == (8, 23)
    assert find_changes(np.full(30, np.nan), np.ones(30)) == []
