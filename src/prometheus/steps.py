"""When did it change, and did it take its time? The steps of a series (Day 29), and its slow changes (Day 31).

lasting.py says that a team has changed, but not when: its first point comes some minutes after the change, and later
still when the change is small. To find the moment one has to look back at the whole half. There is one value per
minute, for example the width of a team, and through these values goes a line that stays level until it makes a step.
Every step is a change.

  1. The line has to be near the values. A minute with much play behind it pulls more than one with little.
  2. Every step has a price. With a step in every minute the line would meet all values and say nothing. So a step has
     to bring the line so much nearer to them that it is hardly luck.
  3. Of all lines the cheapest one is taken: distances and prices together.

A step also says how sure its moment is. When the line would be nearly as good with the step some minutes earlier or
later, then it may have been there, too.

  find_steps()    lines that are level and make steps: all changes come from one minute to the next
  find_changes()  a change may also take its time. Then the line slopes from one level to the other

Whether a change came suddenly or little by little often cannot be told: with little play behind every minute both
lines are about as good. Then it is not said.

The library ruptures searches for the same line (its PELT), and the tests compare the two. The engine does without it:
its newest version is not made for Python 3.14 and later, and what matters here would have to be added anyway: how much
play is behind a minute, and how sure a moment is.
"""
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.special import chdtri

from prometheus.normal_profile import so_far

LUCK = 0.004  # how often a step at one given minute would be worth its price by luck. Then a series has a step in about
#               1 of 20 halves in which nothing changes (checks/plot_steps.py). Whoever looks at many series of a real
#               match needs a higher price: changes.py
SHORTEST = 3  # minutes from one step to the next: what is over sooner is hardly more than one long attack
DOUBT = 7     # a step may also have been where the line is only so much worse. 19 of 20 true moments are among these
GOES_ON = 5   # minutes: a slow change that has not reached its new level yet has to go on for so long to be seen
SLOW = 10     # minutes from one level to the other: that is little by little
TELL = 4      # so much better the line has to be with a slow change, or with a step, to say which one it was. Of the
#               sudden changes 1 in 30 is called slow then, and of the slow ones 1 in 100 sudden (checks/plot_slow.py)
OF_A_STEP = [("minute", int), ("earliest", int), ("latest", int), ("strength", float)]  # the columns of find_steps()
NO_STEPS = pd.DataFrame(np.array([], dtype=OF_A_STEP))


def misfits(values, play):
    """How far the minutes between two moments are from one level, all squared distances together: [begin, end].

    When nothing changes, every value adds about 1.
    """
    sums = np.stack([so_far(part) for part in (play, play * values, play * values ** 2)])
    play, total, squares = sums[:, None] - sums[:, :, None]
    with np.errstate(divide="ignore", invalid="ignore"):  # 0 / 0: nothing was played
        return (squares - np.where(play > 0, total ** 2 / play, 0)).sum(axis=2)


def usual_price(columns):
    """The price of a step for a single series with so many columns."""
    return chdtri(columns, LUCK)


def as_columns(values, play):
    """Both as minutes x columns, and what is missing counts as not played."""
    values, play = (np.asarray(part, dtype=float) for part in (values, play))
    values = values[:, None] if values.ndim == 1 else values
    play = np.where(np.isnan(values), 0, play[:, None] if play.ndim == 1 else play)
    return np.nan_to_num(values), play


def cheapest_line(apart, price, shortest=SHORTEST, first=SHORTEST):
    """The minutes at which the cheapest line makes its steps, with 0 in front of them and the last minute at the end.

    apart: from misfits(); price: one for all steps, or one for every number of rows that come before a step
    first: how many rows have to come before the first step. One is enough when the first row stands for more than a
           minute (changes.py: the half before)
    """
    # The best line up to every minute: its cost, and where its last level begins. It is made of a best line that ends
    # earlier and one more level, so that no other line has to be tried.
    length = len(apart) - 1
    cost, level, prices = apart[0].copy(), np.zeros(length + 1, dtype=int), np.broadcast_to(price, length + 1)
    for end in range(first + shortest, length + 1):
        begins = slice(first, end - shortest + 1)
        costs = cost[begins] + apart[begins, end] + prices[begins]
        cheapest = costs.argmin()
        if costs[cheapest] < cost[end]:
            cost[end], level[end] = costs[cheapest], first + cheapest

    borders = [length]
    while borders[0] > 0:
        borders.insert(0, int(level[borders[0]]))
    return borders


def find_steps(values, play, price=None, shortest=SHORTEST):
    """The steps of a series: one row for each, in time order.

    values: one row per minute, its average in usual distances (divided by normal_profile.MINUTE_NOISE): when nothing
            changes, a full minute of play strays by about 1. With several columns they all make their steps together
    play:   how many minutes of play are behind each value, one column for all or one for each. Where nothing was
            played, or the value is missing (NaN), a minute does not count
    price:  how much better the line has to become with a step. None: usual_price(). It can also be another one in every
            minute: one price for each number of minutes that come before the step, from 0 to all of them

      minute            so many minutes come before the step
      earliest, latest  the first and the last minute at which it may have been
      strength          how much worse the line would be without this step: more than the price
    """
    values, play = as_columns(values, play)
    return steps_in(misfits(values, play), usual_price(values.shape[1]) if price is None else price, shortest, shortest)


def steps_in(apart, price, shortest=SHORTEST, first=SHORTEST):
    """The same when the misfits are known already, for whoever asks with several prices. first: from cheapest_line()"""
    borders, steps = cheapest_line(apart, price, shortest, first), []
    if len(borders) == 2:
        return NO_STEPS
    for before, step, after in zip(borders, borders[1:], borders[2:]):
        others = np.arange(before + shortest if before else first, after - shortest + 1)
        costs, own = apart[before, others] + apart[others, after], apart[before, step] + apart[step, after]
        possible = others[costs <= own + DOUBT]
        steps.append((step, possible[0], possible[-1], apart[before, after] - own))
    return pd.DataFrame(np.array(steps, dtype=OF_A_STEP))


class Change(NamedTuple):
    """One change of a series, sudden or slow. All times are minutes."""
    begin: int       # from here on the line leaves its level
    end: int         # and here it is at the new one. Both are the same when a step is the best line
    minute: float    # the middle: half of the change has happened
    earliest: float  # where this middle may also have been, because another change would be nearly as good
    latest: float
    pace: str        # "suddenly", "little by little", or "" when nobody can tell
    strength: float  # how much worse the line would be without this change: more than the price


def every_change(values, play, shortest=SHORTEST, first=SHORTEST):
    """How much nearer to the values is a line with one change in it than a level one? For every possible change.

    values, play: from as_columns(). Returns three arrays with one entry for every change:

      begin, end  from minute `begin` on the line leaves its level, always equally fast, and at minute `end` it is at
                  the new one. When both are the same, that is a step. When `end` is the last minute, it may still go on
      nearer      by how much all squared distances together become smaller
    """
    length, clock = len(values), np.arange(len(values))[:, None] + 0.5  # the middle of every minute
    begin, end = np.triu_indices(length + 1)
    possible = (begin >= first) & (begin <= length - shortest) & (
        (end <= length - shortest) | ((end == length) & (length - begin >= GOES_ON)))
    begin, end = begin[possible], end[possible]
    minutes, moments, squares, total, turned = (
        so_far(part) for part in (play, play * clock, play * clock ** 2, play * values, play * values * clock))

    def while_it_changes(sums):
        return sums[end] - sums[begin]

    def after_it(sums):
        return sums[-1] - sums[end]

    # The way of the line: 0 before the change, 1 after it, and in between always equally fast from 0 to 1. Three sums
    # over all minutes: of the way, of its square, and of the way times the value.
    start, lasts = begin[:, None], np.maximum(end - begin, 1)[:, None]
    way = (while_it_changes(moments) - start * while_it_changes(minutes)) / lasts + after_it(minutes)
    way_squared = ((while_it_changes(squares) - 2 * start * while_it_changes(moments)
                    + start ** 2 * while_it_changes(minutes)) / lasts ** 2 + after_it(minutes))
    with_values = (while_it_changes(turned) - start * while_it_changes(total)) / lasts + after_it(total)
    # The best line of this kind (least squares) is so much nearer than the best level one:
    with np.errstate(divide="ignore", invalid="ignore"):  # 0 / 0: nothing was played
        spread = way_squared - way ** 2 / minutes[-1]
        pull = with_values - way * total[-1] / minutes[-1]
        nearer = np.where(spread > 1e-9, pull ** 2 / spread, 0).sum(axis=1)
    return begin, end, nearer


def find_changes(values, play, price=None, first=SHORTEST):
    """The changes of a series, sudden or slow: a list of Change, in time order.

    The arguments are those of find_steps(); first: from cheapest_line().

    It begins with the cheapest line that only makes steps. When there is none, the series may still have one slow
    change. And a large slow change looks like a staircase, so two steps in a row become one change when that is cheaper.
    """
    values, play = as_columns(values, play)
    price = usual_price(values.shape[1]) if price is None else price
    if len(values) < first + SHORTEST:
        return []

    def between(a, b):
        """Every change between two minutes: begin, end, nearer."""
        begin, end, nearer = every_change(values[a:b], play[a:b], first=SHORTEST if a else first)
        return a + begin, a + end, nearer

    apart, number = misfits(values, play), 1
    steps = cheapest_line(apart, price, first=first)
    while number < len(steps) - 2:
        a, one, two, b = steps[number - 1:number + 3]
        begin, end, nearer = between(a, b)
        if apart[a, b] - nearer.max() < apart[a, one] + apart[one, two] + apart[two, b] + price:
            steps[number:number + 2] = [int(begin[nearer.argmax()] + end[nearer.argmax()]) // 2]
            number = 1
        else:
            number += 1

    changes = []
    for step, b in zip(steps[1:], steps[2:] or steps[1:]):  # without any step: once, for all minutes
        begin, end, nearer = between(min(changes[-1].end, step - SHORTEST) if changes else 0, b)
        if len(steps) == 2 and nearer.max() <= price:
            break
        best, possible, lasts, middle = nearer.argmax(), nearer >= nearer.max() - DOUBT, end - begin, (begin + end) / 2
        slow = nearer[lasts >= SLOW]
        better = slow.max() - nearer[lasts == 0].max() if len(slow) else 0  # with a slow change than with a step
        changes.append(Change(
            int(begin[best]), int(end[best]), float(middle[best]), float(middle[possible].min()),
            float(middle[possible].max()),
            "little by little" if better > TELL else "suddenly" if better < -TELL else "", float(nearer[best])))
    return changes
