"""When did it change? The steps of a series (Day 29).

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

This is for sudden changes. A slow one becomes a staircase, and the moments of its steps mean nothing.

The library ruptures searches for the same line (its PELT), and the tests compare the two. The engine does without it:
its newest version is not made for Python 3.14 and later, and what matters here would have to be added anyway: how much
play is behind a minute, and how sure a moment is.
"""
import numpy as np
import pandas as pd
from scipy.special import chdtri

from prometheus.normal_profile import so_far

LUCK = 0.004  # how often a step at one given minute would be worth its price by luck. Then a series has a step in about
#               1 of 20 halves in which nothing changes (checks/plot_steps.py). Whoever looks at many series of a real
#               match needs a higher price: changes.py
SHORTEST = 3  # minutes from one step to the next: what is over sooner is hardly more than one long attack
DOUBT = 7     # a step may also have been where the line is only so much worse. 19 of 20 true moments are among these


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


def find_steps(values, play, price=None, shortest=SHORTEST):
    """The steps of a series: one row for each, in time order.

    values: one row per minute, its average in usual distances (divided by normal_profile.MINUTE_NOISE): when nothing
            changes, a full minute of play strays by about 1. With several columns they all make their steps together
    play:   how many minutes of play are behind each value, one column for all or one for each. Where nothing was
            played, or the value is missing (NaN), a minute does not count
    price:  how much better the line has to become with a step. None: usual_price()

      minute            so many minutes come before the step
      earliest, latest  the first and the last minute at which it may have been
      strength          how much worse the line would be without this step: more than the price
    """
    values, play = (np.asarray(part, dtype=float) for part in (values, play))
    values = values[:, None] if values.ndim == 1 else values
    play = np.where(np.isnan(values), 0, play[:, None] if play.ndim == 1 else play)
    values = np.nan_to_num(values)
    length, price = len(values), usual_price(values.shape[1]) if price is None else price
    apart = misfits(values, play)

    # The best line up to every minute: its cost, and where its last level begins. It is made of a best line that ends
    # earlier and one more level, so that no other line has to be tried.
    cost, level = apart[0].copy(), np.zeros(length + 1, dtype=int)
    for end in range(2 * shortest, length + 1):
        begins = slice(shortest, end - shortest + 1)
        costs = cost[begins] + apart[begins, end] + price
        if costs.min() < cost[end]:
            cost[end], level[end] = costs.min(), shortest + costs.argmin()

    borders = [length]
    while borders[0] > 0:
        borders.insert(0, level[borders[0]])
    steps = []
    for before, step, after in zip(borders, borders[1:], borders[2:]):
        others = np.arange(before + shortest, after - shortest + 1)
        costs = apart[before, others] + apart[others, after]
        possible = others[costs <= costs.min() + DOUBT]
        steps.append((step, possible[0], possible[-1], apart[before, after] - costs.min()))
    columns = [("minute", int), ("earliest", int), ("latest", int), ("strength", float)]
    return pd.DataFrame(np.array(steps, dtype=columns))
