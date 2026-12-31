"""What could the list not see? (Day 37)

When the list of all changes (change_list.py) says nothing about some minutes, that can mean two things: nothing has
changed, or nobody could have seen it. A coach has to know which one. "No decision" is a good answer, silence is not.

So it is asked the other way round: if there had been a change, would it be in the list? That is known without any
change. The line through the minutes (steps.py) only has a new level when that is worth its price. And how much it is
worth depends on three things: how large the change is, how far the series strays anyway, and how much play is in view
before it and after it. A change right before the end of a half is never seen, and neither is one while too few players
are in the picture.

Two changes stand for all the others:

  a team drops back by DROP meters        both teams have to be in view
  a player goes WAY meters somewhere else  his whole team has to be in view

A change is in the list as soon as it is worth its price. But every match has its ups and downs, and they may hide a part
of it. So it only counts as seen when it would be worth TWICE the price. Then it is found in 9 of 10 real matches, no
matter how much is missing (checks/plot_blind.py).

  how_clear()    what a change would be worth, for every minute of a half in which it can come
  sight()        from when to when a change would be seen, in every half
"""
import numpy as np
import pandas as pd

from prometheus.changes import (BETWEEN, PLAYER_NOISE, PLAYER_PRICE, PRICE, in_front_of, metric_series, own_strays,
                                same_picture, since_last_change)
from prometheus.lasting import PHASES
from prometheus.normal_profile import MINUTE_NOISE, REMEMBERED, so_far
from prometheus.schema import TEAMS
from prometheus.steps import SHORTEST
from prometheus.time_windows import milliseconds

DROP = 5    # meters: a large change of a team
WAY = 15    # meters: from the back line on one side into midfield
TWICE = 2   # times the price


def how_clear(play, distances, price, remembered=0):
    """What a change would be worth, in times of its price: one number for 0, 1, 2 ... minutes of the half before it.

    play:       minutes x columns, the minutes of play that are in view
    distances:  how large the change is in every column, in usual distances of one minute of play
    remembered: minutes of play that the half before counts for, one number for each column
    """
    before = so_far(play)
    after, before = before[-1] - before, before + remembered
    with np.errstate(invalid="ignore"):  # 0 / 0: nothing in view, neither before nor after
        clear = (np.nan_to_num(before * after / (before + after)) * np.square(distances)).sum(axis=1) / price
    clear[max(len(play) - SHORTEST + 1, 0):] = 0          # what is over sooner than that is no change
    clear[:0 if np.any(remembered) else SHORTEST] = 0
    return clear


def of_a_team(phases, period):
    """how_clear() when one of both teams drops back: both see it, so the better one of the two counts. And how many minutes
    of open play there are, and in how many of them everybody is in view: (minutes, minutes).

    phases: from phase_tables()
    """
    clear = []
    for split in phases.values():
        values, play, view = metric_series(split, period)[BETWEEN]
        play, usual = same_picture(play, view), np.array([MINUTE_NOISE[phase][BETWEEN] for phase in PHASES])
        before = since_last_change(metric_series(split, period - 1), {})[BETWEEN] if (
            split[PHASES[0]]["period"] < period).any() else None
        first = before and in_front_of(view, before)
        clear.append(how_clear(play, DROP / usual / own_strays(values / usual, play), PRICE,
                               0 if first is None else first[1]))
    in_view, played = view.sum(axis=(0, 1))  # with the ball and without it, that is all of it for each of both teams
    return np.max(clear, axis=0), (played, in_view)


def of_a_player(rows, table, period):
    """The same when one player of a team goes to another place. It is not known in which direction.

    rows: {phase: rows of looks()}, table: any metric table of this match. It knows how long the halves are
    """
    looks, clock = [], table["timestamp"].groupby(table["period"]).max() / 60
    for half in clock.index[clock.index <= period]:
        borders = np.arange(np.ceil(clock[half]) + 1) + 0.5  # in between are the minutes, 1 is the first one
        looks.append(np.column_stack([np.histogram(np.ceil(
            milliseconds(one[one["period"] == half].drop_duplicates("frame")) / 60_000), borders)[0]
            for one in (rows[phase] for phase in PHASES)]) / 60)
    ahead_and_left = np.array([np.sqrt(np.mean(np.divide(WAY, PLAYER_NOISE[phase]) ** 2)) for phase in PHASES])
    return how_clear(looks[-1], ahead_and_left, PLAYER_PRICE,
                     np.minimum(looks[-2].sum(axis=0), REMEMBERED / 60) if len(looks) > 1 else 0)


def from_when_to_when(clear):
    """The minutes in which a change would be seen: (the first one, the last one), or None."""
    minutes = np.flatnonzero(clear >= TWICE)
    return (int(minutes[0]), int(minutes[-1])) if len(minutes) else None


def sight(phases, seen):
    """When would a change be in the list? One row for every half, and at all other times there is no decision.

    phases: from phase_tables(), seen: the rows of looks(), {(team, phase): rows}. With the tables of the first minutes
    it is what a live match can see so far

      team        from when to when a team that drops back by DROP meters is seen: (minute, minute), or None: never
      home, away  the same for a player of this team who goes WAY meters
      play        how many minutes of open play there are. While the ball is out of view, nobody knows whether it is one
      in_view     in how many of them all outfield players of both teams are in view
    """
    table, halves = phases[TEAMS[0]][PHASES[0]], {}
    for period in table["period"].unique():
        clear, (play, in_view) = of_a_team(phases, period)
        halves[int(period)] = {"team": from_when_to_when(clear)} | {
            team: from_when_to_when(of_a_player({phase: seen[team, phase] for phase in PHASES}, table, period))
            for team in TEAMS} | {"play": play, "in_view": in_view}
    return pd.DataFrame.from_dict(halves, orient="index", columns=["team", *TEAMS, "play", "in_view"])
