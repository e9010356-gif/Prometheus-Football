"""When does a team change, and what? (Day 30)

steps.py finds the steps of one series. Here it gets the real ones, with one value per minute of a half:

  team_changes()  every metric of a team: its width, the gaps between its lines, how near it is to the ball ...
  player_moves()  where every player stands, measured from the centre of his team

With the ball and without it are two columns of the same series. They are made of different minutes of play, so when
both make a step at the same time, that is two proofs of one change. It finds small changes much sooner than looking at
one of them alone.

A real series is wilder than a made-up one, and two things make up for that (own_distances):

  1. Every series strays in its own way. The tables for all teams are where it begins. But two minutes in a row should
     be alike, and how much they differ tells how far this very series strays.
  2. A wild minute is pulled in. The ball flies over everybody, and for a minute nobody is near it: that is no change.

And whoever looks at so many series finds a step in one of them by luck. So the prices are far higher here than for a
single series. They come from the seven matches, shuffled so that nothing can have changed in them (shuffle.py). There a
team makes a step in 1 match of 41 and a player in 1 of 50 when a live match asks again after every minute. When the
halves are over, any step at all is found in 1 match of 54 (checks/plot_changes.py).

  metric_series(), player_series()  one half of a match -> one row per minute
  metric_steps(), place_steps()     the steps of one of these series
"""
import numpy as np
import pandas as pd

from prometheus.lasting import PHASES, REASONS
from prometheus.normal_profile import METRICS, MINUTE_NOISE, Play
from prometheus.places import FROM_CENTRE
from prometheus.steps import find_steps
from prometheus.time_windows import milliseconds, rows_until

PRICE = 34         # of a step in a metric of a team
PLAYER_PRICE = 97  # and in the place of a player. Players swap places all the time, and then they swap back
# How far the average place of a player in one minute of play usually strays, in meters: (ahead, left). Measured like
# own_distances() does it, in all halves of the seven matches together.
PLAYER_NOISE = {"with": (2.1, 2.6), "without": (1.9, 2.1)}
TABLE = 40         # how many pairs of minutes the tables count for when a series tells how far it strays itself
PLAYER_TABLE = 8   # far fewer for the players: a forward strays much more than a centre-back
FAR = 3            # usual distances: a minute that is farther from the middle one is pulled in to here
ENOUGH = 30        # seconds of play: an average place of a player needs so much
# The metrics that can make a step, by what their change means (the ten places of a team are not one of them)
KINDS = {kind: [metric for metric in metrics if metric in METRICS] for kind, metrics in REASONS.items()}


def per_minute(half):
    """One row per minute, one column per metric: (averages, minutes of play behind them).

    half: the metric table of one phase in one half
    """
    play = Play(half)
    marks = rows_until(play.clock, np.arange(np.ceil(play.minutes) + 1))
    count, total = (np.diff(sums[marks, :-1], axis=0) for sums in (play.count, play.total))
    with np.errstate(invalid="ignore"):  # 0 / 0: nothing was played
        return total / count, count / play.per_second / 60


def player_minutes(rows, minutes):
    """One row per minute, for every player: {player: (ahead and left, minutes of play behind them)}.

    rows: from looks(), of one phase in one half; minutes: how long it is
    """
    minute = pd.Series(np.ceil(milliseconds(rows) / 60_000).astype(int) - 1, index=rows.index)
    players = {}
    for player, own in rows.groupby("player_id"):
        by_minute = own.groupby(minute[own.index])[FROM_CENTRE]
        seconds = by_minute.size().reindex(range(minutes), fill_value=0).to_numpy()
        players[player] = by_minute.mean().reindex(range(minutes)).to_numpy(), seconds / 60
    return players


def metric_series(split, period):
    """{metric: (values, play)} for one half of a team: two columns, with the ball and without it.

    split: {phase: metric table}
    """
    halves = [per_minute(split[phase][split[phase]["period"] == period]) for phase in PHASES]
    return {metric: tuple(np.column_stack([half[part][:, column] for half in halves]) for part in (0, 1))
            for column, metric in enumerate(METRICS)}


def player_series(split, period, minutes):
    """{player: (values, play)} for one half of a team: four columns, ahead and left with the ball, and without it.

    split: {phase: rows of looks()}; minutes: how long the half is
    """
    halves = [player_minutes(split[phase][split[phase]["period"] == period], minutes) for phase in PHASES]
    nobody, series = (np.full((minutes, 2), np.nan), np.zeros(minutes)), {}
    for player in sorted(halves[0].keys() | halves[1].keys()):
        places, play = zip(*(half.get(player, nobody) for half in halves))
        series[player] = np.hstack(places), np.repeat(np.column_stack(play), 2, axis=1)
    return series


def own_distances(values, play, table=TABLE):
    """The same values in units in which this very series strays by about 1, and wild minutes pulled in.

    values: minutes x columns, already in the usual distances of all teams; play: minutes of play behind each value
    table:  how many pairs of minutes these usual distances count for
    """
    result = np.full(values.shape, np.nan)
    for column in range(values.shape[1]):
        known = play[:, column] > 0
        if not known.any():
            continue
        own, weight = values[known, column], play[known, column]
        differ = np.diff(own) ** 2 / (1 / weight[1:] + 1 / weight[:-1])  # about 1 when the tables are right
        strays = np.sqrt((differ.sum() + table) / (len(differ) + table))
        order = np.argsort(own, kind="stable")
        half_way = np.searchsorted(np.cumsum(weight[order]), weight.sum() / 2)
        middle, far = own[order][half_way], FAR * strays / np.sqrt(weight)
        result[known, column] = np.clip(own, middle - far, middle + far) / strays
    return result


def metric_steps(metric, values, play, price=PRICE):
    """The steps of a metric of a team. values, play: from metric_series(), or the first minutes of them."""
    return find_steps(own_distances(values / [MINUTE_NOISE[phase][metric] for phase in PHASES], play), play, price)


def place_steps(values, play, price=PLAYER_PRICE):
    """The steps of the place of a player. values, play: from player_series(), or the first minutes of them."""
    usual = [meters for phase in PHASES for meters in PLAYER_NOISE[phase]]
    return find_steps(own_distances(values / usual, play, PLAYER_TABLE), play, price)


def before_and_after(steps, values, play):
    """For every step the averages between the step before it and this one, and from there to the next one."""
    borders = [0, *steps["minute"], len(values)]
    with np.errstate(invalid="ignore"):  # 0 / 0: nothing was played
        levels = [np.nansum(values[a:b] * play[a:b], axis=0) / play[a:b].sum(axis=0)
                  for a, b in zip(borders, borders[1:])]
    return list(zip(levels, levels[1:]))


def team_changes(phases, price=PRICE):
    """Every change of a team that shows in a metric: one row for each, in time order.

    phases: from phase_tables()

      team, kind        whose it is, and "team" when it plays in another way, "game" when that is played elsewhere
      period, minute    the half, and how many minutes of it come before the change
      earliest, latest  the first and the last minute at which it may have been
      strength          how clear it is: more than the price
      metric            the metric that shows it best. Others with a step that may be at the same time are the same
                        change, and stand in `also`
      was_with, now_with, was_without, now_without  its average before and after, with and without the ball
    """
    rows = []
    for team, split in phases.items():
        for period in split["with"]["period"].unique():
            series = metric_series(split, period)
            for kind, metrics in KINDS.items():
                found = []
                for metric in metrics:
                    values, play = series[metric]
                    steps = metric_steps(metric, values, play, price)
                    for step, (was, now) in zip(steps.itertuples(index=False), before_and_after(steps, values, play)):
                        found.append({"team": team, "kind": kind, "period": period, **step._asdict(), "metric": metric,
                                      "was_with": was[0], "now_with": now[0], "was_without": was[1],
                                      "now_without": now[1]})
                rows += together(found)
    return in_time_order(rows, ["team", "kind", "period", "minute", "earliest", "latest", "strength", "metric", "also",
                                "was_with", "now_with", "was_without", "now_without"])


def together(found):
    """Steps of several metrics that may be at the same time are one change: the clearest of them speaks for all."""
    changes = []
    for step in sorted(found, key=lambda one: -one["strength"]):
        same = [change for change in changes
                if change["earliest"] <= step["latest"] and step["earliest"] <= change["latest"]]
        if same:
            same[0]["also"].append(step["metric"])
        else:
            changes.append(step | {"also": []})
    return changes


def player_moves(seen, phases, price=PLAYER_PRICE):
    """Every player who goes to another place in his team and stays there: one row for each, in time order.

    seen: the rows of looks(), {(team, phase): rows}; phases: from phase_tables(), for the length of each half

      team, player_id   who it is
      period, minute, earliest, latest, strength  as in team_changes()
      meters            how far it is from the old place to the new one
      was_ahead, was_left, now_ahead, now_left    both places without the ball, measured from the centre of the team.
                        With the ball when there is too little play without it
    """
    rows = []
    for team, split in phases.items():
        for period, clock in split["with"].groupby("period")["timestamp"]:
            series = player_series({phase: seen[team, phase] for phase in PHASES}, period,
                                   int(np.ceil(clock.max() / 60)))
            for player, (values, play) in series.items():
                steps = place_steps(values, play, price)
                borders = [0, *steps["minute"], len(values)]
                for step, (was, now), a, c in zip(steps.itertuples(index=False), before_and_after(steps, values, play),
                                                  borders, borders[2:]):
                    seconds = min(play[a:step.minute, 2].sum(), play[step.minute:c, 2].sum()) * 60  # without the ball
                    was, now = (place[2:] if seconds >= ENOUGH else place[:2] for place in (was, now))
                    rows.append({"team": team, "player_id": player, "period": period, **step._asdict(),
                                 "meters": np.hypot(*(now - was)), "was_ahead": was[0], "was_left": was[1],
                                 "now_ahead": now[0], "now_left": now[1]})
    return in_time_order(rows, ["team", "player_id", "period", "minute", "earliest", "latest", "strength", "meters",
                                "was_ahead", "was_left", "now_ahead", "now_left"])


def in_time_order(rows, columns):
    """The rows as a table, sorted by their time."""
    table = pd.DataFrame(rows, columns=columns)
    whole = {"period": int, "minute": int, "earliest": int, "latest": int}
    return table.astype(whole).sort_values(["period", "minute"], kind="stable", ignore_index=True)
