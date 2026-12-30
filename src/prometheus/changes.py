"""When does a team change, and what? (Day 30) Suddenly, or little by little? (Day 31) And who changes with it? (Day 33)

steps.py finds the changes of one series. Here it gets the real ones, with one value per minute of a half:

  team_changes()  every metric of a team: its width, the gaps between its lines, how near it is to the ball ...
  player_moves()  where every player stands, measured from the centre of his team

With the ball and without it are two columns of the same series. They are made of different minutes of play, so when
both change at the same time, that is two proofs of one change. It finds small changes much sooner than looking at one
of them alone.

The second half of a team does not begin with nothing. It remembers the first one, like the normal does
(normal_profile.py): as one row in front of its minutes, which counts for four minutes of play at most. So a team that
is narrower than before from the first minutes on is seen, too. A player only makes steps, and he begins anew: where he
stands is not a matter of more or less, he stands on one place or on another.

A real series is wilder than a made-up one, and two things make up for that (own_distances):

  1. Every series strays in its own way. The tables for all teams are where it begins. But two minutes in a row should
     be alike, and how much they differ tells how far this very series strays.
  2. A wild minute is pulled in. The ball flies over everybody, and for a minute nobody is near it: that is no change.

And whoever looks at so many series finds a change in one of them by luck. So the prices are far higher here than for a
single series. They come from the seven matches, shuffled so that nothing can have changed in them (shuffle.py,
checks/plot_changes.py and plot_company.py).

But a player seldom goes to another place out of nothing. With company his step needs less proof (moves_in_half):

  1. Something happens in the same minute that gives his coach a reason or a chance: a goal, a substitution ...
     (match_context.chances). Half of all clear steps are there, in a seventh of the time.
  2. A teammate goes to another place, and that is clear without him. Who leaves his place makes room for somebody else.

For the metrics of a team the first one was tried, too. It lost as many changes elsewhere as it found there.

  metric_series(), player_series()  one half of a match -> one row per minute
  remembered()                      one half as the row in front of the next one
  metric_changes(), place_steps()   the changes of one of these series
  moves_in_half()                   the steps of all players of a team: everybody alone, and then beside each other
"""
import numpy as np
import pandas as pd

from prometheus.lasting import PHASES, REASONS
from prometheus.match_context import chances
from prometheus.normal_profile import METRICS, MINUTE_NOISE, REMEMBERED, Play
from prometheus.places import FROM_CENTRE
from prometheus.steps import SHORTEST, find_changes, find_steps
from prometheus.time_windows import milliseconds, rows_until

PRICE = 34         # of a change in a metric of a team
PLAYER_PRICE = 97  # and in the place of a player. Players swap places all the time, and then they swap back
EVENT_PRICE = 80   # the same in a minute that gives the coach a reason or a chance
TEAMMATE_PRICE = 50  # the same when a teammate goes to another place, at most NEAR minutes from this one
NEAR = 2
# How far the average place of a player in one minute of play usually strays, in meters: (ahead, left). Measured like
# own_distances() does it, in all halves of the seven matches together.
PLAYER_NOISE = {"with": (2.1, 2.6), "without": (1.9, 2.1)}
TABLE = 40         # how many pairs of minutes the tables count for when a series tells how far it strays itself
PLAYER_TABLE = 8   # far fewer for the players: a forward strays much more than a centre-back
FAR = 3            # usual distances: a minute that is farther from the middle one is pulled in to here
ENOUGH = 30        # seconds of play: an average place of a player needs so much
# The metrics that can change, by what that means (the ten places of a team are not one of them)
KINDS = {kind: [metric for metric in metrics if metric in METRICS] for kind, metrics in REASONS.items()}
WHEN = ["begin", "end", "minute", "earliest", "latest"]  # the times of a Change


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


def own_strays(values, play, table=TABLE):
    """How far this very series strays, one number per column: 1 = as far as the tables for all teams say.

    values: minutes x columns, already in the usual distances of all teams; play: minutes of play behind each value
    table:  how many pairs of minutes these usual distances count for
    """
    strays = np.ones(values.shape[1])
    for column in range(values.shape[1]):
        known = play[:, column] > 0
        own, weight = values[known, column], play[known, column]
        differ = np.diff(own) ** 2 / (1 / weight[1:] + 1 / weight[:-1])  # about 1 when the tables are right
        strays[column] = np.sqrt((differ.sum() + table) / (len(differ) + table))
    return strays


def own_distances(values, play, table=TABLE):
    """The same values in units in which this very series strays by about 1, and wild minutes pulled in.

    The arguments are those of own_strays().
    """
    result, strays = np.full(values.shape, np.nan), own_strays(values, play, table)
    for column in range(values.shape[1]):
        known = play[:, column] > 0
        if not known.any():
            continue
        own, weight = values[known, column], play[known, column]
        order = np.argsort(own, kind="stable")
        half_way = np.searchsorted(np.cumsum(weight[order]), weight.sum() / 2)
        middle, far = own[order][half_way], FAR * strays[column] / np.sqrt(weight)
        result[known, column] = np.clip(own, middle - far, middle + far) / strays[column]
    return result


def average_of(values, play):
    """The average of every column, each minute as often as its play. Nothing played: NaN."""
    with np.errstate(invalid="ignore"):  # 0 / 0
        return np.nansum(values * play, axis=0) / play.sum(axis=0)


def remembered(values, play):
    """A whole half as one row in front of the next one: (its average, minutes of play that it counts for).

    values, play: from metric_series()
    """
    return average_of(values, play)[None], np.minimum(play.sum(axis=0), REMEMBERED / 60)[None]


def metric_changes(metric, values, play, before=None, price=PRICE):
    """The changes of a metric of a team: [(Change, its level before, its level after)], in the unit of the metric.

    values, play: from metric_series(), or the first minutes of them; before: the half before, from remembered()
    """
    usual = np.array([MINUTE_NOISE[phase][metric] for phase in PHASES])
    own, in_front = own_distances(values / usual, play), 0
    if before is not None:  # it is no minute, so it is not pulled in, and does not count in the times
        average, counts = before
        own = np.vstack([average / usual / own_strays(values / usual, play), own])
        values, play, in_front = np.vstack([average, values]), np.vstack([counts, play]), 1
    changes = find_changes(own, play, price, first=in_front or SHORTEST)
    froms, tos = [0, *(one.end for one in changes)], [*(one.begin for one in changes[1:]), len(values)]
    return [(one._replace(**{when: getattr(one, when) - in_front for when in WHEN}),
             *both_levels(values[a:b], play[a:b], one.begin - a, one.end - a))
            for a, b, one in zip(froms, tos, changes)]


def place_steps(values, play, price=PLAYER_PRICE, offers=()):
    """The steps of the place of a player. values, play: from player_series(), or the first minutes of them.

    offers: [(lower price, the minutes in which a step has company)]

    The company does not say when he moved, only the values do. So a lower price only counts in a minute in which he
    would make a step anyway if every minute was that cheap. No other step is pulled to it.
    """
    usual = [meters for phase in PHASES for meters in PLAYER_NOISE[phase]]
    own, prices = own_distances(values / usual, play, PLAYER_TABLE), np.full(len(values) + 1, float(price))
    for lower, company in offers:
        for minute in find_steps(own, play, lower)["minute"] if company and lower < price else ():
            if minute in company:
                prices[minute] = min(prices[minute], lower)
    return find_steps(own, play, prices)


def moves_in_half(series, events=(), price=PLAYER_PRICE, event=EVENT_PRICE, beside=TEAMMATE_PRICE):
    """The steps of every player of a team who makes one in this half: {player: place_steps()}.

    series: from player_series(), or the first minutes of it; events: the minutes from match_context.chances()
    price, event, beside: of a step that comes alone, in one of these minutes, and next to a teammate. With one price
                          for all three it does not matter what else happens
    """
    offers = [(event, events)]
    alone = {player: place_steps(*one, price, offers) for player, one in series.items()}
    moves = {}
    for player, one in series.items():
        with_him = {minute + near for mate, steps in alone.items() if mate != player
                    for minute in steps["minute"] for near in range(-NEAR, NEAR + 1)}
        steps = place_steps(*one, price, [*offers, (beside, with_him)]) if with_him else alone[player]
        if len(steps):
            moves[player] = steps
    return moves


def before_and_after(steps, values, play):
    """For every step the averages between the step before it and this one, and from there to the next one."""
    borders = [0, *steps["minute"], len(values)]
    levels = [average_of(values[a:b], play[a:b]) for a, b in zip(borders, borders[1:])]
    return list(zip(levels, levels[1:]))


def both_levels(values, play, begin, end):
    """The level before a change and the one after it, for every column: of the line that is nearest to the values.

    begin, end: the change, in rows of values. For a step these are the averages before it and after it.
    """
    clock = np.arange(len(values)) + 0.5
    way = np.clip((clock - begin) / (end - begin), 0, 1) if end > begin else (clock > begin).astype(float)
    way, middle = way[:, None], average_of(values, play)
    with np.errstate(divide="ignore", invalid="ignore"):  # nothing was played before the change, or after it
        half_way = (way * play).sum(axis=0) / play.sum(axis=0)
        whole = average_of((way - half_way) * (values - middle), play) / average_of((way - half_way) ** 2, play)
    return middle - half_way * whole, middle + (1 - half_way) * whole


def team_changes(phases, price=PRICE):
    """Every change of a team that shows in a metric: one row for each, in time order.

    phases: from phase_tables()

      team, kind        whose it is, and "team" when it plays in another way, "game" when that is played elsewhere
      period            the half. All minutes count from its beginning
      begin, end        from when to when it changes. Both are the same when it is best told as a step
      minute            the middle of that; earliest, latest: where the middle may also have been
      pace              "suddenly", "little by little", or "" when nobody can tell
      strength          how clear it is: more than the price
      metric            the metric that shows it best. Others that may have changed at the same time are the same
                        change, and stand in `also`
      was_with, now_with, was_without, now_without  its level before and after, with and without the ball
    """
    rows = []
    for team, split in phases.items():
        before = {}
        for period in split["with"]["period"].unique():
            series = metric_series(split, period)
            for kind, metrics in KINDS.items():
                rows += together([
                    {"team": team, "kind": kind, "period": period, **change._asdict(), "metric": metric,
                     "was_with": was[0], "now_with": now[0], "was_without": was[1], "now_without": now[1]}
                    for metric in metrics
                    for change, was, now in metric_changes(metric, *series[metric], before.get(metric), price)])
            before = {metric: remembered(*one) for metric, one in series.items()}
    return in_time_order(rows, {
        "team": object, "kind": object, "period": int, "begin": int, "end": int, "minute": float, "earliest": float,
        "latest": float, "pace": object, "strength": float, "metric": object, "also": object, "was_with": float,
        "now_with": float, "was_without": float, "now_without": float})


def together(found):
    """Changes of several metrics that may be at the same time are one: the clearest of them speaks for all."""
    changes = []
    for one in sorted(found, key=lambda one: -one["strength"]):
        same = [change for change in changes
                if change["earliest"] <= one["latest"] and one["earliest"] <= change["latest"]]
        if same:
            same[0]["also"].append(one["metric"])
        else:
            changes.append(one | {"also": []})
    return changes


def player_moves(seen, phases, context=None, **prices):
    """Every player who goes to another place in his team and stays there: one row for each, in time order.

    seen: the rows of looks(), {(team, phase): rows}; phases: from phase_tables(), for the length of each half
    context: from context_events(). Without it nobody knows what happens around the game; prices: of moves_in_half()

      team, player_id   who it is
      period, minute    the half, and how many minutes of it come before the move
      earliest, latest  the first and the last minute at which it may have been
      strength          how clear it is: more than its price
      meters            how far it is from the old place to the new one
      was_ahead, was_left, now_ahead, now_left    both places without the ball, measured from the centre of the team.
                        With the ball when there is too little play without it
    """
    rows = []
    for team, split in phases.items():
        for period, clock in split["with"].groupby("period")["timestamp"]:
            series = player_series({phase: seen[team, phase] for phase in PHASES}, period,
                                   int(np.ceil(clock.max() / 60)))
            for player, steps in moves_in_half(series, chances(context, team, period), **prices).items():
                values, play = series[player]
                borders = [0, *steps["minute"], len(values)]
                for step, (was, now), a, c in zip(steps.itertuples(index=False), before_and_after(steps, values, play),
                                                  borders, borders[2:]):
                    seconds = min(play[a:step.minute, 2].sum(), play[step.minute:c, 2].sum()) * 60  # without the ball
                    was, now = (place[2:] if seconds >= ENOUGH else place[:2] for place in (was, now))
                    rows.append({"team": team, "player_id": player, "period": period, **step._asdict(),
                                 "meters": np.hypot(*(now - was)), "was_ahead": was[0], "was_left": was[1],
                                 "now_ahead": now[0], "now_left": now[1]})
    return in_time_order(rows, {"team": object, "player_id": object, "period": int, "minute": int, "earliest": int,
                                "latest": int, "strength": float, "meters": float, "was_ahead": float,
                                "was_left": float, "now_ahead": float, "now_left": float})


def in_time_order(rows, columns):
    """The rows as a table, sorted by their time. columns: {name: type}"""
    return pd.DataFrame(rows, columns=list(columns)).astype(columns).sort_values(
        ["period", "minute"], kind="stable", ignore_index=True)
