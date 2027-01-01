"""When does a team change, and what? (Day 30) Suddenly, or little by little? (Day 31) And who changes with it? (Day 33)

steps.py finds the changes of one series. Here it gets the real ones, with one value per minute of a half:

  team_changes()  every metric of a team: its width, the gaps between its lines, how near it is to the ball ...
  player_moves()  where every player stands, measured from the centre of his team

With the ball and without it are two columns of the same series. They are made of different minutes of play, so when
both change at the same time, that is two proofs of one change. It finds small changes much sooner than looking at one
of them alone.

The second half does not begin with nothing. It remembers the first one, like the normal does (normal_profile.py): as
one row in front of its minutes, which counts for four minutes of play at most. So what is different from the first
minutes on is seen, too. This row is what a player did since his last step (Day 34), and what the metrics were since the
last change of the team (Day 36). The whole first half would be an average of before and after, and at half-time the same
change would seem to come once more. A player only makes steps: where he stands is not a matter of more or less, he
stands on one place or on another. A step in minute 0 of the second half says that he stands elsewhere since half-time.

A real series is wilder than a made-up one, and two things make up for that (own_distances):

  1. Every series strays in its own way. The tables for all teams are where it begins. But two minutes in a row should
     be alike, and how much they differ tells how far this very series strays.
  2. A wild minute is pulled in. The ball flies over everybody, and for a minute nobody is near it: that is no change.

And sometimes it is not the team that changes, but the picture (Day 37). Somebody zooms in, or loses a player out of
view, and from then on every average is another one. So only the minutes count in which about as much is in view as in
most of the half (same_picture). The others are as if nobody had played, and what the first half remembers is forgotten
when it was seen in another way.

And whoever looks at so many series finds a change in one of them by luck. So the prices are far higher here than for a
single series. They come from the seven matches, shuffled so that nothing can have changed in them (shuffle.py,
checks/plot_changes.py and plot_company.py).

But a player seldom goes to another place out of nothing. With company his step needs less proof (moves_in_half):

  1. Something happens in the same minute that gives his coach a reason or a chance: a goal, a substitution ...
     (match_context.chances). Half of all clear steps are there, in a seventh of the time.
  2. A teammate goes to another place, and that is clear without him. Who leaves his place makes room for somebody else.
  3. It is half-time. The coach has everybody around him, and it is only one moment of the match (Day 34).

For the metrics of a team the first one was tried, too. It lost as many changes elsewhere as it found there.

  metric_series(), player_series()  one half of a match -> one row per minute
  same_picture()                    the minutes that can be compared with each other
  remembered()                      some minutes as the row in front of the next half
  since_last_change()               what the next half remembers of every metric
  since_last_step()                 and of every player
  metric_changes(), place_steps()   the changes of one of these series
  halves_of()                       every half of a team, with what it remembers and the changes of every metric
  moves_in_half()                   the steps of all players of a team: everybody alone, and then beside each other
"""
import numpy as np
import pandas as pd

from prometheus.confidence import SAME_VIEW
from prometheus.lasting import PHASES, REASONS
from prometheus.match_context import chances
from prometheus.normal_profile import METRICS, MINUTE_NOISE, REMEMBERED, Play
from prometheus.places import FROM_CENTRE
from prometheus.steps import SHORTEST, as_columns, cheapest_line, find_changes, misfits, steps_in
from prometheus.time_windows import milliseconds, rows_until

PRICE = 34         # of a change in a metric of a team
PLAYER_PRICE = 97  # and in the place of a player. Players swap places all the time, and then they swap back
EVENT_PRICE = 80   # the same in a minute that gives the coach a reason or a chance
TEAMMATE_PRICE = 50  # the same when a teammate goes to another place, at most NEAR minutes from this one
HALF_TIME_PRICE = 60  # the same at half-time. So a change of 12 m is known after 10 minutes in 82% instead of 53%
NEAR = 2
AT_HALF_TIME = {0, 1}  # minutes of the second half. The averages know a moment only to the minute
# How far the average place of a player in one minute of play usually strays, in meters: (ahead, left). Measured like
# own_distances() does it, in all halves of the seven matches together.
PLAYER_NOISE = {"with": (2.1, 2.6), "without": (1.9, 2.1)}
TABLE = 40         # how many pairs of minutes the tables count for when a series tells how far it strays itself
PLAYER_TABLE = 8   # far fewer for the players: a forward strays much more than a centre-back
FAR = 3            # usual distances: a minute that is farther from the middle one is pulled in to here
ENOUGH = 30        # seconds of play: an average place of a player needs so much
AROUND = 2         # minutes before and after: in a single one it is a matter of luck how much is in view
BETWEEN = "line_opp_gap"  # the only metric that is measured from one team to the other: when it changes, both see it
# The metrics that can change, by what that means (the ten places of a team are not one of them)
KINDS = {kind: [metric for metric in metrics if metric in METRICS and metric != BETWEEN]
         for kind, metrics in REASONS.items()} | {"both": [BETWEEN]}
WHEN = ["begin", "end", "minute", "earliest", "latest"]  # the times of a Change


def per_minute(half):
    """One row per minute, one column per metric: (averages, minutes of play behind them, the view).

    half: the metric table of one phase in one half
    The view are two numbers: the minutes in which everybody was in view whom the metric needs, and all minutes of play
    """
    play = Play(half)
    marks = rows_until(play.clock, np.arange(np.ceil(play.minutes) + 1))
    count, total, whole = (np.diff(sums[marks, :-1], axis=0) for sums in (play.count, play.total, play.whole))
    view = np.stack([whole, np.broadcast_to(np.diff(marks)[:, None], whole.shape)], axis=2)
    with np.errstate(invalid="ignore"):  # 0 / 0: nothing was played
        return total / count, count / play.per_second / 60, view / play.per_second / 60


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
    """{metric: (values, play, view)} for one half of a team: two columns, with the ball and without it.

    split: {phase: metric table}
    """
    halves = [per_minute(split[phase][split[phase]["period"] == period]) for phase in PHASES]
    return {metric: tuple(np.stack([half[part][:, column] for half in halves], axis=1) for part in (0, 1, 2))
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


def view_around(view):
    """In which share of the play is everybody in view, in every minute and AROUND it? minutes x columns, NaN: no play."""
    sums = np.concatenate([np.zeros((1, *view.shape[1:])), np.cumsum(view, axis=0)])
    minutes = np.arange(len(view))
    around = sums[np.minimum(minutes + AROUND + 1, len(view))] - sums[np.maximum(minutes - AROUND, 0)]
    with np.errstate(invalid="ignore"):  # 0 / 0
        return around[..., 0] / around[..., 1]


def usual_view(view):
    """The share that most of the play is like: the one of view_around() with the most play near it, one number per column.

    Not the average, and not the middle one. When somebody zooms in at half of the time, both of them are somewhere in
    between, and nothing was ever seen in that way. So the nearer a minute is, the more it counts.
    """
    share = view_around(view)
    near = np.clip(1 - np.abs(share[:, None] - share) / (SAME_VIEW / 2), 0, None)  # minute x minute x column
    most = (np.nan_to_num(near) * view[..., 1]).sum(axis=1).argmax(axis=0)
    return share[most, np.arange(share.shape[1])]  # NaN: nobody played


def same_picture(play, view):
    """The minutes of play that can be compared with each other. The others count as if nobody had played: 0.

    play, view: from metric_series(), or the first minutes of them
    """
    return np.where(np.abs(view_around(view) - usual_view(view)) > SAME_VIEW, 0, play)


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


def pulled_in(values, play, strays):
    """The same values, but no minute is farther from the middle one than FAR usual distances.

    strays: from own_strays(), one per column. With little play behind it a minute may be farther away
    """
    result = np.full(values.shape, np.nan)
    for column in range(values.shape[1]):
        known = play[:, column] > 0
        if not known.any():
            continue
        own, weight = values[known, column], play[known, column]
        order = np.argsort(own, kind="stable")
        half_way = np.searchsorted(np.cumsum(weight[order]), weight.sum() / 2)
        middle, far = own[order][half_way], FAR * strays[column] / np.sqrt(weight)
        result[known, column] = np.clip(own, middle - far, middle + far)
    return result


def own_distances(values, play, table=TABLE):
    """The same values in units in which this very series strays by about 1, and wild minutes pulled in.

    The arguments are those of own_strays().
    """
    strays = own_strays(values, play, table)
    return pulled_in(values, play, strays) / strays


def average_of(values, play):
    """The average of every column, each minute as often as its play. Nothing played: NaN."""
    with np.errstate(invalid="ignore"):  # 0 / 0
        return np.nansum(values * play, axis=0) / play.sum(axis=0)


def remembered(values, play):
    """A half as one row in front of the next one: (its average, minutes of play that it counts for).

    values, play: from metric_series(), or a part of them
    """
    return average_of(values, play)[None], np.minimum(play.sum(axis=0), REMEMBERED / 60)[None]


def in_front_of(view, before):
    """What the half before says about this one: (average, minutes of play), or None when that is nothing.

    view: of this half, before: from since_last_change(). What was seen in another way then does not count
    """
    average, counts, seen = before
    counts = np.where(np.abs(usual_view(view) - seen) > SAME_VIEW, 0, counts)
    return (average, counts) if counts.any() else None


def since_last_change(series, changes):
    """What the next half remembers: {metric: (*remembered(), its usual view)}, every metric as it was in this half since
    the last change.

    series: from metric_series(), changes: {metric: what metric_changes() has found in it}
    When a team changes, some of its metrics show it, and others change a little, too, and nobody can see it. So all of
    them begin anew. Where the game is played is another matter, and so these metrics are asked on their own.
    When a slow change goes on until the end of the half, the last SHORTEST minutes are the new level.
    """
    memory = {}
    for kinds in (("team", "both"), ("game",)):
        together = [metric for kind in kinds for metric in KINDS[kind] if metric in series]
        ends = [found[-1][0].end for metric in together if (found := changes.get(metric))]
        for metric in together:
            begin = min(max(ends, default=0), len(series[metric][0]) - SHORTEST)
            values, play, view = (part[begin:] for part in series[metric])
            memory[metric] = *remembered(values, same_picture(play, view)), usual_view(view)
    return memory


def metric_changes(metric, values, play, view, before=None, price=PRICE):
    """The changes of a metric of a team: [(Change, its level before, its level after)], in the unit of the metric.

    values, play, view: from metric_series(), or the first minutes of them
    before: from since_last_change(), the half before
    """
    usual = np.array([MINUTE_NOISE[phase][metric] for phase in PHASES])
    play, before = same_picture(play, view), before and in_front_of(view, before)
    own, in_front = own_distances(values / usual, play), 0
    if before is not None:  # it is no minute, so it is not pulled in, and does not count in the times. (A metric hardly
        # ever changes by more than FAR usual distances. A player does, so place_misfits() makes it in another way.)
        average, counts = before
        own = np.vstack([average / usual / own_strays(values / usual, play), own])
        values, play, in_front = np.vstack([average, values]), np.vstack([counts, play]), 1
    changes = find_changes(own, play, price, first=in_front or SHORTEST)
    froms, tos = [0, *(one.end for one in changes)], [*(one.begin for one in changes[1:]), len(values)]
    return [(one._replace(**{when: getattr(one, when) - in_front for when in WHEN}),
             *both_levels(values[a:b], play[a:b], one.begin - a, one.end - a))
            for a, b, one in zip(froms, tos, changes)]


def halves_of(split, price=PRICE):
    """Every half of a team with its changes, one after the other: (period, series, before, found).

    split:  {phase: metric table}
    series: from metric_series(), before: from since_last_change(), nothing in the first half
    found:  {metric: what metric_changes() has found in it}
    """
    before = {}
    for period in split[PHASES[0]]["period"].unique():
        series = metric_series(split, period)
        found = {metric: metric_changes(metric, *one, before.get(metric), price) for metric, one in series.items()}
        yield period, series, before, found
        before = since_last_change(series, found)


def place_misfits(values, play, before=None):
    """steps.misfits() of the place of a player, for all prices of a step alike.

    values, play: from player_series(), or the first minutes of them
    before: the same for the half before, since his last step there. It is one row in front of this half, like in
            remembered(). Both halves are one series when it is asked how far he strays, and which minutes are wild
    """
    usual = [meters for phase in PHASES for meters in PLAYER_NOISE[phase]]
    if before is None:
        return misfits(*as_columns(own_distances(values / usual, play, PLAYER_TABLE), play))
    earlier, played = before
    own = own_distances(np.vstack([earlier, values]) / usual, np.vstack([played, play]), PLAYER_TABLE)
    row, counts = remembered(own[:len(earlier)], played)
    return misfits(*as_columns(np.vstack([row, own[len(earlier):]]), np.vstack([counts, play])))


def steps_with_company(apart, in_front, price, offers):
    """The steps of the place of a player. Minute 0, with something in front: he has made it right at half-time.

    apart: from place_misfits(), in_front: 1 with the half before in front of this one, 0 without it
    offers: [(lower price, the minutes in which a step has company)]

    The company does not say when he moved, only the values do. So a lower price only counts in a minute in which he
    would make a step anyway if every minute was that cheap. No other step is pulled to it.
    """
    prices, first = np.full(len(apart), float(price)), in_front or SHORTEST
    for lower, company in offers:
        for row in cheapest_line(apart, lower, first=first)[1:-1] if company and lower < price else ():
            if row - in_front in company:
                prices[row] = min(prices[row], lower)
    steps = steps_in(apart, prices, first=first)
    return steps.assign(**{when: steps[when] - 1 for when in ("minute", "earliest", "latest")}) if (
        in_front and len(steps)) else steps


def place_steps(values, play, price=PLAYER_PRICE, offers=(), before=None):
    """steps_with_company() of one player alone. The arguments are those of place_misfits() and steps_with_company()."""
    return steps_with_company(place_misfits(values, play, before), int(before is not None), price, offers)


def moves_in_half(series, events=(), price=PLAYER_PRICE, event=EVENT_PRICE, beside=TEAMMATE_PRICE,
                  half_time=HALF_TIME_PRICE, before=None, together=()):
    """The steps of every player of a team who makes one in this half: {player: steps_with_company()}.

    series: from player_series(), or the first minutes of it; events: the minutes from match_context.chances()
    price, event, beside, half_time: of a step that comes alone, in one of these minutes, next to a teammate, and right
                                     at half-time. With one price for all of them it does not matter what else happens
    before:   from since_last_step(): the half before. Who is not in there has not played in it
    together: minutes in which it is known that the whole team goes elsewhere (half_time.new_places): company, too
    """
    before = before or {}
    apart = {player: (place_misfits(*one, before.get(player)), int(player in before)) for player, one in series.items()}
    # Whoever makes no step when every minute is that cheap does not make a dearer one, either. So are nearly all.
    lowest = min(price, event, beside, half_time)
    apart = {player: one for player, one in apart.items()
             if len(cheapest_line(one[0], lowest, first=one[1] or SHORTEST)) > 2}
    offers = {player: [(event, events), (half_time, AT_HALF_TIME if in_front else ())]
              for player, (_, in_front) in apart.items()}
    alone = {player: steps_with_company(*one, price, offers[player]) for player, one in apart.items()}
    clear, moves = {player: set(steps["minute"]) for player, steps in alone.items() if len(steps)}, {}
    for player, one in apart.items():
        others = set(together).union(*(minutes for mate, minutes in clear.items() if mate != player))
        with_him = {minute + near for minute in others for near in range(-NEAR, NEAR + 1)}
        steps = steps_with_company(*one, price, [*offers[player], (beside, with_him)]) if with_him else alone[player]
        if len(steps):
            moves[player] = steps
    return moves


def since_last_step(series, moves):
    """What the next half remembers of every player: what he did in this one since his last step.

    series: from player_series(), moves: from moves_in_half()
    """
    begin = {player: steps["minute"].iloc[-1] for player, steps in moves.items()}
    return {player: tuple(part[begin.get(player, 0):] for part in one) for player, one in series.items()}


def way_of(minutes, begin, end):
    """How far a line has gone from its old level to the new one, one row per minute: 0 before the change, 1 after it."""
    clock = np.arange(minutes)[:, None] + 0.5
    return np.clip((clock - begin) / (end - begin), 0, 1) if end > begin else (clock > begin).astype(float)


def both_levels(values, play, begin, end):
    """The level before a change and the one after it, for every column: of the line that is nearest to the values.

    begin, end: the change, in rows of values. For a step these are the averages before it and after it.
    """
    way, middle = way_of(len(values), begin, end), average_of(values, play)
    with np.errstate(divide="ignore", invalid="ignore"):  # nothing was played before the change, or after it
        half_way = (way * play).sum(axis=0) / play.sum(axis=0)
        whole = average_of((way - half_way) * (values - middle), play) / average_of((way - half_way) ** 2, play)
    return middle - half_way * whole, middle + (1 - half_way) * whole


def team_changes(phases, price=PRICE):
    """Every change of a team that shows in a metric: one row for each, in time order.

    phases: from phase_tables()

      team, kind        whose it is, and "team" when it plays in another way, "game" when that is played elsewhere, "both"
                        when the gap from its back line to the opponents is another one: that may be the doing of both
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
        for period, _, _, found in halves_of(split, price):
            for kind, metrics in KINDS.items():
                rows += together([
                    {"team": team, "kind": kind, "period": period, **change._asdict(), "metric": metric,
                     "was_with": was[0], "now_with": now[0], "was_without": was[1], "now_without": now[1]}
                    for metric in metrics for change, was, now in found[metric]])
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


def player_moves(seen, phases, context=None, new_places=(), **prices):
    """Every player who goes to another place in his team and stays there: one row for each, in time order.

    seen: the rows of looks(), {(team, phase): rows}; phases: from phase_tables(), for the length of each half
    context: from context_events(). Without it nobody knows what happens around the game; prices: of moves_in_half()
    new_places: the teams that stand in another way since half-time (half_time.new_places)

      team, player_id   who it is
      period, minute    the half, and how many minutes of it come before the move. Minute 0 of the second half: he
                        stands on another place since half-time
      earliest, latest  the first and the last minute at which it may have been
      strength          how clear it is: more than its price
      meters            how far it is from the old place to the new one
      was_ahead, was_left, now_ahead, now_left    both places without the ball, measured from the centre of the team.
                        With the ball when there is too little play without it
    """
    rows = []
    for team, split in phases.items():
        before = {}
        for period, clock in split["with"].groupby("period")["timestamp"]:
            series = player_series({phase: seen[team, phase] for phase in PHASES}, period,
                                   int(np.ceil(clock.max() / 60)))
            moves = moves_in_half(series, chances(context, team, period), before=before,
                                  together=[0] if before and team in new_places else (), **prices)
            for player, steps in moves.items():
                known = [before[player], series[player]] if player in before else [series[player]]
                values, play = (np.vstack(parts) for parts in zip(*known))
                half_time = len(values) - len(series[player][0])  # so many rows are from the half before
                borders = [0, *(steps["minute"] + half_time), len(values)]
                levels = [average_of(values[a:b], play[a:b]) for a, b in zip(borders, borders[1:])]
                seconds = [play[a:b, 2].sum() * 60 for a, b in zip(borders, borders[1:])]  # without the ball
                for number, step in enumerate(steps.itertuples(index=False)):
                    here = slice(2, 4) if min(seconds[number:number + 2]) >= ENOUGH else slice(0, 2)
                    was, now = levels[number][here], levels[number + 1][here]
                    rows.append({"team": team, "player_id": player, "period": period, **step._asdict(),
                                 "meters": np.hypot(*(now - was)), "was_ahead": was[0], "was_left": was[1],
                                 "now_ahead": now[0], "now_left": now[1]})
            before = since_last_step(series, moves)
    return in_time_order(rows, {"team": object, "player_id": object, "period": int, "minute": int, "earliest": int,
                                "latest": int, "strength": float, "meters": float, "was_ahead": float,
                                "was_left": float, "now_ahead": float, "now_left": float})


def in_time_order(rows, columns):
    """The rows as a table, sorted by their time. columns: {name: type}"""
    return pd.DataFrame(rows, columns=list(columns)).astype(columns).sort_values(
        ["period", "minute"], kind="stable", ignore_index=True)
