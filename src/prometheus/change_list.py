"""Everything that changes in a match, in one list (Day 34).

Three rules look for changes, and each of them sees another side:

  changes.py    when does a metric of a team leave its level, and which player goes to another place?
  half_time.py  does a team stand in another way since half-time?
  lasting.py    is a team not as usual, again and again? That says that a change lasts, but not when it began

They often see the same one. A centre-back goes up into midfield, two teammates close the gap, the team becomes
narrower, and from then on it is not as usual. For a coach that is one change, not four. So what may belong together is
one entry of the list:

  1. Teammates who go to another place, with at most NEAR minutes from one to the next. When the team stands in another
     way since half-time, that belongs to those who have moved then.
  2. A change of the metrics of the team, when it may have been at the same time, and its best moment is at most CLOSE
     minutes away from theirs. Anything farther away is told on its own: nobody knows whether it belongs to them.
  3. What the count calls lasting belongs to the last change before it that can be the reason: when the metrics are not
     as usual, to a change of the metrics, and when the places are not, to the players. When there is none, it is an
     entry of its own. Then only the count has seen it, and it began in the five minutes before the first point. When
     the half was over before it could last, it is told with a change, but it proves nothing.

Where the game is played is another matter than how a team plays, so these two are never mixed.

  one_list()       the entries, from the tables of the three rules
  known_live()     the minute in which a live match has known a change of these tables for the first time
  all_changes()    everything together, for a whole match or for the minutes that have been played so far
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from prometheus.changes import (NEAR, PLAYER_PRICE, PRICE, metric_changes, metric_series, moves_in_half, player_moves,
                                player_series, remembered, since_last_step, team_changes)
from prometheus.deviation import MINUTES
from prometheus.half_time import new_places
from prometheus.lasting import LASTS, PHASES, episodes
from prometheus.match_context import chances
from prometheus.steps import SHORTEST

CLOSE = 5   # minutes between the best moments of two changes that are told as one
LATE = 10   # minutes: the count needs a while, so its first point may come so long after a change
SURE = 1.5  # times the price: so clear is a change that needs no second proof


@dataclass
class Entry:
    """One change of a team. All minutes count from the beginning of the half. Minute 0 of the second one: half-time."""
    team: str
    period: int
    minute: float            # when it was. The clearest player decides, without any the metric that shows it best
    earliest: float          # and when it may also have been
    latest: float
    known: float             # the minute in which a live match has known it, by whichever rule was the first
    moves: list = field(default_factory=list)    # rows of player_moves()
    metrics: list = field(default_factory=list)  # rows of team_changes(), hardly ever more than one
    counted: list = field(default_factory=list)  # rows of episodes(): how long the team was not as usual
    places: float | None = None  # since half-time the team stands in another way: the minute in which that was known

    @property
    def lasts(self):
        """Does the count say so? Not when the half was over before that."""
        return any(one["verdict"] == "lasting" for one in self.counted)

    @property
    def kind(self):
        """"game" when that is played elsewhere, "team" when it plays in another way, "players" when somebody goes to
        another place and nothing else has changed."""
        about = {part["kind"] for part in self.metrics + self.counted}
        return "game" if "game" in about else (
            "team" if self.metrics or self.lasts or self.places is not None else "players")

    @property
    def confidence(self):
        """"high" when two proofs agree, or when one alone is SURE times as clear as it has to be. "medium" otherwise.

        A teammate who moves is a second proof beside somebody whose own move is clear without any help.
        """
        player = max((one["strength"] for one in self.moves), default=0)
        proofs = [self.metrics, self.lasts, self.places is not None, self.moves,
                  len(self.moves) > 1 and player > PLAYER_PRICE]
        clear = max(player / PLAYER_PRICE, *(one["strength"] / PRICE for one in self.metrics), 0)
        return "high" if sum(map(bool, proofs)) > 1 or clear > SURE else "medium"

    def add(self, name, row):
        """One more proof. name: the list it goes into, row: with a column `known`."""
        getattr(self, name).append(row)
        self.known = np.fmin(self.known, row["known"])


def together(moves):
    """The rows of player_moves() of one team in one half in groups: at most NEAR minutes from one to the next.

    In time order, and of those in the same minute the clearest first.
    """
    moves = moves.sort_values(["minute", "strength"], ascending=[True, False], kind="stable")
    return [rows.to_dict("records") for _, rows in moves.groupby((moves["minute"].diff() > NEAR).cumsum())]


def one_list(changes, moves, counted, places):
    """The entries of the list, in time order.

    changes: from team_changes(), moves: from player_moves(), both with a column `known` (known_live)
    counted: from episodes(), with a column `about`: a set of "places" and "metrics", whatever was not as usual
    places:  {team: minute} from half_time.new_places(), for the teams that stand in another way since half-time
    """
    entries = []
    for (team, period), rows in moves.groupby(["team", "period"]):
        for group in together(rows):
            clearest = max(group, key=lambda one: one["strength"])
            entry = Entry(team, period, clearest["minute"], group[0]["minute"], group[-1]["minute"], np.nan)
            for one in group:
                entry.add("moves", one)
            entries.append(entry)

    for team, known in places.items():
        at_half_time = [one for one in entries if (one.team, one.period, one.earliest) == (team, 2, 0)]
        if not at_half_time:
            entries += (at_half_time := [Entry(team, 2, 0, 0, 0, np.nan)])
        at_half_time[0].places, at_half_time[0].known = known, np.fmin(at_half_time[0].known, known)

    for one in changes.to_dict("records"):
        same = [entry for entry in entries if (entry.team, entry.period) == (one["team"], one["period"])
                and one["kind"] == "team" and entry.kind != "game" and not entry.metrics
                and entry.earliest <= one["latest"] and one["earliest"] <= entry.latest
                and abs(entry.minute - one["minute"]) <= CLOSE]
        if not same:
            entries.append(Entry(one["team"], one["period"], one["minute"], one["earliest"], one["latest"], np.nan))
        min(same, key=lambda entry: abs(entry.minute - one["minute"]), default=entries[-1]).add("metrics", one)

    nearly = (counted["verdict"] == "open") & (counted["points"] >= LASTS / 2)
    for one in counted[(counted["verdict"] == "lasting") | nearly].to_dict("records"):
        begin = one["begin"] / 60
        before = [entry for entry in entries if (entry.team, entry.period) == (one["team"], one["period"])
                  and entry.earliest < begin <= entry.latest + LATE and can_be_the_reason(entry, one)]
        if not before:
            if one["verdict"] == "open":
                continue
            entries.append(Entry(one["team"], one["period"], begin - MINUTES / 2, begin - MINUTES, begin, np.nan))
        max(before, key=lambda entry: entry.minute, default=entries[-1]).add(
            "counted", one | {"known": one["known"] / 60})
    return sorted(entries, key=lambda entry: (entry.period, entry.minute, entry.team))


def can_be_the_reason(entry, counted):
    """Can this change be the reason why the count says that a team is not as usual? counted: a row of episodes()"""
    if counted["kind"] == "game" or entry.kind == "game":
        return counted["kind"] == entry.kind
    return bool(entry.metrics) and "metrics" in counted["about"] or (
        bool(entry.moves) or entry.places is not None) and "places" in counted["about"]


def known_live(changes, moves, phases, seen, context, places):
    """The same two tables with a column `known`: the minute in which a live match has known this change.

    A live match only has the minutes so far. So they are asked again from the change on, minute by minute, until the
    same rule finds it: a change of the same metric (or of one that belongs to it), or a step of the same player, that
    may be at the same time. The other arguments are those of all_changes(), places is what new_places() says.
    """
    def same(one, other):
        return one.earliest <= other.latest and other.earliest <= one.latest

    known = {id(table): pd.Series(np.nan, index=table.index) for table in (changes, moves)}
    for team, split in phases.items():
        if team not in {*changes["team"], *moves["team"]}:
            continue
        half_before, before = {}, {}
        for period, clock in split["with"].groupby("period")["timestamp"]:
            minutes = int(np.ceil(clock.max() / 60))
            metrics = metric_series(split, period)
            players = player_series({phase: seen[team, phase] for phase in PHASES}, period, minutes)
            events = chances(context, team, period)
            another_team = places.get(team, np.inf) if before else np.inf  # there is no half-time before the first half

            for one in changes[(changes["team"] == team) & (changes["period"] == period)].itertuples():
                for minute in range(int(one.earliest) + 1, minutes + 1):
                    if any(same(one, change) for metric in (one.metric, *one.also) for change, *_ in metric_changes(
                            metric, *(part[:minute] for part in metrics[metric]), half_before.get(metric))):
                        known[id(changes)][one.Index] = minute
                        break

            wanted = {one.Index: one for one in
                      moves[(moves["team"] == team) & (moves["period"] == period)].itertuples()}
            for minute in range(SHORTEST, minutes + 1):
                if not any(one.earliest + SHORTEST <= minute for one in wanted.values()):
                    continue
                steps = moves_in_half({player: tuple(part[:minute] for part in one) for player, one in players.items()},
                                      events, before=before, together=[0] if minute >= another_team else ())
                for index, one in list(wanted.items()):
                    if one.player_id in steps and any(same(one, step) for step in steps[one.player_id].itertuples()):
                        known[id(moves)][index] = minute
                        del wanted[index]
            half_before = {metric: remembered(*one) for metric, one in metrics.items()}
            before = since_last_step(players, moves_in_half(players, events, before=before))
    return changes.assign(known=known[id(changes)]), moves.assign(known=known[id(moves)])


def all_changes(phases, seen, scores, context, places=None):
    """Everything that changes in a match: a list of Entry, in time order.

    phases: from phase_tables(), seen: the rows of looks(), {(team, phase): rows}
    scores: {(team, phase): table} from deviation(), context: from context_events()
    places: from half_time.new_places(). None: it is asked here

    It only knows what these tables know. So with those of the first minutes it is the list that a live match has then.
    """
    places = new_places(phases, seen) if places is None else places
    changes, moves = known_live(team_changes(phases), player_moves(seen, phases, context, places),
                                phases, seen, context, places)
    counted = episodes(scores)
    counted["about"] = [
        {"places" if scores[one["team"], phase].loc[one[phase], "what"] == "places" else "metrics"
         for phase in PHASES if pd.notna(one[phase])} for one in counted.to_dict("records")]
    return one_list(changes, moves, counted, places)
