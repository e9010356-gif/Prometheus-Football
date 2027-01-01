"""Everything that changes in a match, in one list (Day 34). And every change is told once (Day 36).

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
  3. The gap from the back line of a team to the opponents. When one team drops back by 5 m, both teams see that: its
     line is 5 m farther from the opponents, and their line is 5 m farther from it. So the gap alone does not say whose
     doing it is, and it is one change of "both". Only when one of them may have become longer or shorter at the same
     time (LENGTH), or stands in another way since half-time, it is the change of that team.
  4. What the count calls lasting belongs to the last change that has begun before it and has the same reason. A slow
     change begins long before its best moment (span). And the normal does not change any more in this half, so the count
     may come much later: a team that has dropped back is not as usual again and again. When the reason is another
     metric, it still belongs to a change of the metrics that is at most LATE minutes old. When there is none, it is an
     entry of its own. Then only the count has seen it, and it began in the five minutes before the first point. When the
     half was over before it could last, it is told with a change, but it proves nothing.

Where the game is played is another matter than how a team plays, so these two are never mixed.

  one_list()       the entries, from the tables of the three rules
  known_live()     the minute in which a live match has known a change of these tables for the first time
  all_changes()    everything together, for a whole match or for the minutes that have been played so far
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from prometheus.changes import (BETWEEN, NEAR, PLAYER_PRICE, PRICE, metric_changes, metric_series, moves_in_half,
                                player_moves, player_series, since_last_change, since_last_step, team_changes)
from prometheus.deviation import MINUTES
from prometheus.half_time import new_places
from prometheus.lasting import LASTS, PHASES, episodes
from prometheus.match_context import chances
from prometheus.schema import OPPONENT
from prometheus.steps import SHORTEST

CLOSE = 5   # minutes between the best moments of two changes that are told as one
LATE = 10   # minutes: the count needs a while, so its first point may come so long after a change
SURE = 1.5  # times the price: so clear is a change that needs no second proof
LENGTH = {"depth", "def_mid_gap", "mid_att_gap"}  # how long a team is, and its parts
# In 1 of so many matches in which nothing has changed there is something in the list anyway, when the match is over; and
# something with high confidence. Counted in 5,600 shuffled matches (Day 34 and 36, checks/plot_list.py).
FALSE_ALARMS = {"any": 20, "high": 350}
MOMENT = ("minute", "earliest", "latest")         # when a change was, and when it may also have been


@dataclass
class Entry:
    """One change. All minutes count from the beginning of the half. Minute 0 of the second one: half-time."""
    team: str                # "home", "away" or "both"
    period: int
    minute: float            # when it was. The clearest player decides, without any the metric that shows it best
    earliest: float          # and when it may also have been
    latest: float
    known: float             # the minute in which a live match has known it, by whichever rule was the first
    moves: list = field(default_factory=list)    # rows of player_moves()
    metrics: list = field(default_factory=list)  # rows of team_changes(), hardly ever more than two
    counted: list = field(default_factory=list)  # rows of episodes(): how long the team was not as usual
    places: float | None = None  # since half-time the team stands in another way: the minute in which that was known

    @property
    def lasts(self):
        """Does the count say so? Not when the half was over before that."""
        return any(one["verdict"] == "lasting" for one in self.counted)

    @property
    def kind(self):
        """"game" when that is played elsewhere, "both" when the teams play farther apart or closer together, "team" when
        one of them plays in another way, "players" when somebody goes to another place and nothing else has changed."""
        about = {part["kind"] for part in self.metrics + self.counted}
        return "game" if "game" in about else "both" if self.team == "both" else (
            "team" if self.metrics or self.lasts or self.places is not None else "players")

    @property
    def seen_in(self):
        """Everything that is not what it was: the names of the metrics, and "places"."""
        names = {"places"} if self.moves or self.places is not None else set()
        return names.union(*({one["metric"], *one["also"]} for one in self.metrics),
                           *(one["about"] for one in self.counted))

    @property
    def begin(self):
        """The first minute in which it may have been going on: a slow change begins long before its best moment."""
        return min([self.earliest, *(span(one)[0] for one in self.metrics)])

    @property
    def farther(self):
        """An entry of both teams: do they play farther apart now (True), or closer together?"""
        return grows(self.metrics[0]) if self.metrics else self.counted[0]["about"][BETWEEN]

    @property
    def proofs(self):
        """What speaks for it, each on its own: "places", "metric", "players", "teammates", and "count" when it lasts.

        A teammate who moves is a second proof beside somebody whose own move is clear without any help. The gap between
        the teams is one proof, although both of them see it.
        """
        alone = any(one["strength"] > PLAYER_PRICE for one in self.moves)
        there = {"places": self.places is not None, "metric": self.metrics, "players": self.moves,
                 "teammates": alone and len(self.moves) > 1, "count": self.lasts}
        return [name for name, proof in there.items() if proof]

    @property
    def clear(self):
        """How clear it is: of its clearest metric or player, in times of what it takes alone (1 = just enough)."""
        return max([one["strength"] / PLAYER_PRICE for one in self.moves]
                   + [one["strength"] / PRICE for one in self.metrics], default=0)

    @property
    def confidence(self):
        """"high" when two proofs agree, or when one alone is SURE times as clear as it has to be. "medium" otherwise."""
        return "high" if len(self.proofs) > 1 or self.clear > SURE else "medium"

    def add(self, name, row):
        """One more proof. name: the list it goes into, row: with a column `known`."""
        getattr(self, name).append(row)
        self.known = np.fmin(self.known, row["known"])


def grows(one):
    """Is the metric of this change larger than before? one: a row of team_changes()"""
    return np.nansum([one[f"now_{phase}"] - one[f"was_{phase}"] for phase in PHASES]) > 0


def span(change):
    """From when to when it may have been going on: (the first minute, the last one). A slow change takes its time.

    change: an Entry, a Change, or a row of team_changes() or player_moves()
    """
    def its(name, otherwise=None):
        return change.get(name, otherwise) if isinstance(change, dict) else getattr(change, name, otherwise)

    return min(its("earliest"), its("begin", its("earliest"))), max(its("latest"), its("end", its("latest")))


def overlap(one, other):
    """May two changes have been going on at the same time? one, other: as in span()"""
    (begin, end), (its_begin, its_end) = span(one), span(other)
    return begin <= its_end and its_begin <= end


def together(moves):
    """The rows of player_moves() of one team in one half in groups: at most NEAR minutes from one to the next.

    In time order, and of those in the same minute the clearest first.
    """
    moves = moves.sort_values(["minute", "strength"], ascending=[True, False], kind="stable")
    return [rows.to_dict("records") for _, rows in moves.groupby((moves["minute"].diff() > NEAR).cumsum())]


def one_list(changes, moves, counted, places):
    """The entries of the list, in time order.

    changes: from team_changes(), moves: from player_moves(), both with a column `known` (known_live)
    counted: from episodes(), with a column `about`: {what was not as usual: is it more than normal?}, of both phases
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

    for one in changes[changes["kind"] != "both"].to_dict("records"):
        same = [entry for entry in entries if (entry.team, entry.period) == (one["team"], one["period"])
                and one["kind"] == "team" and entry.kind != "game" and not entry.metrics
                and overlap(entry, one) and abs(entry.minute - one["minute"]) <= CLOSE]
        if not same:
            entries.append(Entry(one["team"], one["period"], one["minute"], one["earliest"], one["latest"], np.nan))
        min(same, key=lambda entry: abs(entry.minute - one["minute"]), default=entries[-1]).add("metrics", one)

    for rows in seen_by_both(changes[changes["kind"] == "both"].to_dict("records")):
        whose = [entry for entry in entries if entry.period == rows[0]["period"] and explains(entry, rows[0])]
        if not whose:
            whose = [Entry("both", *(rows[0][name] for name in ("period", *MOMENT)), np.nan)]
            entries += whose
        for entry in whose:
            for one in rows:
                entry.known = np.fmin(entry.known, one["known"])  # the opponents may be the first to see it
                if entry.team in (one["team"], "both"):
                    entry.metrics.append(one)
            if not entry.moves and entry.places is None:          # now there may be a clearer metric than before
                entry.metrics.sort(key=lambda one: -one["strength"])
                entry.minute, entry.earliest, entry.latest = (entry.metrics[0][name] for name in MOMENT)

    nearly = (counted["verdict"] == "open") & (counted["points"] >= LASTS / 2)
    for one in counted[(counted["verdict"] == "lasting") | nearly].to_dict("records"):
        begin, about = one["begin"] / 60, set(one["about"])
        own = {one["team"], "both"} | ({OPPONENT[one["team"]]} if about == {BETWEEN} else set())
        before = [entry for entry in entries if entry.team in own and entry.period == one["period"]
                  and entry.begin < begin and (entry.kind == "game") == (one["kind"] == "game")]
        reasons = [entry for entry in before if entry.seen_in & about] or [
            entry for entry in before if entry.metrics and about - {"places", BETWEEN} and begin <= entry.latest + LATE]
        if not reasons:
            if one["verdict"] == "open":
                continue
            entries.append(Entry("both" if about == {BETWEEN} else one["team"], one["period"], begin - MINUTES / 2,
                                 begin - MINUTES, begin, np.nan))
        entry = max(reasons, key=lambda entry: entry.minute, default=entries[-1])
        if entry.team != OPPONENT[one["team"]]:  # the opponents have changed, and this team only sees it
            entry.add("counted", one | {"known": one["known"] / 60})
    return sorted(entries, key=lambda entry: (entry.period, entry.minute, entry.team))


def seen_by_both(rows):
    """The changes of the gap between the teams, each of them once: a list of one or two rows, the clearer one first.

    rows: from team_changes(), of the kind "both". The two teams see it at the same time and in the same direction
    """
    rows, pairs = sorted(rows, key=lambda one: -one["strength"]), []
    while rows:
        one = rows.pop(0)
        same = [other for other in rows if (other["team"], other["period"]) == (OPPONENT[one["team"]], one["period"])
                and grows(other) == grows(one) and overlap(other, one)]
        pairs.append([one, *same[:1]])
        rows = [other for other in rows if other is not pairs[-1][-1]]
    return pairs


def explains(entry, gap):
    """Is this change of one team the reason why the gap between both teams has changed? gap: from seen_by_both()"""
    longer = any(LENGTH & {one["metric"], *one["also"]} and overlap(one, gap) for one in entry.metrics)
    return longer or (entry.places is not None and overlap(entry, gap))


def known_live(changes, moves, phases, seen, context, places):
    """The same two tables with a column `known`: the minute in which a live match has known this change.

    A live match only has the minutes so far. So they are asked again from the change on, minute by minute, until the
    same rule finds it: a change of the same metric (or of one that belongs to it), or a step of the same player, that
    may be at the same time. The other arguments are those of all_changes(), places is what new_places() says.
    """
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
                    if any(overlap(one, change) for metric in (one.metric, *one.also) for change, *_ in metric_changes(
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
                    if one.player_id in steps and any(overlap(one, step) for step in steps[one.player_id].itertuples()):
                        known[id(moves)][index] = minute
                        del wanted[index]
            half_before = since_last_change(metrics, {metric: metric_changes(metric, *one, half_before.get(metric))
                                                      for metric, one in metrics.items()})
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
    typical = [[scores[one["team"], phase].loc[one[phase]] for phase in PHASES if pd.notna(one[phase])]
               for one in counted.to_dict("records")]
    counted["about"] = [{moment["what"]: bool(moment["now"] > moment["normal"]) for moment in both} for both in typical]
    return one_list(changes, moves, counted, places)
