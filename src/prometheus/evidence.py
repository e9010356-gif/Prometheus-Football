"""From the tables of the engine to the record of a match: every change as facts, and every fact with its chart (Day 38).

record.py says what a record is. Here one is made. Nothing is decided any more: what has changed, when, and how sure that is
has been found before (change_list.py). But three things are added that the list does not say, and a coach should know:

  What is usual.  Next to what has changed stands how far the same thing strays when nothing has changed (`usual`).
  What speaks against it.  When the game is played near its own goal, a team is narrower anyway. So next to every metric
      stands what it would be now if only the ball had gone somewhere else (`expected`). When that is about the same as what
      it is now, the team may have changed nothing.
  What came after it.  The shots and the balls won of both teams, before the change and after it. That one thing comes after
      another does not prove that it is the reason, and the record never says so.

  make_record()   the record of a whole match, or of the minutes that have been played so far
  metric_fact(), places_fact(), count_fact(), Players.fact()  one fact with its chart
"""
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd

from prometheus.change_list import FALSE_ALARMS
from prometheus.changes import (PLAYER_NOISE, PLAYER_TABLE, WHEN, average_of, halves_of, in_front_of, own_strays,
                                player_series, same_picture, way_of)
from prometheus.deviation import MINUTES
from prometheus.display import NAMES, called, digits, mmss, move_in_words, place_in_words, unit
from prometheus.lasting import LASTS, PHASES
from prometheus.match_context import circumstances
from prometheus.matches import source, title
from prometheus.normal_profile import (MINUTE_NOISE, PLACE_LIMIT, RANGE, START, normal_range, places_apart, usual_stray)
from prometheus.record import VERSION, behind, two_levels
from prometheus.schema import TEAMS
from prometheus.sight import DROP, WAY
from prometheus.steps import SHORTEST
from prometheus.time_windows import frames_in

AROUND = 10  # minutes before a move and after it: the ten who play most of them are on its chart
BALL = "ball_depth"
NO_MATTER = {BALL, "centroid_y"}  # how far up the pitch the ball is says nothing about these two
SIDES = {phase: slice(2 * number, 2 * number + 2) for number, phase in enumerate(PHASES)}  # columns of player_series()
ANSWER = ["what", "now", "normal", "confidence", "age", "no_decision"]  # of deviation(): what the chart `score` needs, too


def plain(value, places=1):
    """A number as exact as it is said, or None: there is none (NaN). With places=0 a whole one."""
    if value is None or not math.isfinite(value):
        return None
    value = round(float(value), places) + 0.0  # + 0.0: not -0.0
    return value if places else int(value)


def minute(value):
    """A time in minutes, whole ones without a point. None: there is none (NaN)."""
    return plain(value, 2 if value % 1 else 0)


def spot(ahead, left):
    """Where somebody stands: meters ahead of the centre of his team, and to the left of it. None: nobody knows."""
    return None if math.isnan(ahead) else [plain(ahead), plain(left)]


# ---------------------------------------------------------------- a metric, minute by minute

def over_time(metric, half, normals, split, begin=None, end=None):
    """The chart of a metric in one half: its average in every minute, with the ball and without it.

    half: (period, series, before, found) from changes.halves_of(), normals: {phase: Normal} of this team and half
    split: {phase: metric table} of the team
    begin, end: the minutes behind the fact (`behind`). Before them, or after them, there is another change. None: there is
                none in this half

      values  one for every minute. None: nothing was played, or it was seen in another way than most of the half
      play    how many seconds of play are behind each of them
      before  what the half remembers of the one before, and for how many seconds of play that counts. None: nothing, or
              something else has changed in between
      normal  what is normal for this team in this half, and how far an average of five minutes may be from it
    """
    _, series, before, _ = half
    values, play, view = series[metric]
    play, memory = same_picture(play, view), before and begin is None and in_front_of(view, before[metric])
    chart = {"kind": "over_time", "behind": [begin or 0, len(values) if end is None else end]}
    exact = digits(metric) + 1  # one digit more than is said
    for column, phase in enumerate(PHASES):
        level, counts = (part[0, column] for part in memory) if memory else (math.nan, 0)
        normal = normals[phase].average[metric]
        chart[phase] = {
            "values": [plain(one, exact) if minutes else None for one, minutes in zip(values[:, column], play[:, column])],
            "play": [plain(60 * minutes) for minutes in play[:, column]],
            "before": {"value": plain(level, exact), "play": plain(60 * counts)} if counts else None,
            "normal": None if math.isnan(normal) else {
                "level": plain(normal, digits(metric)),
                "range": plain(normal_range(normals[phase], phase, split[phase], MINUTES)[metric], digits(metric))}}
    return chart


def usual_step(chart, phase, metric, begin, end):
    """How far two such levels may be apart when nothing has changed: 19 of 20 are nearer. NaN: nothing was played."""
    _, play, in_front = behind(chart, phase)
    own, usual = chart[phase], MINUTE_NOISE[phase][metric]
    strays, = own_strays(np.array(own["values"], dtype=float)[:, None] / usual, np.array(own["play"])[:, None] / 60)
    way = way_of(len(play), begin + in_front, end + in_front)
    with np.errstate(divide="ignore", invalid="ignore"):
        return RANGE * usual * strays / np.sqrt((play * (way - (way * play).sum() / play.sum()) ** 2).sum())


def follows_the_ball(table, metric, period, begin):
    """By how many meters does a metric grow with every meter that the ball is farther from the own goal?

    table: the metric table of one phase. The other half, the minutes before the change and those after it all have a level
    of their own, so each of them is asked alone, and then all three together.
    """
    known = table[[metric, BALL]].dropna()
    later = (table["period"] == period) & (table["timestamp"] > 60 * begin)
    apart = known - known.groupby([part[known.index] for part in (table["period"], later)]).transform("mean")
    with np.errstate(invalid="ignore"):  # 0 / 0: nothing was played
        return np.divide((apart[metric] * apart[BALL]).sum(), (apart[BALL] ** 2).sum())


def metric_fact(one, half, normals, split):
    """A metric has left its level. one: a row of team_changes(), the rest as in over_time().

    For each phase (None: nothing was played in it before the change, or after it):

      was, now  the level before the change, and the one after it
      usual     how far these two may be apart when nothing has changed
      expected  what it would be now if only the ball had gone somewhere else. None: that says nothing about this metric
      ball      how far the ball was from the own goal line before the change, and how far it is after it
    """
    metric, begin, end = one["metric"], one["begin"], one["end"]
    period, _, _, found = half
    times = [(change.begin, change.end) for change, *_ in found[metric]]
    number = times.index((begin, end))
    earlier = times[number - 1][1] if number else None
    later = times[number + 1][0] if number + 1 < len(times) else None
    chart, ball = (over_time(name, half, normals, split, earlier, later) for name in (metric, BALL))
    fact = {"about": "metric", "team": one["team"], "metric": metric, "name": NAMES[metric], "unit": unit(metric),
            "also": [*one["also"]], "pace": one["pace"], **{when: minute(one[when]) for when in WHEN}, "until": later}
    for phase in PHASES:
        was, now, fact[phase] = one[f"was_{phase}"], one[f"now_{phase}"], None
        if was == was and now == now:
            before, after = two_levels(ball, phase, begin, end)
            slope = math.nan if metric in NO_MATTER else follows_the_ball(split[phase], metric, period, one["minute"])
            usual = usual_step(chart, phase, metric, begin, end)
            fact[phase] = {**{name: plain(value, digits(metric)) for name, value in (
                ("was", was), ("now", now), ("usual", usual), ("expected", was + slope * (after - before)))},
                "ball": [plain(before), plain(after)]}
    return fact | {"chart": chart}


# ---------------------------------------------------------------- the players, before and after

class Players:
    """Where the players of a team stand in every minute, and when they go to another place."""

    def __init__(self, split, seen, entries):
        """split: {phase: metric table}, seen: {phase: rows of looks()}, entries: from all_changes(). All of one team."""
        ends = split[PHASES[0]].groupby("period")["timestamp"].max()
        self.series = {period: player_series(seen, period, math.ceil(end / 60)) for period, end in ends.items()}
        self.steps = {}  # (player, period) -> the minutes in which he goes to another place
        for entry in entries:
            for one in entry.moves:
                self.steps.setdefault((one["player_id"], entry.period), []).append(one["minute"])

    def stands(self, player, period, at, after):
        """The minutes in which he stands where he stands right before minute `at`, or right after it: values, play.

        That is from his last step until his next one. When he has made none so far in this half, the one before counts, too.
        """
        steps = self.steps.get((player, period), [])
        if after:
            parts = [(period, at, min((step for step in steps if step > at), default=None))]
        else:
            last = max((step for step in steps if step < at), default=None)
            parts = [(period, last or 0, at)]
            if last is None:
                parts.insert(0, (period - 1, max(self.steps.get((player, period - 1), [0])), None))
        known = [[part[begin:end] for part in self.series[half][player]] for half, begin, end in parts
                 if player in self.series.get(half, {})]
        return [np.vstack(part) for part in zip(*known)] if known else [np.empty((0, 4))] * 2

    def ten(self, period, begin, end, movers, latest):
        """The ten players who are there most in the latest AROUND minutes between two others, or in the first ones.

        Only minutes in which somebody is in view count. A mover who plays in some of them is among the ten in any case.
        """
        play = {player: one[1][begin:end, ::2].sum(axis=1) for player, one in self.series.get(period, {}).items()}
        known = np.flatnonzero(sum(play.values())) if play else np.array([], dtype=int)
        known = known[-AROUND:] if latest else known[:AROUND]
        most = {player: one[known].sum() for player, one in play.items() if one[known].any()}
        return sorted(most, key=lambda player: (player not in movers, -most[player]))[:10]

    def on_the_pitch(self, period, at):
        """The chart of players who go to another place: where the team stands before that, and after it.

        at: {player: the minute in which he goes}. Everybody has a place with the ball and one without it (spot), or None:
        he was not on the pitch. But whoever goes to another place has both, before and after, and so there may be eleven:
        he has come on after the first of them went, or has gone off before the last one did
        """
        first, last, players = min(at.values()), max(at.values()), []
        there = {"was": self.ten(period, 0, first, at, True) if first >= SHORTEST else self.ten(period - 1, 0, None, at, True),
                 "now": self.ten(period, last, None, at, False)}
        there = {name: [*dict.fromkeys([*ten, *at])] for name, ten in there.items()}
        for player in dict.fromkeys(there["was"] + there["now"]):
            row = {"player": called(player), "goes": player in at}
            for name, otherwise in (("was", first), ("now", last)):
                values, play = self.stands(player, period, at.get(player, otherwise), name == "now")
                row[name] = {phase: spot(*average_of(values[:, two], play[:, two])) for phase, two in SIDES.items()} if (
                    player in there[name]) else None
            players.append(row)
        return {"kind": "on_the_pitch", "players": players}

    def usual_way(self, player, period, at, phase):
        """How far his average place may be from the one before when he has not moved: 19 of 20 are nearer."""
        (was, before), (now, after) = ([part[:, SIDES[phase]] for part in self.stands(player, period, at, later)]
                                       for later in (False, True))
        usual = np.array(PLAYER_NOISE[phase])
        strays = own_strays(np.vstack([was, now]) / usual, np.vstack([before, after]), PLAYER_TABLE)
        with np.errstate(divide="ignore"):
            return RANGE * np.hypot(*(usual * strays)) * np.sqrt(1 / before[:, 0].sum() + 1 / after[:, 0].sum())

    def fact(self, entry):
        """Somebody goes to another place, alone or with teammates: one of `moves` for each of them.

          minute, earliest, latest  when that was, and when it may also have been
          until        the minute in which he goes on to somewhere else. None: he stays until the end of the half
          known        the minute in which a live match knows it
          phase        with the ball or without it: in which of them was, now, meters and usual are measured
          was, now     where he stands (spot); from, to: the same in words
          meters       how far that is; usual: how far it may be when he has not moved; words: what he does
        """
        moves, at = [], {one["player_id"]: one["minute"] for one in entry.moves}
        for one in entry.moves:
            player, there = one["player_id"], {name: (one[f"{name}_ahead"], one[f"{name}_left"]) for name in ("was", "now")}
            # player_moves() measures without the ball, but with it when there is too little play without it.
            without = average_of(*self.stands(player, entry.period, at[player], False))[SIDES["without"]]
            phase = "without" if np.allclose(without, there["was"]) else "with"
            next_one = min((step for step in self.steps[player, entry.period] if step > at[player]), default=math.nan)
            moves.append({
                "player": called(player), **{when: minute(one[when]) for when in ("minute", "earliest", "latest")},
                "until": minute(next_one), "known": minute(one["known"]), "phase": phase,
                **{name: spot(*place) for name, place in there.items()}, "from": place_in_words(*there["was"]),
                "to": place_in_words(*there["now"]), "meters": plain(one["meters"], 0),
                "usual": plain(self.usual_way(player, entry.period, at[player], phase)),
                "words": move_in_words(SimpleNamespace(**one))})
        return {"about": "players", "team": entry.team, "moves": moves, "chart": self.on_the_pitch(entry.period, at)}


# ---------------------------------------------------------------- the ten places, and the count

def places_fact(entry, remembered):
    """Since half-time a team stands in another way. remembered: from match_normals()

    For each phase how far the ten places have moved on average, and how far they may (usual). The chart has the ten places
    of both halves, from the deepest to the highest one, and who stands there most.
    """
    fact, chart = {"about": "places", "team": entry.team, "known": minute(entry.places)}, {"kind": "ten_places"}
    for phase in PHASES:
        first, second = (remembered[entry.team, phase, half] for half in (entry.period - 1, entry.period))
        far = places_apart(second, first)
        fact[phase] = chart[phase] = None
        if len(far):
            usual = PLACE_LIMIT * usual_stray(far.index, phase, second.seconds, first.seconds).mean()
            fact[phase] = {"moved": plain(far.mean()), "usual": plain(usual)}
            chart[phase] = {name: [{"player": called(one.player_id), "at": spot(one.ahead, one.left)}
                                   for one in half.places.loc[far.index].itertuples()]
                            for name, half in (("was", first), ("now", second))}
    return fact | {"chart": chart}


def count_fact(one, scores):
    """A team is not as usual, again and again. one: a row of episodes(), scores: {(team, phase): table} from deviation()

      begin, end     its first answer "not as usual" and its last one. Each of them looks back at the last five minutes
      points         how many there are; needed: with so many it lasts. lasts = False: the half was over before that
      with, without  the answer that describes them best: what is not as usual, its value then, and its normal one
    """
    fact = {"about": "count", "team": one["team"], "begin": minute(one["begin"] / 60), "end": minute(one["end"] / 60),
            "points": int(one["points"]), "needed": LASTS, "lasts": one["verdict"] == "lasting"}
    for phase in PHASES:
        fact[phase] = None
        if pd.notna(one[phase]):
            answer = scores[one["team"], phase].loc[one[phase]]
            what = answer["what"]
            fact[phase] = {"what": what, "name": NAMES[what], "unit": unit(what),
                           "now": plain(answer["now"], digits(what)), "normal": plain(answer["normal"], digits(what))}
    return fact | {"chart": {"kind": "score"}}


# ---------------------------------------------------------------- what belongs to a whole change

def in_view(entry, phases):
    """In which share of the play of this half is everybody in view whom the change needs: one team, or both of them?"""
    table = pd.concat(phases[TEAMS[0] if entry.team == "both" else entry.team].values())
    table = table[(table["period"] == entry.period) & table["missing"].notna()]  # every frame of open play
    return ((table["missing"] == 0) & ((entry.team != "both") | (table["opponents_missing"] == 0))).mean()


def unseen_since(entry, could, first_half):
    """What is another one after half-time may have changed earlier, when nobody could see that any more: since which minute
    of the first half? None: it was at half-time. could: from sight(), first_half: how many minutes it has"""
    if entry.latest > 0:
        return None
    team = bool(entry.metrics) or entry.team == "both"           # which change was it: one of a team, or of a player?
    player = bool(entry.moves) or entry.places is not None
    asked = [could.loc[entry.period - 1, who] for who, yes in (("team", team), (entry.team, player)) if yes]
    last = max((there[1] for there in asked if there), default=0)
    return last if first_half - last > START else None


def what_happens(split, events, won, period, begin, end):
    """Between two minutes of a half: minutes of open play, and the shots and the balls won of both teams."""
    def here(rows):
        return rows[(rows["period"] == period) & (rows["timestamp"] > 60 * begin) & (rows["timestamp"] <= 60 * end)]

    frames = sum(len(here(table[table["missing"].notna()])) for table in split.values())
    counted = {"shots": here(events[events["type"] == "shot"]), "balls_won": here(won)}
    return {"play": plain(frames / frames_in(split[PHASES[0]], 1)),
            **{name: {team: int((rows["team"] == team).sum()) for team in TEAMS} for name, rows in counted.items()}}


def score(home, away):
    return {"home": int(home), "away": int(away)}


def how_unusual(value):
    """A score as it is said. 1 is the edge, and rounding must not take an answer back over it: 1.003 is said as 1.01."""
    return 1.01 if value > 1 and plain(value, 2) == 1 else plain(value, 2)


def as_usual(team, phase, table):
    """Does a team play as usual? One answer for every minute, as lists: the numbers of the chart `score`.

    age: how many seconds ago the newest play behind an answer was. With nothing new it proves nothing new (lasting.py)
    """
    return {"team": team, "phase": phase, "period": [int(period) for period in table["period"]],
            "minute": [minute(seconds / 60) for seconds in table["timestamp"]],
            "score": [how_unusual(one) for one in table["score"]],
            **{name: [None if pd.isna(one) else one if isinstance(one, str) else plain(one, 2) for one in table[name]]
               for name in ANSWER}}


def make_record(name, clubs, entries, could, context, phases, seen, scores, normals, remembered, events, won):
    """The record of a match (record.py). With the tables of the first minutes it is the one that a live match has then.

    entries: from all_changes(), could: from sight(), context: from context_events(), phases: from phase_tables()
    seen: the rows of looks(), scores: from deviation(), both {(team, phase): table}; normals, remembered: match_normals()
    events: the event table, won: from balls_won()
    """
    ends = phases[TEAMS[0]][PHASES[0]].groupby("period")["timestamp"].max() / 60
    halves = {team: {half[0]: half for half in halves_of(phases[team])} for team in TEAMS
              if any(one["team"] == team for entry in entries for one in entry.metrics)}
    players = {team: Players(phases[team], {phase: seen[team, phase] for phase in PHASES},
                             [entry for entry in entries if entry.team == team]) for team in TEAMS
               if any(entry.moves and entry.team == team for entry in entries)}
    changes = []
    for entry in entries:
        now, same_time = circumstances(context, entry.period, entry.minute, entry.earliest, entry.latest)
        facts = [places_fact(entry, remembered)] if entry.places is not None else []
        facts += [metric_fact(one, halves[one["team"]][entry.period],
                              {phase: normals[one["team"], phase, entry.period] for phase in PHASES}, phases[one["team"]])
                  for one in entry.metrics]
        facts += [players[entry.team].fact(entry)] if entry.moves else []
        before = (entry.period, 0, entry.minute)  # right after half-time there is nothing before it: then the half before
        if entry.period > 1 and entry.minute < SHORTEST:
            before = (entry.period - 1, 0, math.inf)
        changes.append({
            "kind": entry.kind, "team": entry.team, "farther": bool(entry.farther) if entry.kind == "both" else None,
            "period": int(entry.period),
            **{when: minute(getattr(entry, when)) for when in ("minute", "earliest", "latest", "known")},
            "unseen_since": unseen_since(entry, could, ends.iloc[0]), "score": score(*now.split("-")),
            "same_time": [event for event in same_time if event != "half-time"], "confidence": entry.confidence,
            "proofs": entry.proofs, "clear": plain(entry.clear), "in_view": plain(in_view(entry, phases), 2),
            "facts": facts + [count_fact(one, scores) for one in entry.counted],
            "before": what_happens(phases[TEAMS[0]], events, won, *before),
            "after": what_happens(phases[TEAMS[0]], events, won, entry.period, entry.minute, math.inf)})
    return {
        "version": VERSION, "match": name, "title": title(name), "source": source(name), "clubs": clubs or None,
        "score": score(*context[["home", "away"]].iloc[-1]) if len(context) else score(0, 0),
        "halves": [{"period": period, "minutes": plain(ends[period], 2), "play": plain(half["play"], 0),
                    "in_view": plain(half["in_view"], 0),
                    "would_see": {who: None if half[who] is None else [*half[who]] for who in ("team", *TEAMS)}}
                   for period, half in could.to_dict("index").items()],
        "large_change": {"team": DROP, "player": WAY}, "false_alarms": {**FALSE_ALARMS},
        "events": [{"period": int(one.period), "minute": plain(one.timestamp / 60, 2), "clock": mmss(one.timestamp),
                    "kind": one.kind, "team": one.team if one.team in TEAMS else None, "what": one.what,
                    "score": score(one.home, one.away)} for one in context.itertuples()],
        "changes": changes,
        "as_usual": [as_usual(team, phase, table) for (team, phase), table in scores.items()]}
