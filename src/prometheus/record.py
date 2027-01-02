"""One record for the report: everything that is said about a match, and next to it what proves it (Day 38).

The engine has found the changes. Now somebody has to tell them and to show them: main.py today, then a report of one page,
an app, a language model, a screen during the match. All of them get this record, one JSON file, and nothing else. So nobody
can say anything that the engine has not found, and nobody has to choose a picture for it.

  A change is a list of facts. A fact can be said in one sentence, and it brings the chart that proves it.

  about     what it says                                          its chart
  places    the team stands in another way since half-time        ten_places    the ten places in both halves
  metric    a metric has left its level, for example the width    over_time     this metric in every minute of the half
  players   somebody goes to another place                        on_the_pitch  the ten players before that and after it
  count     the team is not as usual, again and again             score         how far it is from its normal, every minute

The first fact says what has changed, so its chart is the first one to show. Whoever tells another fact shows the chart of
that one.

  1. A number is as exact as it is said. So every number in a text can be looked up in the record.
  2. A chart has all of its numbers in it. Nobody needs the positions of the match any more.
  3. A chart has to prove its fact. validate_record() works the numbers of the fact out again, from the chart alone. When
     they are not the same, it refuses the record.

What the parts of a record mean is written down in docs/code.md. evidence.py makes one from the tables of the engine, and
charts.py draws it. This file only knows its form, and so does everybody who reads one:

  validate_record()  has it the right form, and do its charts prove what it says?
  save_record(), load_record()  the file
  two_levels()       what the chart of a metric says about a change
  that_count()       which answers in the chart of a count are its points
"""
import json
import math
import os

import numpy as np

from prometheus.changes import WHEN, both_levels
from prometheus.display import digits
from prometheus.lasting import PHASES, REASONS
from prometheus.normal_profile import METRICS
from prometheus.schema import TEAMS

VERSION = 2  # a new number when something is added, or gets another meaning


# ---------------------------------------------------------------- the form
#
#   a type      float: any number; int: a whole one; str, bool
#   {a, b}      one of these words
#   {key: form} exactly these keys, in this order
#   [form]      a list
#   (form,)     the same, or None: there is no answer

def in_both(form):
    """{phase: form}, with the ball and without it. None: nothing was played in this phase."""
    return {phase: (form,) for phase in PHASES}


TYPES = {float: "a number", int: "a whole number", str: "a text", bool: "true or false"}
TEAM, SCORE = {*TEAMS}, {"home": int, "away": int}
SPOT = ([float],)  # meters ahead of the centre of the team, and to the left of it
OF_A_CHANGE = {"minute": float, "earliest": float, "latest": float}
FACTS = {
    "places": {"about": {"places"}, "team": TEAM, "known": float, **in_both({"moved": float, "usual": float}), "chart": {
        "kind": {"ten_places"}, **in_both({name: [{"player": str, "at": SPOT}] for name in ("was", "now")})}},
    "metric": {"about": {"metric"}, "team": TEAM, "metric": {*METRICS}, "name": str, "unit": {"m", "m²"},
               "also": [{*METRICS}], "pace": {"suddenly", "little by little", ""}, **dict.fromkeys(WHEN, float),
               "until": (float,), **in_both({"was": float, "now": float, "usual": (float,), "expected": (float,),
                                             "ball": [(float,)]}),
               "chart": {"kind": {"over_time"}, "behind": [int], **{phase: {
                   "values": [(float,)], "play": [float], "before": ({"value": float, "play": float},),
                   "normal": ({"level": float, "range": float},)} for phase in PHASES}}},
    "players": {"about": {"players"}, "team": TEAM, "moves": [{
        "player": str, **OF_A_CHANGE, "until": (float,), "known": (float,), "phase": {*PHASES}, "was": SPOT, "now": SPOT,
        "from": str, "to": str, "meters": int, "usual": (float,), "words": str}], "chart": {
            "kind": {"on_the_pitch"}, "players": [{"player": str, "goes": bool, **{
                name: ({phase: SPOT for phase in PHASES},) for name in ("was", "now")}}]}},
    "count": {"about": {"count"}, "team": TEAM, "begin": float, "end": float, "points": int, "needed": int, "lasts": bool,
              **in_both({"what": {*METRICS, "places"}, "name": str, "unit": str, "now": float, "normal": float}),
              "chart": {"kind": {"score"}}}}
PART = {"play": float, "shots": SCORE, "balls_won": SCORE}
FORM = {
    "version": {VERSION}, "match": str, "title": str, "source": (str,), "clubs": ({"home": str, "away": str},),
    "score": SCORE,
    "halves": [{"period": int, "minutes": float, "play": int, "in_view": int,
                "would_see": {name: ([int],) for name in ("team", *TEAMS)}}],
    "large_change": {"team": int, "player": int}, "false_alarms": {"any": int, "high": int},
    "events": [{"period": int, "minute": float, "clock": str, "kind": str, "team": (TEAM,), "what": str, "score": SCORE}],
    "changes": [{
        "kind": {"team", "players", "both", "game"}, "team": {*TEAMS, "both"}, "farther": (bool,), "period": int,
        **OF_A_CHANGE, "known": (float,), "unseen_since": (int,), "score": SCORE, "same_time": [str],
        "confidence": {"high", "medium"}, "proofs": [{*FACTS, "teammates"}], "clear": float, "in_view": float,
        "facts": [FACTS], "before": PART, "after": PART}],
    "as_usual": [{"team": TEAM, "phase": {*PHASES}, "period": [int], "minute": [float], "score": [(float,)],
                  "what": [({*METRICS, "places"},)], "now": [(float,)], "normal": [(float,)],
                  "confidence": [({"high", "medium", "low"},)], "age": [(float,)], "no_decision": [(str,)]}]}


def check(value, form, where):
    """Has this part of a record the right form? If not, a ValueError says what is wrong, and where."""
    if form is FACTS:  # each kind of them has a form of its own
        about = value.get("about") if isinstance(value, dict) else None
        check(about, {*FACTS}, f"{where}.about")
        form = FACTS[about]
    if isinstance(form, tuple):
        if value is None:
            return
        form, = form
    if isinstance(form, dict):
        if not isinstance(value, dict) or [*value] != [*form]:
            raise ValueError(f"{where} needs exactly these parts: {', '.join(form)}")
        for name, one in form.items():
            check(value[name], one, f"{where}.{name}")
    elif isinstance(form, list):
        if not isinstance(value, list):
            raise ValueError(f"{where} has to be a list")
        for number, one in enumerate(value):
            check(one, form[0], f"{where}[{number}]")
    elif isinstance(form, set):
        if not isinstance(value, (str, int)) or value not in form:
            raise ValueError(f"{where} is {value!r}. It has to be one of these: {', '.join(map(str, sorted(form)))}")
    elif isinstance(value, bool) != (form is bool) or not isinstance(value, (int, float) if form is float else form) or (
            form is float and not math.isfinite(value)):
        raise ValueError(f"{where} is {value!r}, and not {TYPES[form]}")


# ---------------------------------------------------------------- does the chart prove it?

def behind(chart, phase):
    """The minutes behind a fact about a metric: (values, minutes of play, how many rows are in front of minute 0).

    What the half remembers of the one before is one more row in front of them.
    """
    own, (begin, end) = chart[phase], chart["behind"]
    first = [own["before"]] if own["before"] else []
    values = [one["value"] for one in first] + own["values"][begin:end]
    seconds = [one["play"] for one in first] + own["play"][begin:end]
    return np.array(values, dtype=float)[:, None], np.array(seconds, dtype=float)[:, None] / 60, len(first) - begin


def two_levels(chart, phase, begin, end):
    """The level before a change and the one after it, from the chart `over_time` alone (changes.both_levels)."""
    values, play, in_front = behind(chart, phase)
    was, now = both_levels(values, play, begin + in_front, end + in_front)
    return float(was[0]), float(now[0])


def that_count(fact, change, answers):
    """Which answers are behind a count? {phase: [minute]}, so many of them as the fact has points.

    They say "not as usual" for a reason of this kind. And there is something new in each of them: when nobody has played
    since the last one, an answer is only said twice (lasting.py). answers: `as_usual` of the record
    """
    reasons, found = REASONS["game" if change["kind"] == "game" else "team"], {}
    for own in answers:
        if own["team"] == fact["team"]:
            newest = {}
            for period, minute, score, what, age in zip(*(own[name] for name in ("period", "minute", "score", "what", "age"))):
                if period == change["period"] and fact["begin"] <= minute <= fact["end"] and what in reasons and score > 1:
                    newest.setdefault(round(60 * minute - age, 2), minute)
            found[own["phase"]] = [*newest.values()]
    return found


def shows(fact, change, answers):
    """Does the chart of a fact show what the fact says? answers: `as_usual` of the record, the numbers of `score`"""
    chart, about = fact["chart"], fact["about"]
    said = [phase for phase in PHASES if fact.get(phase)]
    if about == "metric":
        near = 1.5 / 10 ** digits(fact["metric"])  # the numbers of both of them are rounded
        return all(np.allclose(two_levels(chart, phase, fact["begin"], fact["end"]),
                               (fact[phase]["was"], fact[phase]["now"]), rtol=0, atol=near) for phase in said)
    if about == "places":
        return all(abs(np.mean([math.dist(was["at"], now["at"]) for was, now in
                                zip(chart[phase]["was"], chart[phase]["now"], strict=True)]) - fact[phase]["moved"]) < 0.15
                   for phase in said)
    if about == "players":
        there = {one["player"]: one for one in chart["players"] if one["goes"]}
        return there.keys() == {one["player"] for one in fact["moves"]} and all(
            there[one["player"]][name] and there[one["player"]][name][one["phase"]] == one[name]
            for one in fact["moves"] for name in ("was", "now"))
    return fact["points"] == sum(map(len, that_count(fact, change, answers).values()))


def validate_record(record):
    """Is everything there, in its right form and order, and does every chart prove its fact? If not: a ValueError."""
    check(record, FORM, "record")
    times = [(change["period"], change["minute"]) for change in record["changes"]]
    if times != sorted(times):
        raise ValueError("the changes have to be in time order")
    for number, change in enumerate(record["changes"], start=1):
        if not change["earliest"] <= change["minute"] <= change["latest"]:
            raise ValueError(f"change {number} has to be between its earliest and its latest minute")
        if not change["facts"]:
            raise ValueError(f"change {number} has no fact")
        for fact in change["facts"]:
            if not shows(fact, change, record["as_usual"]):
                raise ValueError(f"change {number}: the chart {fact['chart']['kind']} does not show what is said")


# ---------------------------------------------------------------- the file

def in_lines(value, indent=0, width=200):
    """JSON that a person can read, too: what fits into one line stays there, and so does a list of numbers or words."""
    line = json.dumps(value, ensure_ascii=False, allow_nan=False)
    parts = list(value.values()) if isinstance(value, dict) else value if isinstance(value, list) else []
    if len(line) + indent <= width or not any(isinstance(one, (dict, list)) for one in parts):
        return line
    names = [f"{json.dumps(name)}: " for name in value] if isinstance(value, dict) else [""] * len(parts)
    new_line = "\n" + " " * (indent + 1)
    inside = ("," + new_line).join(name + in_lines(one, indent + 1, width) for name, one in zip(names, parts))
    return f"{line[0]}{new_line}{inside}{new_line[:-1]}{line[-1]}"


def save_record(path, record):
    """Check a record and write it to a JSON file."""
    validate_record(record)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        file.write(in_lines(record) + "\n")


def load_record(path):
    """Read a file of save_record(), and check it."""
    with open(path, encoding="utf-8") as file:
        record = json.load(file)
    if record.get("version") != VERSION:
        raise ValueError(f"{path} is written in format {record.get('version')}, but this program reads format {VERSION}")
    validate_record(record)
    return record
