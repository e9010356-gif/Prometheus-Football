"""A record that is made up, with one change for each of the four charts. Every number in it can be worked out on paper.

It is a real one: validate_record() accepts it. So the charts do not need a match for their tests, and not even the engine.
"""
import numpy as np

from hand_made import SPOTS
from prometheus.record import VERSION

MINUTES = 48                                        # of the second half, in which everything happens
MOVERS = {"5 A. van Berg": (18, 24, 30, 4.0), "31 B. Tal": (-9, 12, 15, 3.0)}  # ahead, left, meters, usual: their way
NAMES = ["5 A. van Berg", "31 B. Tal", "2 C", "3 D", "4 E", "6 F", "7 G", "8 H", "9 I", "10 J"]


def metric():
    """Without the ball: 41 and 38 m by turns for 20 minutes, then 31 and 29 m. With the ball 51 and 49 m, then 46 and 44. In
    two of the first minutes nothing is played, so there are 9 minutes of play without the ball with 39.5 m on average. And
    the half before, 41.125 m, counts for 4 more. Together that is 40 m: (9 * 39.5 + 4 * 41.125) / 13."""
    first, second = np.arange(MINUTES) < 20, np.arange(MINUTES) % 2 == 0
    def minutes(a, b, c, d, seconds):
        values = np.where(first, np.where(second, a, b), np.where(second, c, d)).tolist()
        return {"values": [*values[:6], None, None, *values[8:]], "play": [seconds] * 6 + [0.0] * 2 + [seconds] * (MINUTES - 8)}
    return {
        "about": "metric", "team": "away", "metric": "width", "name": "Width", "unit": "m", "also": [], "pace": "suddenly",
        "begin": 20, "end": 20, "minute": 20, "earliest": 18, "latest": 23, "until": None,
        "with": {"was": 50.0, "now": 45.0, "usual": 3.0, "expected": None, "ball": [50.0, 40.0]},
        "without": {"was": 40.0, "now": 30.0, "usual": 2.5, "expected": 38.0, "ball": [60.0, 50.0]},
        "chart": {"kind": "over_time", "behind": [0, MINUTES],
                  "with": minutes(51.0, 49.0, 46.0, 44.0, 40.0) | {"before": None, "normal": {"level": 50.0, "range": 8.0}},
                  "without": minutes(41.0, 38.0, 31.0, 29.0, 30.0) | {
                      "before": {"value": 41.125, "play": 240.0}, "normal": {"level": 40.0, "range": 4.0}}}}


def players():
    """Two home players go to another place, and 14 K comes on for 10 J. The others stay where they are."""
    chart, moves = [], []
    for name, spot in zip(NAMES, SPOTS):
        ahead, left, meters, usual = MOVERS.get(name, (0, 0, 0, 0))
        was, now = ([float(one) for one in place] for place in (spot, spot + (ahead, left)))
        chart.append({"player": name, "goes": name in MOVERS, "was": {"with": was, "without": was},
                      "now": None if name == "10 J" else {"with": now, "without": now}})
        if name in MOVERS:
            moves.append({"player": name, "minute": 25, "earliest": 25, "latest": 25, "until": None, "known": 30,
                          "phase": "without", "was": was, "now": now, "from": "back", "to": "front left", "meters": meters,
                          "usual": usual, "words": f"from back to front left, {meters} m"})
    last = chart[-1]["was"]
    chart.append({"player": "14 K", "goes": False, "was": None, "now": last})
    return {"about": "players", "team": "home", "moves": moves, "chart": {"kind": "on_the_pitch", "players": chart}}


def places():
    """All ten places of the away team are 5 m farther up (4 m) and to the left (3 m). 2 C stands most on two of them."""
    def spots(way, names):
        return [{"player": name, "at": [float(one) for one in spot + way]} for name, spot in zip(names, SPOTS)]
    one = {"was": spots((0, 0), NAMES), "now": spots((4, 3), [*NAMES[:3], *NAMES[2:-1]])}
    return {"about": "places", "team": "away", "known": 6, "with": {"moved": 5.0, "usual": 4.1},
            "without": {"moved": 5.0, "usual": 3.5}, "chart": {"kind": "ten_places", "with": one, "without": one}}


def count():
    """The home team, not as usual from 30:00 to 36:00 (answers())."""
    return {"about": "count", "team": "home", "begin": 30, "end": 36, "points": 5, "needed": 9, "lasts": False,
            "with": {"what": "width", "name": "Width", "unit": "m", "now": 41.0, "normal": 50.0},
            "without": {"what": "places", "name": "The ten places", "unit": "m", "now": 5.1, "normal": 0.0},
            "chart": {"kind": "score"}}


def answers(phase):
    """The answers about the home team, one per minute from 5:00 on, each with something new of 10 seconds ago.

    With the ball: at 30:00 and 31:00 it is not as usual, and at 32:00 that is said again, but nobody has played since. At
    33:00 it is because of where the game is. At 20:00 it was not as usual, either, and at 25:00 there is no answer.
    Without the ball: from 34:00 to 36:00. The last one is as near to the edge as it can be.
    And in front of them stands one of the first half. It says "not as usual" as well, but this is another half.
    """
    above = {"with": {20: 1.3, 30: 1.2, 31: 1.4, 32: 1.4, 33: 1.5}, "without": {34: 1.1, 35: 2.6, 36: 1.01}}[phase]
    minutes = [*range(5, MINUTES + 1)]
    here = [(phase, minute) != ("with", 25) for minute in minutes]
    def each(value):
        return [value(minute) if known else None for minute, known in zip(minutes, here)]
    second = {
        "period": [2] * len(minutes), "minute": minutes,
        "score": each(lambda minute: above.get(minute, 1.0 if minute == 10 else 0.5)),
        "what": each(lambda minute: "line_height" if minute == 33 else "width" if phase == "with" else "places"),
        "now": each(lambda minute: 41.0), "normal": each(lambda minute: 50.0), "confidence": each(lambda minute: "high"),
        "age": [70.0 if (phase, minute) == ("with", 32) else 10.0 for minute in minutes],
        "no_decision": [None if known else "too little play" for known in here]}
    first = {"period": 1, "minute": {"with": 36, "without": 31}[phase], "score": 1.7, "what": "width", "now": 41.0,
             "normal": 50.0, "confidence": "high", "age": 10.0, "no_decision": None}
    return {"team": "home", "phase": phase, **{name: [first[name], *second[name]] for name in second}}


def a_change(kind, team, minute, *facts, **more):
    part = {"play": 10.0, "shots": {"home": 1, "away": 0}, "balls_won": {"home": 2, "away": 3}}
    return {"kind": kind, "team": team, "farther": None, "period": 2, "minute": minute, "earliest": minute, "latest": minute,
            "known": 40, "unseen_since": None, "score": {"home": 1, "away": 0}, "same_time": [], "confidence": "high",
            "proofs": [facts[0]["about"]], "clear": 1.5, "in_view": 1.0, "facts": [*facts], "before": part, "after": part} | more


def a_record():
    def event(period, minute, kind, team, home):
        return {"period": period, "minute": minute, "clock": "", "kind": kind, "team": team, "what": kind,
                "score": {"home": home, "away": 0}}
    one_half = {"play": 20, "in_view": 20, "would_see": {"team": [5, 40], "home": [5, 40], "away": None}}
    return {
        "version": VERSION, "match": "by_hand", "title": "FC Eins - SV Zwei, 2 January 2027", "source": "nobody, it is made up",
        "clubs": {"home": "FC Eins", "away": "SV Zwei"}, "score": {"home": 1, "away": 0},
        "halves": [{"period": 1, "minutes": 45.5, **one_half}, {"period": 2, "minutes": 47.9, **one_half}],
        "large_change": {"team": 5, "player": 15}, "false_alarms": {"any": 20, "high": 350},
        "events": [event(1, 30.0, "goal", "away", 0), event(2, 0.0, "half_time", None, 0), event(2, 5.2, "goal", "home", 1),
                   event(2, 20.5, "substitution", "away", 1), event(2, 30.0, "yellow_card", "home", 1),
                   event(2, 33.3, "red_card", "away", 1)],
        "changes": [a_change("team", "away", 0, places(), same_time=["substitution, away (14 K for 10 J)"]),
                    a_change("team", "away", 20, metric(), earliest=18, latest=23),
                    a_change("players", "home", 25, players(), count())],
        "as_usual": [answers("with"), answers("without")]}
