"""Small hand-made halves whose averages can be worked out on paper, for the tests of the normal and the deviation.

In every table all metrics have the same value, so one of them ("width") stands for all. Five frames per second.
At the end: hand-made answers of deviation(), one letter per minute, for the tests of what comes after it.
"""
import numpy as np
import pandas as pd

from prometheus.normal_profile import METRICS, learn
from prometheus.places import ENOUGH

FPS = 5
SPOTS = np.array([(-13, 5), (-12, -5), (-11, 15), (-10, -15), (-1, 5), (0, -5), (1, 15), (2, -15), (21, 8), (23, -8)],
                 dtype=float)
NAMES = [f"h{number}" for number in range(1, 11)]


def a_table(*halves, fps=FPS):
    """The metric table of one phase. Each half is a list of (seconds, value): so long all metrics have this value.

    None instead of a value: the other phase, or the game is stopped. A function: the value at every second.
    """
    parts = [(period, round(seconds * fps), value) for period, half in enumerate(halves, start=1)
             for seconds, value in half]
    frames = [count for _, count, _ in parts]
    period = np.repeat([float(period) for period, _, _ in parts], frames)
    clock = np.concatenate([np.arange(1, (period == half).sum() + 1) for half in np.unique(period)]) / fps
    plays = np.repeat([value is not None for _, _, value in parts], frames)
    values = np.concatenate([[value(second) for second in seconds] if callable(value) else
                             np.full(len(seconds), np.nan if value is None else value, dtype=float)
                             for (_, _, value), seconds in zip(parts, np.split(clock, np.cumsum(frames)[:-1]))])
    nobody = np.where(plays, 0, np.nan)
    return pd.DataFrame({"period": period, "timestamp": clock, "n_players": np.where(plays, 10, np.nan),
                         "missing": nobody, "opponents_missing": nobody} | dict.fromkeys(METRICS, values),
                        index=range(1, len(clock) + 1))


def out_of_view(table, begin=0, end=np.inf, share=1.0, column="missing"):
    """The same table, but from minute `begin` to `end` one player is out of view, in this share of the play.

    The metrics stay: they are there with one player missing. column: "opponents_missing" when it is one of the others
    """
    minute = table["timestamp"] / 60
    gone = (minute > begin) & (minute <= end) & table["missing"].notna() & (np.arange(len(table)) % 20 < 20 * share)
    return table.assign(**{column: table[column].mask(gone, 1)})


def players(seconds, spots=SPOTS, names=NAMES, period=1, begin=0):
    """The rows of looks() for a team that does not move: player number i of the names stands on spot i."""
    second, number = np.repeat(np.arange(1, seconds + 1), len(names)), np.tile(np.arange(len(names)), seconds)
    x, y = np.array(spots, dtype=float)[number].T
    return pd.DataFrame({"period": period, "frame": 100_000 * period + begin + second, "timestamp": begin + second,
                         "player_id": np.array(names, dtype=object)[number], "x": x, "y": y, "ahead": x, "left": y})


def a_team(*halves):
    """(table, rows): a_table() and the players in the same frames, one look per second of play.

    Each half is a list of (seconds, value, spots, names). spots and names can be left out: SPOTS and NAMES.
    """
    table, looks, frame = a_table(*[[part[:2] for part in half] for half in halves]), [], 0
    for period, parts in enumerate(halves, start=1):
        begin = 0
        for seconds, value, *who in parts:
            if value is not None:
                spots, names = [*who, *[SPOTS, NAMES][len(who):]]
                part = players(seconds, spots, names, period, begin)
                looks.append(part.assign(frame=frame + part["timestamp"] * FPS))
            begin += seconds
        frame += begin * FPS
    return table, pd.concat(looks, ignore_index=True)


def a_normal(seconds, value, spots=SPOTS, names=NAMES):
    """A Normal with this value in all metrics, and with ten places."""
    return learn(a_table([(seconds, value)]), players(max(seconds, ENOUGH), spots, names))


def swapped(a, b):
    """The names after two players have changed places."""
    return [{a: b, b: a}.get(name, name) for name in NAMES]


# Why a team is not as usual, and the value then. T and P: it plays in another way, G: the game has moved.
REASON = {"T": ("width", 45.0), "P": ("places", 5.0), "G": ("line_height", 45.0)}


def answers(*halves):
    """What deviation() says in one phase. Each half is a word with one letter per minute:

    . as usual   T, P, G not as usual (REASON)   t the same as T, but nothing new has been played   - no decision
    """
    rows, frame = [], 0
    for period, half in enumerate(halves, start=1):
        newest = 0
        for minute, letter in enumerate(half, start=5):
            frame += 1500
            if letter != "t":
                newest = 60 * minute - 10
            what, now = REASON.get(letter.upper(), ("depth", 41.0))
            row = {"period": period, "timestamp": 60.0 * minute, "age": 60 * minute - newest, "frame": frame}
            rows.append(row | ({"no_decision": "too little play"} if letter == "-" else {
                "score": 0.5 if letter == "." else 1.2, "what": what, "now": now + minute / 100, "normal": 40.0}))
    columns = ["period", "timestamp", "age", "no_decision", "score", "what", "now", "normal"]
    return pd.DataFrame(rows).set_index("frame").reindex(columns=columns)


def a_match(with_ball, without, team="home"):
    """The scores of one team. Several halves are separated by a space."""
    return {(team, "with"): answers(*with_ball.split()), (team, "without"): answers(*without.split())}
