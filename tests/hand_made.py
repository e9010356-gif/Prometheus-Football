"""Small hand-made halves whose averages can be worked out on paper, for the tests of the normal and the deviation.

In every table all metrics have the same value, so one of them ("width") stands for all. Five frames per second.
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
    rows = []
    for period, parts in enumerate(halves, start=1):
        frame = 0
        for seconds, value in parts:
            for _ in range(round(seconds * fps)):
                frame += 1
                now = value(frame / fps) if callable(value) else value
                rows.append((period, frame / fps, np.nan if now is None else 10, np.nan if now is None else now))
    table = pd.DataFrame(rows, columns=["period", "timestamp", "n_players", "value"], dtype=float,
                         index=range(1, len(rows) + 1))
    return table[["period", "timestamp", "n_players"]].assign(**{metric: table["value"] for metric in METRICS})


def players(seconds, spots=SPOTS, names=NAMES, period=1, begin=0):
    """The rows of looks() for a team that does not move: player number i of the names stands on spot i."""
    return pd.DataFrame([(period, 100_000 * period + begin + second, begin + second, name, *spot, *spot)
                         for second in range(1, seconds + 1) for name, spot in zip(names, spots)],
                        columns=["period", "frame", "timestamp", "player_id", "x", "y", "ahead", "left"])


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
