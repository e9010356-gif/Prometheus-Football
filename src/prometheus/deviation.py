"""How far is a team from its normal? The deviation score (Day 23).

normal_profile.py knows what is normal for a team, and how far an average usually is from it. Here the last
minutes are compared with that, again and again through the match, and one number comes out: the score.

  1. Every metric and the ten places are compared with their normal. 1 is the edge: when nothing has changed,
     all of them together are nearer than that in 19 of 20 moments.
  2. The score is the largest of these distances, and the metric behind it is the reason.

Why not the average of all distances? The back line, the centre of the team, the goalkeeper and the ball go up and
down the pitch together. An average would count that four times, the largest one counts it once. And a team that
changes one thing only would hide behind everything that has stayed normal (checks/plot_deviation.py).

A score above 1 is not yet a change of tactics. It says that these minutes were not normal. Whether that lasts is
the next question.

  moments()      walks through the match: the last minutes, and what is normal at that time
  deviation()    the score and the reason for it at every moment
  whole_halves() both halves as a whole: what is different after half-time?
  common_state() ahead, level or behind: the one that both halves have most of
  farthest()     the largest distance of a comparison, and what it is
"""
import numpy as np
import pandas as pd

from prometheus.normal_profile import METRICS, START, compare, learn, normal_of_half, places_apart
from prometheus.places import ENOUGH
from prometheus.time_windows import PHASE_COVERAGE, between

MINUTES = 5   # the average that is judged
EVERY = 1     # minutes from one moment to the next
PARTS = [*METRICS, "places"]


def moments(table, rows, phase, minutes=MINUTES, every=EVERY, before=None):
    """What a team does in the last `minutes`, and what is normal for it: (frame, period, minute, now, normal).

    table:  the metric table of one phase, for example phases["home"]["without"]
    rows:   the players in the same moments, from looks()
    phase:  "with" or "without"
    before: a Normal to begin with, for example of an earlier match (load_normals)

    now and normal are both a Normal, for compare(). normal is None in the first half until START minutes have
    taught it and are not judged themselves any more. It only looks back: a live match gives the same.
    """
    for period, half in table.groupby("period"):
        players = rows[rows["period"] == period]
        learned = normal = None
        for minute in np.arange(minutes, half["timestamp"].iloc[-1] / 60 + 1e-9, every):
            until = min(minute - minutes, START)
            if until != learned and (before is not None or until == START):
                learned, normal = until, normal_of_half(half, players, before, phase, until)
            last = between(half, minute - minutes, minute)
            now = learn(last, None if normal is None else between(players, minute - minutes, minute), normal)
            yield last.index[-1], period, minute, now, normal
        before = learn(half, players, before)


def farthest(distance):
    """The score and the reason: the largest of the distances that compare() returns, and its name.

    With no answer for any of them: (NaN, None).
    """
    known = distance.abs().dropna()
    return (known.max(), known.idxmax()) if len(known) else (np.nan, None)


def deviation(table, rows, phase, minutes=MINUTES, every=EVERY, before=None):
    """How far a team is from its normal through the match: one row per moment, its index is the frame.

    The arguments are those of moments().

      period, timestamp  the moment. The average covers the last `minutes` before it
      seconds            how much play is behind that average
      one column per metric, and "places": the distance from the normal, from compare(). 1 or -1 is the edge
      score, what        the largest distance and its name
      now, normal        the value of that metric in these minutes, and what is normal for it. For the places: how
                         many meters they are away from the normal ones on average, and 0

    There is no answer (NaN) with too little play in these minutes, or while nothing is known yet.
    """
    needed, lines = max(PHASE_COVERAGE * minutes * 60, ENOUGH), {}
    for frame, period, minute, now, normal in moments(table, rows, phase, minutes, every, before):
        line = lines[frame] = {"period": period, "timestamp": 60 * minute, "seconds": now.seconds}
        if normal is None or now.seconds < needed:
            continue
        distance = compare(now, normal, phase)
        score, what = farthest(distance)
        line.update(distance, score=score, what=what)
        if what == "places":
            line.update(now=places_apart(now, normal).mean(), normal=0.0)
        elif what:
            line.update(now=now.average[what], normal=normal.average[what])
    columns = ["period", "timestamp", "seconds", *PARTS, "score", "what", "now", "normal"]
    return pd.DataFrame.from_dict(lines, orient="index", columns=columns)


def whole_halves(table, rows, only=None):
    """What a team does in each half as a whole: {period: Normal}. compare() tells what is different after half-time.

    only: True or False for every frame, to count some of them only. A team that is ahead may play in another way, so
          the halves should also be compared in the moments with the same score of the match alone:
          state == common_state(table, state)
    """
    halves = {}
    for period, half in table.groupby("period"):
        players = rows[rows["period"] == period]
        if only is not None:
            half, players = half[only.loc[half.index]], players[only.loc[players["frame"]].to_numpy()]
        halves[period] = learn(half, players, halves.get(period - 1))
    return halves


def common_state(table, state):
    """"ahead", "level" or "behind": the one of which both halves have most, so that they can be compared.

    state: one of the three for every frame, for example score_state(...)["home_state"]
    """
    play = table["n_players"].groupby([state, table["period"]]).count().unstack(fill_value=0)
    return play.min(axis=1).idxmax()
