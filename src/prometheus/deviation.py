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

Every score says how sure it is: "high", "medium" or "low" (confidence.py). And when too little has been seen, there
is no score but the reason for that: no decision (Day 24).

  moments()      walks through the match: the last minutes, and what is normal at that time
  deviation()    the score and the reason for it at every moment
  whole_halves() both halves as a whole: what is different after half-time?
  common_state() ahead, level or behind: the one that both halves have most of
  farthest()     the largest distance of a comparison, and what it is
  runs_outside() the moments beyond the edge that follow one another
  typical()      the moment that describes such a run best
  by_kind()      where the game is, and how the team plays: the distances in KINDS, for a picture of the match (Day 25)
"""
import numpy as np
import pandas as pd

from prometheus.confidence import ENOUGH_SEEN, TOO_OLD, level
from prometheus.normal_profile import METRICS, START, Play, compare, learn, normal_of_half, places_apart, same_view
from prometheus.places import ENOUGH
from prometheus.time_windows import PHASE_COVERAGE, milliseconds, rows_until

MINUTES = 5   # the average that is judged
EVERY = 1     # minutes from one moment to the next
PARTS = [*METRICS, "places"]
WHERE = {  # where on the pitch the game is played: when both teams leave this normal together, the game has moved
    "Up the pitch": ["line_height", "centroid_x", "gk_depth", "ball_depth"],
    "To the left": ["centroid_y"],
}
HOW = {  # how a team plays there. When one team changes something here, the other one often is not as usual, either
    "Size of the team": ["depth", "width", "stretch_index", "hull_area"],
    "Gaps between the lines": ["def_mid_gap", "mid_att_gap"],
    "Away from opponents and ball": ["line_opp_gap", "ball_distance"],
    "The ten places": ["places"],
}
KINDS = {**WHERE, **HOW}


def moments(table, rows, phase, minutes=MINUTES, every=EVERY, before=None, new_places=None):
    """What a team does in the last `minutes`, and what is normal for it: (frame, period, minute, now, normal).

    table:  the metric table of one phase, for example phases["home"]["without"]
    rows:   the players in the same moments, from looks()
    phase:  "with" or "without"
    before: a Normal to begin with, for example of an earlier match (load_normals)
    new_places: after so many minutes of the second half it is known that the team stands in another way
            (half_time.new_places). From then on the half before does not tell any more where its places are

    now and normal are both a Normal, for compare(). normal is None in the first half until START minutes have
    taught it and are not judged themselves any more. It only looks back: a live match gives the same.
    """
    play = None
    for period, half in table.groupby("period"):
        known = np.inf
        if play is not None:
            before = play.learn(known=before)  # the whole half before this one
            known = np.inf if new_places is None else new_places
        play = Play(half, rows[rows["period"] == period])
        learned = normal = None
        at = np.arange(minutes, play.minutes + 1e-9, every)
        for minute, frame in zip(at, half.index[rows_until(milliseconds(half), at) - 1]):
            until, changed = min(minute - minutes, START), ("places",) if minute >= known else ()
            if (until, changed) != learned and (before is not None or until == START):
                learned, normal = (until, changed), normal_of_half(play, before, phase, until, changed)
            now = play.learn(minute - minutes, minute, normal, places=normal is not None)
            yield frame, period, minute, now, normal


def farthest(distance):
    """The score and the reason: the largest of the distances that compare() returns, and its name.

    With no answer for any of them: (NaN, None).
    """
    far = distance.abs().to_numpy(dtype=float)
    if np.isnan(far).all():
        return np.nan, None
    most = np.nanargmax(far)
    return far[most], distance.index[most]


def deviation(table, rows, phase, minutes=MINUTES, every=EVERY, before=None, new_places=None):
    """How far a team is from its normal through the match: one row per moment, its index is the frame.

    The arguments are those of moments().

      period, timestamp  the moment. The average covers the last `minutes` before it
      seconds            how much play is behind that average: only what was in view counts
      seen               the share of the play in which the team was in view, in these minutes or in those that taught
                         the normal: the smaller one of the two counts
      age                how many seconds ago the newest play was
      confidence         "high", "medium" or "low", from confidence.level()
      no_decision        why there is no answer: "normal not known yet", "too little play", "too few players in
                         view", "another view than before" when much more or less of the team is in view than in the
                         minutes that have taught the normal, or "nothing new" for more than TOO_OLD seconds
      one column per metric, and "places": the distance from the normal, from compare(). 1 or -1 is the edge
      score, what        the largest distance and its name
      now, normal        the value of that metric in these minutes, and what is normal for it. For the places: how
                         many meters they are away from the normal ones on average, and 0

    Where there is no decision, everything from `confidence` on is empty but the reason.
    """
    needed, lines = max(PHASE_COVERAGE * minutes * 60, ENOUGH), {}
    newest = table["timestamp"].where(table["n_players"].notna()).groupby(table["period"]).ffill()
    for frame, period, minute, now, normal in moments(table, rows, phase, minutes, every, before, new_places):
        line = lines[frame] = {"period": period, "timestamp": 60 * minute, "seconds": now.seconds, "seen": now.seen,
                               "age": 60 * minute - newest[frame]}
        if normal is not None:
            line["seen"] = min(now.seen, normal.seen)
        if normal is None or normal.seconds + normal.unseen < ENOUGH:
            line["no_decision"] = "normal not known yet"
        elif now.seconds + now.unseen < needed:
            line["no_decision"] = "too little play"
        elif now.seconds < needed or normal.seconds < ENOUGH or line["seen"] < ENOUGH_SEEN:
            line["no_decision"] = "too few players in view"
        elif not same_view(now, normal)["places"]:
            line["no_decision"] = "another view than before"
        elif line["age"] > TOO_OLD:
            line["no_decision"] = "nothing new"
        if "no_decision" in line:
            continue
        distance = compare(now, normal, phase)
        score, what = farthest(distance)
        line.update(distance, score=score, what=what,
                    confidence=level(line["seen"], min(now.seconds, normal.seconds)))
        if what == "places":
            line.update(now=places_apart(now, normal).mean(), normal=0.0)
        elif what:
            line.update(now=now.average[what], normal=normal.average[what])
    columns = ["period", "timestamp", "seconds", "seen", "age", "confidence", "no_decision",
               *PARTS, "score", "what", "now", "normal"]
    # Words are plain objects: with "no decision" everywhere a column would otherwise get another type.
    words = {column: object for column in ("confidence", "no_decision", "what")}
    return pd.DataFrame.from_dict(lines, orient="index", columns=columns).astype(words)


def runs_outside(moments, at_least=1):
    """The runs of moments beyond the edge: one table per run, with `at_least` moments in a row or more.

    moments: from deviation(). A run ends with the half, and with a moment without a decision.
    """
    outside = moments["score"] > 1
    begins = (outside != outside.shift()) | (moments["period"] != moments["period"].shift())
    runs = moments[outside].groupby(begins.cumsum()[outside])
    return [run for _, run in runs if len(run) >= at_least]


def typical(run):
    """The moment that describes a run best: the most common reason in it, and of that the middle value."""
    same = run[run["what"] == run["what"].mode()[0]].sort_values("now", kind="stable")
    return same.iloc[len(same) // 2]


def by_kind(moments):
    """The largest distance of each kind (KINDS) at every moment, with its sign: more (+) or less (-) than normal.

    moments: from deviation()
    """
    def largest(parts):
        distance = moments[parts].astype(float)
        most, least = distance.max(axis=1), distance.min(axis=1)
        return most.where(most >= -least, least)

    return pd.DataFrame({kind: largest(parts) for kind, parts in KINDS.items()})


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
