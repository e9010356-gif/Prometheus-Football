"""What is normal for a team (Day 22).

To see that a team has changed, one has to know how it usually plays. This file learns that for each team, with
and without the ball: the average of every metric, and the ten places with whoever stands there (places.py).

  1. Every half has its own normal. It is learned from the first START minutes, and then it stays as it is. If it
     went on learning, it would follow a slow change, and nobody would ever notice one.
  2. The second half does not begin with nothing. It remembers the whole first half, which counts like REMEMBERED
     seconds of its own play: in the first minutes that is nearly all there is, after START minutes about half.
     Only what the team has changed at half-time is not remembered any more (Day 23).
  3. The minutes that are judged are never a part of the normal. For an average of the last 5 minutes, the normal
     ends 5 minutes ago.

And how far from the normal is far? No two attacks are the same, so an average strays even if nothing changes: the
less play is behind it, the more. In one half this cannot be measured well, so all teams share one table
(MINUTE_NOISE), made from seven matches (Day 27).

  learn()             the normal of one team in one phase, from any part of a match
  mix()               the normal of a half that has begun: its own play so far, and what is remembered
  normal_of_half()    both for the first minutes of a half; it also sees what has changed at half-time
  match_normals()     the normal of every half of a match, and what is remembered of it
  normal_over_time()  the normal of every metric at every moment, as a live match would know it
  usual_distance()    how far an average usually is from the normal when nothing has changed
  minute_noise()      where the numbers in MINUTE_NOISE come from
  places_apart()      how far each of the ten places is from where it normally is
  usual_stray()       how far it usually is when nothing has changed
  compare()           how far one part of a match is from the normal: every metric and the places, 1 = the edge
  save_normals(), load_normals()  a JSON file: the second half and later matches can begin with it
"""
import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from prometheus.confidence import ENOUGH_SEEN
from prometheus.places import ENOUGH, FROM_CENTRE, average_places, find_places
from prometheus.shape import BACK_LINE
from prometheus.time_windows import between, frames_in

START = 15         # minutes: with fewer the normal is less certain, and more make it no better
REMEMBERED = 240   # seconds of play: with 180 to 300 the rest of the second half is known best
RANGE = 2          # the normal range of a metric: this many usual distances. About 19 of 20 averages are within it
VERSION = 3        # of the saved file: a new number when a metric gets another meaning, or when something is added

# How far the average of one minute of play usually is from the normal (root mean square), measured by
# minute_noise() in all 28 halves of the two Metrica matches and the five Bundesliga matches (Day 27; before that only
# in the Metrica matches). The attacks of the Bundesliga teams differ more from each other: the hull area with the ball
# strays 1.7 times as far there, the width 1.3 times. A table for each source, or one that also learns from the match
# itself, would know the rest of a half hardly better than this one table for all. The first START minutes of a half
# alone are too short for this: their values are 30% off.
MINUTE_NOISE = {
    "with": {
        "line_height": 6.2, "line_opp_gap": 1.1, "def_mid_gap": 1.6, "mid_att_gap": 1.7, "depth": 2.2,
        "width": 4.6, "stretch_index": 1.26, "hull_area": 159, "centroid_x": 6.1, "centroid_y": 3.0,
        "gk_depth": 3.5, "ball_depth": 8.8, "ball_distance": 0.53},
    "without": {
        "line_height": 5.3, "line_opp_gap": 1.3, "def_mid_gap": 1.6, "mid_att_gap": 1.6, "depth": 2.9,
        "width": 2.3, "stretch_index": 0.87, "hull_area": 91, "centroid_x": 6.0, "centroid_y": 3.0,
        "gk_depth": 2.7, "ball_depth": 8.8, "ball_distance": 1.27},
}
METRICS = list(MINUTE_NOISE["with"])
# The same for one of the ten places, in meters: (the back four, everybody else). Defenders stand more still.
# And with ever more play the distance does not go to zero: two halves of the same team are never quite the same map.
PLACE_NOISE = {"with": (3.5, 4.0), "without": (1.9, 3.0)}
PLACE_FLOOR = 1.5  # meters

# The normal range is made for one metric. Whoever looks at 13 metrics and the places at the same time finds one of
# them outside in every third moment, although nothing has changed. With these limits it is again 1 moment in 20 for
# all of them together. Both come from matches whose spells were shuffled like cards (checks/plot_deviation.py).
LIMIT = 3          # usual distances of a metric
PLACE_LIMIT = 1.9  # the same for the ten places together
OF_A_PLACE = [*FROM_CENTRE, "player_id", "share"]


@dataclass
class Normal:
    """What is normal for one team in one phase (with or without the ball)."""
    seconds: float                      # how much play it is learned from: only what was in view counts
    average: pd.Series                  # one value per metric
    places: pd.DataFrame | None = None  # one row per place: ahead, left, player_id, share (from average_places)
    changed: tuple = ()                 # what is not the same any more as in the half before (from normal_of_half)
    unseen: float = 0.0                 # and how much more play there was, but too few players were in view

    @property
    def seen(self):
        """The share of the play in which the team was in view."""
        return self.seconds / (self.seconds + self.unseen) if self.seconds else 0.0


def learn(table, rows=None, known=None):
    """The normal in one part of a match, for example in the first START minutes of a half.

    table: the metric table of one phase, only this part of it. Its empty frames (NaN) do not count.
    rows:  the players in the same part, from looks(). Without them only the metrics are learned, not the places.
    known: a Normal from before. Its places keep their numbers, so that both can be compared and mixed.

    A metric that is missing in more than half of the play has no average. A camera that follows the ball, for
    example, only sees the goalkeeper when the ball is near him, and he is not always that deep.
    """
    places = None
    if rows is not None:
        stands = find_places(rows, known=None if known is None else known.places)
        places = average_places(stands)[OF_A_PLACE]
    per_second = frames_in(table, 1 / 60) if len(table) > 1 else np.inf
    counts, play = table["n_players"].count(), table["missing"].count()  # frames in view, and all frames of the phase
    average = table[METRICS].mean().where(table[METRICS].count() >= ENOUGH_SEEN * play)
    return Normal(counts / per_second, average, places, unseen=(play - counts) / per_second)


def own_share(seconds, before):
    """How much the play of a half itself counts in its normal; the rest is what is remembered from before."""
    return seconds / np.maximum(seconds + min(before.seconds, REMEMBERED), 1e-9)


def mix(before, own, changed=()):
    """The normal of a half that has begun: its own play so far, and the half before for what is still missing.

    own:     from learn() with known=before. As soon as there is enough of it, it also says who stands on the
             places: a new name is not a matter of luck.
    changed: what the team does in another way than in the half before (metrics, "places"). That is not mixed:
             half of the old and half of the new would be a normal that the team never plays.
    """
    share = own_share(own.seconds, before)
    average = (share * own.average + (1 - share) * before.average).fillna(own.average).fillna(before.average)
    anew = [metric for metric in METRICS if metric in changed]
    average[anew] = own.average[anew]
    if own.places is None or own.places["share"].isna().all():
        places = before.places
    else:
        places = own.places.copy()
        # After a red card there are fewer places, and place 3 is not the same one any more.
        same_places = before.places is not None and places.index.equals(before.places.dropna().index)
        if same_places and "places" not in changed:
            places[FROM_CENTRE] = share * places[FROM_CENTRE] + (1 - share) * before.places[FROM_CENTRE]
    # What begins anew is less certain. To be on the safe side the whole normal counts as if it all began anew.
    remembered = 0 if len(changed) else min(before.seconds, REMEMBERED)
    unseen = own.unseen + (remembered / before.seen - remembered if remembered else 0)
    return Normal(own.seconds + remembered, average, places, tuple(changed), unseen)


def normal_of_half(half, rows, before, phase, until=START):
    """The normal of a half as it is known after minute `until`, at most START: after that it stays as it is.

    half, rows: the metric table and the players (looks) of this half
    before:     the Normal that is remembered, or None
    """
    own = learn(between(half, 0, until), between(rows, 0, until), before)
    if before is None:
        return own
    if until < START or half["timestamp"].iloc[-1] < 60 * START:  # not yet, or the match is still going on
        return mix(before, own)
    # Now the half knows itself. What is too far from the half before was changed at half-time: forget that.
    distance = compare(own, before, phase).abs()
    return mix(before, own, distance.index[distance > 1])


def match_normals(phases, seen):
    """The normal of both teams in a whole match, twice, each time as {(team, phase, period): Normal}.

    The first one is what counts in each half after its first START minutes (normal_of_half). The second one is
    learned from whole halves: that is what the next half and later matches remember.

    phases: from phase_tables(), seen: the rows of looks() for the same tables, {(team, phase): rows}
    """
    counts, remembered = {}, {}
    for (team, phase), players in seen.items():
        before = None
        for period, half in phases[team][phase].groupby("period"):
            rows = players[players["period"] == period]
            counts[team, phase, period] = normal_of_half(half, rows, before, phase)
            before = remembered[team, phase, period] = learn(half, rows, before)
    return counts, remembered


def normal_over_time(table, minutes, before=None):
    """The normal at every moment, for an average of the last `minutes`: one row per frame, one column per metric.

    table:  the metric table of one phase, for example phases["home"]["without"]
    before: a Normal to begin with, for example the first half when the table only has the second one

    The column `seconds` says how much play the normal is worth. With less than ENOUGH seconds there is no answer.
    Like the windows this only looks back, so a live match gives the same numbers. It only knows the metrics, and
    always mixes them with the half before, also after a change at half-time.
    """
    halves = []
    for _, half in table.groupby("period"):
        # How many frames of this half belong to the normal by now? Whole milliseconds, as in window_means().
        clock = (1000 * half["timestamp"]).round().to_numpy()
        frames = np.searchsorted(clock, np.minimum(clock - 60_000 * minutes, 60_000 * START), side="right")

        def so_far(values):
            """The sum of the values in these frames, at every moment (0 before the first one)."""
            return np.vstack([np.zeros(values.shape[1]), values.cumsum(axis=0)])[frames]

        values = half[METRICS]
        with np.errstate(invalid="ignore"):  # 0 / 0: nothing known yet
            average = so_far(values.fillna(0).to_numpy()) / so_far(values.notna().to_numpy())
        normal = pd.DataFrame(average, index=half.index, columns=METRICS)
        seconds = so_far(half[["n_players"]].notna().to_numpy())[:, 0] / frames_in(table, 1 / 60)
        if before is not None:
            share = own_share(seconds, before)[:, None]
            both = share * normal + (1 - share) * before.average[METRICS].to_numpy()
            normal, seconds = both.fillna(normal).fillna(before.average), seconds + min(before.seconds, REMEMBERED)
        normal["seconds"] = seconds
        halves.append(normal.where(normal["seconds"] >= ENOUGH))
        before = learn(half)
    return pd.concat(halves)


def uncertainty(seconds, learned_from):
    """How far an average usually is from the normal, compared with one minute of play against a normal known for sure.

    Four times as much play behind both halves the distance, as with the average of many throws of a dice.
    """
    with np.errstate(divide="ignore"):  # no play at all: infinitely far
        return np.sqrt(np.divide(60, seconds) + np.divide(60, learned_from))


def usual_distance(phase, seconds, learned_from):
    """How far an average usually is from the normal when nothing has changed (root mean square), for every metric.

    phase:        "with" or "without"
    seconds:      how much play is behind the average (for the windows: window_seconds)
    learned_from: how much play is behind the normal
    With one number each the result is a Series, with a column of them a table with one row for each.
    RANGE times this distance is the normal range.
    """
    longer = uncertainty(seconds, learned_from)
    if np.ndim(longer) == 0:
        return longer * pd.Series(MINUTE_NOISE[phase])
    return pd.DataFrame({metric: noise * longer for metric, noise in MINUTE_NOISE[phase].items()})


def minute_noise(table):
    """How far the average of one minute of play usually is from the average of the whole table, for every metric.

    table: the metric table of one phase in one half

    Two frames in a row are nearly the same picture, so counting frames would make every average look much too
    certain. But one spell with the ball says little about the next one. So every spell counts as one throw of the
    dice: how far is it from the average, and for how long?
    """
    plays, per_second = table["n_players"].notna(), frames_in(table, 1 / 60)
    values = table.loc[plays, METRICS]
    spell = (~plays).cumsum()[plays]  # the same number until the phase is interrupted
    pull = (values - values.mean()).groupby(spell).sum() / per_second  # meters x seconds, one row per spell
    seconds, spells = len(values) / per_second, len(pull)
    return np.sqrt((pull ** 2).sum() / seconds / 60 * spells / (spells - 1))


def places_apart(now, normal):
    """How far each of the ten places is from where it normally is, in meters. now, normal: from learn() or mix().

    Empty when one of the two does not know its places, or when they are not the same ones: after a red card.
    """
    if now.places is None or normal.places is None:
        return pd.Series(dtype=float)
    one, other = (known.places[FROM_CENTRE].dropna().astype(float) for known in (now, normal))
    if not one.index.equals(other.index):
        return pd.Series(dtype=float)
    return np.hypot(one["ahead"] - other["ahead"], one["left"] - other["left"])


def usual_stray(places, phase, seconds, learned_from):
    """How far a place usually is from the normal one when nothing has changed, in meters (root mean square).

    places: their numbers, 1 is the deepest one. The rest as in usual_distance().
    """
    noise = np.where(np.asarray(places) <= BACK_LINE, *PLACE_NOISE[phase])
    return np.hypot(noise * uncertainty(seconds, learned_from), PLACE_FLOOR)


def compare(now, normal, phase):
    """How far is one part of a match from the normal? One value per metric, and one for the ten places ("places").

    now, normal: from learn() or mix(): the last minutes and the first ones, or two halves
    phase:       "with" or "without"

    1 is the edge: a metric is LIMIT usual distances away, or the places PLACE_LIMIT. When nothing has changed, all
    values together are nearer than that in 19 of 20 moments. A minus says that a metric is smaller than normal. The
    value of the places has no sign: it is the distance of all ten, each measured against how far it usually strays.
    """
    distance = (now.average - normal.average) / usual_distance(phase, now.seconds, normal.seconds) / LIMIT
    far = places_apart(now, normal)
    usually = usual_stray(far.index, phase, now.seconds, normal.seconds)
    distance["places"] = np.sqrt(((far / usually) ** 2).mean()) / PLACE_LIMIT
    return distance


# ---------------------------------------------------------------- the file

def save_normals(path, match, normals, clubs=None):
    """Write {(team, phase, period): Normal} to a JSON file.

    match: its name, clubs: {"home": name, "away": name}, so that the matches of a club can be found again (earlier.py)
    """
    def plain(values, **options):
        """Only words and numbers. pandas rounds to a millimeter, and writes a missing value (NaN) as null."""
        return json.loads(values.to_json(double_precision=3, **options))

    saved = [{"team": team, "phase": phase, "period": int(period), "seconds": round(float(normal.seconds), 3),
              "unseen": round(float(normal.unseen), 3), "average": plain(normal.average),
              "places": plain(normal.places.rename_axis("place").reset_index(), orient="records")}
             for (team, phase, period), normal in normals.items()]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump({"version": VERSION, "match": match, "clubs": clubs or {}, "normals": saved}, file, indent=1,
                  ensure_ascii=False)


def load_normals(path):
    """Read a file of save_normals(): the clubs, and {(team, phase, period): Normal}."""
    with open(path, encoding="utf-8") as file:
        saved = json.load(file)
    if saved["version"] != VERSION:
        raise ValueError(f"{path} is written in format {saved['version']}, but this program reads format {VERSION}")
    normals = {}
    for one in saved["normals"]:
        places = pd.DataFrame(one["places"], columns=["place", *OF_A_PLACE]).set_index("place")
        normals[one["team"], one["phase"], one["period"]] = Normal(
            one["seconds"], pd.Series(one["average"], dtype=float),
            places.astype({"ahead": float, "left": float, "share": float}), unseen=one["unseen"])
    return saved["clubs"], normals
