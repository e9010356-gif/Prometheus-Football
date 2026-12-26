"""What is normal for a team (Day 22).

To see that a team has changed, one has to know how it usually plays. This file learns that for each team, with
and without the ball: the average of every metric, and the ten places with whoever stands there (places.py).

  1. Every half has its own normal. It is learned from the first START minutes, and then it stays as it is. If it
     went on learning, it would follow a slow change, and nobody would ever notice one.
  2. The second half does not begin with nothing. It remembers the whole first half, which counts like REMEMBERED
     seconds of its own play: in the first minutes that is nearly all there is, after START minutes about half.
  3. The minutes that are judged are never a part of the normal. For an average of the last 5 minutes, the normal
     ends 5 minutes ago.

And how far from the normal is far? No two attacks are the same, so an average strays even if nothing changes: the
less play is behind it, the more. In the two sample matches all four teams stray by nearly the same amount
(MINUTE_NOISE), so this is not learned in every match again.

  learn()             the normal of one team in one phase, from any part of a match
  mix()               the normal of a half that has begun: its own play so far, and what is remembered
  match_normals()     both for a whole match: the normal of every half, and what is remembered of it
  normal_over_time()  the normal of every metric at every moment, as a live match would know it
  usual_distance()    how far an average usually is from the normal when nothing has changed
  minute_noise()      where the numbers in MINUTE_NOISE come from
  save_normals(), load_normals()  a JSON file: the second half and later matches can begin with it
"""
import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from prometheus.places import ENOUGH, FROM_CENTRE, average_places, find_places
from prometheus.time_windows import frames_in

START = 15         # minutes: with fewer the normal is less certain, and more make it no better
REMEMBERED = 240   # seconds of play: with 180 to 300 the rest of the second half is known best
RANGE = 2          # the normal range: this many times the usual distance. About 19 of 20 averages are within it
VERSION = 1        # of the saved file: a new number when a metric gets another meaning

# How far the average of one minute of play usually is from the normal (root mean square), measured by
# minute_noise() in the two sample matches: typical values of all halves, which differ by about 15%. The first
# START minutes of a half alone are too short for this: their values are 30% off, mostly too small, and give up
# to twice as many false alarms (checks/plot_normal.py).
MINUTE_NOISE = {
    "with": {
        "line_height": 6.3, "line_opp_gap": 1.0, "def_mid_gap": 1.3, "mid_att_gap": 1.6, "depth": 2.0,
        "width": 3.8, "stretch_index": 0.92, "hull_area": 104, "centroid_x": 6.3, "centroid_y": 2.6,
        "gk_depth": 3.3, "ball_depth": 8.1, "ball_distance": 0.44},
    "without": {
        "line_height": 5.5, "line_opp_gap": 1.3, "def_mid_gap": 1.6, "mid_att_gap": 1.8, "depth": 3.3,
        "width": 2.0, "stretch_index": 0.81, "hull_area": 88, "centroid_x": 6.2, "centroid_y": 2.6,
        "gk_depth": 2.4, "ball_depth": 8.1, "ball_distance": 0.84},
}
METRICS = list(MINUTE_NOISE["with"])
OF_A_PLACE = [*FROM_CENTRE, "player_id", "share"]


@dataclass
class Normal:
    """What is normal for one team in one phase (with or without the ball)."""
    seconds: float                      # how much play it is learned from
    average: pd.Series                  # one value per metric
    places: pd.DataFrame | None = None  # one row per place: ahead, left, player_id, share (from average_places)


def learn(table, rows=None, known=None):
    """The normal in one part of a match, for example in the first START minutes of a half.

    table: the metric table of one phase, only this part of it. Its empty frames (NaN) do not count.
    rows:  the players in the same part, from looks(). Without them only the metrics are learned, not the places.
    known: a Normal from before. Its places keep their numbers, so that both can be compared and mixed.
    """
    places = None
    if rows is not None:
        stands = find_places(rows, known=None if known is None else known.places)
        places = average_places(stands)[OF_A_PLACE]
    return Normal(table["n_players"].count() / frames_in(table, 1 / 60), table[METRICS].mean(), places)


def own_share(seconds, before):
    """How much the play of a half itself counts in its normal; the rest is what is remembered from before."""
    return seconds / np.maximum(seconds + min(before.seconds, REMEMBERED), 1e-9)


def mix(before, own):
    """The normal of a half that has begun: its own play so far, and the half before for what is still missing.

    own: from learn() with known=before. As soon as there is enough of it, it also says who stands on the places:
    a new name is not a matter of luck.
    """
    share = own_share(own.seconds, before)
    average = (share * own.average + (1 - share) * before.average).fillna(own.average).fillna(before.average)
    if own.places is None or own.places["share"].isna().all():
        places = before.places
    else:
        places = own.places.copy()
        if places.index.equals(before.places.dropna().index):  # not after a red card: then there are fewer places
            places[FROM_CENTRE] = share * places[FROM_CENTRE] + (1 - share) * before.places[FROM_CENTRE]
    return Normal(own.seconds + min(before.seconds, REMEMBERED), average, places)


def match_normals(phases, seen):
    """The normal of both teams in a whole match, twice, each time as {(team, phase, period): Normal}.

    The first one is what counts in each half: its first START minutes, in the second half mixed with the first
    half. The second one is learned from whole halves: that is what the next half and later matches remember.

    phases: from phase_tables(), seen: the rows of looks() for the same tables, {(team, phase): rows}
    """
    counts, remembered = {}, {}
    for (team, phase), players in seen.items():
        before = None
        for period, half in phases[team][phase].groupby("period"):
            rows = players[players["period"] == period]
            start = learn(half[half["timestamp"] <= 60 * START], rows[rows["timestamp"] <= 60 * START], before)
            counts[team, phase, period] = start if before is None else mix(before, start)
            before = remembered[team, phase, period] = learn(half, rows, before)
    return counts, remembered


def normal_over_time(table, minutes, before=None):
    """The normal at every moment, for an average of the last `minutes`: one row per frame, one column per metric.

    table:  the metric table of one phase, for example phases["home"]["without"]
    before: a Normal to begin with, for example the first half when the table only has the second one

    The column `seconds` says how much play the normal is worth. With less than ENOUGH seconds there is no answer.
    Like the windows this only looks back, so a live match gives the same numbers.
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


def usual_distance(phase, seconds, learned_from):
    """How far an average usually is from the normal when nothing has changed (root mean square), for every metric.

    phase:        "with" or "without"
    seconds:      how much play is behind the average (for the windows: window_seconds)
    learned_from: how much play is behind the normal
    With one number each the result is a Series, with a column of them a table with one row for each.

    Four times as much play behind both halves the distance, as with the average of many throws of a dice. RANGE
    times this distance is the normal range.
    """
    longer = np.sqrt(60 / seconds + 60 / learned_from)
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


# ---------------------------------------------------------------- the file

def save_normals(path, match, normals):
    """Write {(team, phase, period): Normal} to a JSON file. match: its name."""
    def plain(values, **options):
        """Only words and numbers. pandas rounds to a millimeter, and writes a missing value (NaN) as null."""
        return json.loads(values.to_json(double_precision=3, **options))

    saved = [{"team": team, "phase": phase, "period": int(period), "seconds": round(float(normal.seconds), 3),
              "average": plain(normal.average),
              "places": plain(normal.places.rename_axis("place").reset_index(), orient="records")}
             for (team, phase, period), normal in normals.items()]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump({"version": VERSION, "match": match, "normals": saved}, file, indent=1)


def load_normals(path):
    """Read a file of save_normals(): {(team, phase, period): Normal}."""
    with open(path, encoding="utf-8") as file:
        saved = json.load(file)
    if saved["version"] != VERSION:
        raise ValueError(f"{path} is written in format {saved['version']}, but this program reads format {VERSION}")
    normals = {}
    for one in saved["normals"]:
        places = pd.DataFrame(one["places"], columns=["place", *OF_A_PLACE]).set_index("place")
        normals[one["team"], one["phase"], one["period"]] = Normal(
            one["seconds"], pd.Series(one["average"], dtype=float),
            places.astype({"ahead": float, "left": float, "share": float}))
    return normals
