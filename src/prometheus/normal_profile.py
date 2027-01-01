"""What is normal for a team (Day 22).

To see that a team has changed, one has to know how it usually plays. This file learns that for each team, with
and without the ball: the average of every metric, and the ten places with whoever stands there (places.py).

  1. Every half has its own normal. It is learned from the first START minutes, and then it stays as it is. If it
     went on learning, it would follow a slow change, and nobody would ever notice one.
  2. The second half does not begin with nothing. It remembers the whole first half, which counts like REMEMBERED
     seconds of its own play: in the first minutes that is nearly all there is, after START minutes about half.
     Only what the team has changed at half-time is not remembered any more (Day 23). After START minutes the half
     sees for itself what that is. When all ten places have changed, half_time.py often knows it sooner (Day 34).
  3. The minutes that are judged are never a part of the normal. For an average of the last 5 minutes, the normal
     ends 5 minutes ago.

And how far from the normal is far? No two attacks are the same, so an average strays even if nothing changes: the
less play is behind it, the more. In one half this cannot be measured well, so all teams share one table
(MINUTE_NOISE), made from seven matches (Day 27).

  Play                what a team does in one phase, ready to be averaged over any minutes of it (Day 28)
  learn()             the normal of one team in one phase, from any part of a match
  mix()               the normal of a half that has begun: its own play so far, and what is remembered
  normal_of_half()    both for the first minutes of a half; it also sees what has changed at half-time
  match_normals()     the normal of every half of a match, and what is remembered of it
  normal_over_time()  the normal of every metric at every moment, as a live match would know it
  usual_distance()    how far an average usually is from the normal when nothing has changed
  normal_range()      how far the average of the last minutes may be from it
  minute_noise()      where the numbers in MINUTE_NOISE come from
  same_view()         was about as much in view in both of two parts? Only then can they be compared (Day 37)
  places_apart()      how far each of the ten places is from where it normally is
  usual_stray()       how far it usually is when nothing has changed
  how_far_places()    the same for all ten together, 1 = the edge
  compare()           how far one part of a match is from the normal: every metric and the places, 1 = the edge
  save_normals(), load_normals()  a JSON file: the second half and later matches can begin with it
"""
import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from prometheus.confidence import ENOUGH_SEEN, SAME_VIEW
from prometheus.places import ENOUGH, FROM_CENTRE, find_spots, in_arrays, spots_of
from prometheus.shape import BACK_LINE
from prometheus.time_windows import frames_in, milliseconds, rows_until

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
    whole: pd.Series | None = None      # the share of the play in which everybody was in view whom a metric needs, and
    #                                     the ten for the places. None: nobody knows (a file does not say it)

    @property
    def seen(self):
        """The share of the play in which the team was in view."""
        return self.seconds / (self.seconds + self.unseen) if self.seconds else 0.0


def so_far(values):
    """The sum of every column up to each row. The first row is 0: nothing yet."""
    sums = np.zeros((len(values) + 1, values.shape[1]))
    np.cumsum(values, axis=0, out=sums[1:])
    return sums


def everybody_in_view(table):
    """Is everybody in view whom a metric needs? frame x metric, and as the last one the ten players of the team.

    An average takes a moment with one player out of view (confidence.MISSING). When it is always another one, that
    does little harm. When it is always the same winger, the team seems to be narrower. The gap to the opponents needs
    both teams. The goalkeeper is alone: he may be out of the picture while all the others are in it.
    """
    ten = (table["missing"] == 0).to_numpy()
    needs = {"line_opp_gap": ten & (table["opponents_missing"] == 0).to_numpy(), "gk_depth": table["gk_depth"].notna()}
    return np.column_stack([needs.get(metric, ten) for metric in [*METRICS, "places"]])


class Play:
    """What a team does in one phase, in one half or another part of a match, ready to be asked many times (Day 28).

    The average of the last five minutes, and a minute later again of the last five: nearly the same frames would be
    added up again and again. So all sums from the first frame on are made once. The sum of some minutes is then the
    difference between two of them.
    """

    def __init__(self, table, rows=None):
        """table: the metric table of one phase. Its empty frames (NaN) do not count.
        rows:  the players in the same part, from looks(). Without them only the metrics are known, not the places."""
        self.per_second = frames_in(table, 1 / 60) if len(table) > 1 else np.inf
        self.minutes = table["timestamp"].iloc[-1] / 60 if len(table) else 0  # how far this part goes
        table = table[table["missing"].notna()]  # every frame of the phase
        self.clock, values = milliseconds(table), table[[*METRICS, "n_players"]].to_numpy(dtype=float)
        known = ~np.isnan(values)
        self.total, self.count = so_far(np.where(known, values, 0)), so_far(known)  # frame x metric, and n_players
        self.whole = so_far(everybody_in_view(table))                               # frame x metric, and the places
        self.looks = None
        if rows is not None:
            self.looks, self.players, self.names = in_arrays(rows)
            self.looked = milliseconds(rows)[::self.looks.shape[1]]  # the clock of every look

    def learn(self, begin=-np.inf, end=np.inf, known=None, places=True):
        """What learn() says about the time after minute `begin` and up to minute `end`. places=False: without them."""
        first, last = rows_until(self.clock, [begin, end])
        total, count = self.total[last] - self.total[first], self.count[last] - self.count[first]
        frames, seen = last - first, count[-1]  # of this phase, and those with enough players in view
        with np.errstate(invalid="ignore"):     # 0 / 0: nothing has been played
            average = np.where(count >= ENOUGH_SEEN * frames, total / count, np.nan)[:-1]
            whole = (self.whole[last] - self.whole[first]) / frames
        return Normal(seen / self.per_second, pd.Series(average, index=METRICS),
                      self.places(begin, end, known) if places and self.looks is not None else None,
                      unseen=(frames - seen) / self.per_second, whole=pd.Series(whole, index=[*METRICS, "places"]))

    def places(self, begin, end, known):
        """The ten places in these minutes, and who stands there most. With fewer than ENOUGH looks: no answer."""
        first, last = rows_until(self.looked, [begin, end])
        looks, players = self.looks[first:last], self.players[first:last]
        numbers = pd.RangeIndex(1, looks.shape[1] + 1 if len(looks) else 1, name="place")
        if len(looks) < ENOUGH:
            return pd.DataFrame(np.nan, index=numbers, columns=OF_A_PLACE)
        begin_with = None if known is None or known.places is None else spots_of(known.places)
        spots, stands = find_spots(looks, players, begin_with)
        # In how many looks does every player stand on every place?
        table = len(spots), len(self.names)
        there = np.bincount((stands * table[1] + players).ravel(), minlength=table[0] * table[1]).reshape(table)
        return pd.DataFrame({"ahead": spots[:, 0], "left": spots[:, 1], "player_id": self.names[there.argmax(axis=1)],
                             "share": there.max(axis=1) / len(looks)}, index=numbers)


def learn(table, rows=None, known=None):
    """The normal in one part of a match, for example in the first START minutes of a half.

    table: the metric table of one phase, only this part of it. Its empty frames (NaN) do not count.
    rows:  the players in the same part, from looks(). Without them only the metrics are learned, not the places.
    known: a Normal from before. Its places keep their numbers, so that both can be compared and mixed.

    A metric that is missing in more than half of the play has no average. A camera that follows the ball, for
    example, only sees the goalkeeper when the ball is near him, and he is not always that deep.
    """
    return Play(table, rows).learn(known=known)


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
    average = average.where([metric not in changed for metric in METRICS], own.average)
    places = own.places
    if "places" not in changed:
        if places is None or places["share"].isna().all():
            places = before.places
        # After a red card there are fewer places, and place 3 is not the same one any more.
        elif before.places is not None and places.index.equals(before.places.dropna().index):
            both = share * spots_of(places) + (1 - share) * spots_of(before.places)
            places = places.assign(**dict(zip(FROM_CENTRE, both.T)))
    # What begins anew is less certain. To be on the safe side the whole normal counts as if it all began anew.
    remembered = 0 if len(changed) else min(before.seconds, REMEMBERED)
    unseen = own.unseen + (remembered / before.seen - remembered if remembered else 0)
    whole = own.whole
    if whole is not None and before.whole is not None:
        both = (share * whole + (1 - share) * before.whole).fillna(before.whole)
        whole = both.where([part not in changed for part in whole.index], whole)
    return Normal(own.seconds + remembered, average, places, tuple(changed), unseen, whole)


def normal_of_half(play, before, phase, until=START, changed=()):
    """The normal of a half as it is known after minute `until`, at most START: after that it stays as it is.

    play:    the Play of this half
    before:  the Normal that is remembered, or None
    changed: what is known already not to be the same any more as in the half before (half_time.new_places)
    """
    own = play.learn(0, until, before)
    if before is None:
        return own
    if until == START and play.minutes >= START:
        # Now the half knows itself. What is too far from the half before was changed at half-time: forget that. And
        # what was seen in another way then cannot tell anything about this half.
        distance, same = compare(own, before, phase).abs(), same_view(own, before)
        changed = [part for part in distance.index if part in changed or distance[part] > 1 or not same[part]]
    return mix(before, own, changed)


def match_normals(phases, seen, new_places=()):
    """The normal of both teams in a whole match, twice, each time as {(team, phase, period): Normal}.

    The first one is what counts in each half after its first START minutes (normal_of_half). The second one is
    learned from whole halves: that is what the next half and later matches remember.

    phases: from phase_tables(), seen: the rows of looks() for the same tables, {(team, phase): rows}
    new_places: the teams that stand in another way since half-time (half_time.new_places)
    """
    counts, remembered = {}, {}
    for (team, phase), players in seen.items():
        before = None
        for period, half in phases[team][phase].groupby("period"):
            play = Play(half, players[players["period"] == period])
            counts[team, phase, period] = normal_of_half(play, before, phase,
                                                         changed=("places",) if team in new_places else ())
            before = remembered[team, phase, period] = play.learn(known=before)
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
        # How many frames of the phase belong to the normal by now?
        play = Play(half)
        frames = rows_until(play.clock, np.minimum(milliseconds(half) / 60_000 - minutes, START))
        with np.errstate(invalid="ignore"):  # 0 / 0: nothing known yet
            average = play.total[frames, :-1] / play.count[frames, :-1]
        normal = pd.DataFrame(average, index=half.index, columns=METRICS)
        seconds = play.count[frames, -1] / play.per_second
        if before is not None:
            share = own_share(seconds, before)[:, None]
            both = share * normal + (1 - share) * before.average[METRICS].to_numpy()
            normal, seconds = both.fillna(normal).fillna(before.average), seconds + min(before.seconds, REMEMBERED)
        normal["seconds"] = seconds
        halves.append(normal.where(normal["seconds"] >= ENOUGH))
        before = play.learn()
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
        return pd.Series(MINUTE_NOISE[phase]) * longer
    return pd.DataFrame({metric: noise * longer for metric, noise in MINUTE_NOISE[phase].items()})


def normal_range(normal, phase, table, minutes):
    """How far an average of the last `minutes` may be from the normal, for every metric: RANGE usual distances.

    table: the metric table of this phase. It knows how much of these minutes is played with (or without) the ball
    """
    seconds = table["n_players"].notna().mean() * minutes * 60
    return RANGE * usual_distance(phase, seconds, normal.seconds)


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


def same_view(now, normal):
    """Was about as much in view in both of them? True or False for every metric, and for the places (Day 37).

    now, normal: from learn() or mix(). When nobody knows how much was in view, or nothing was played: True
    """
    if now.whole is None or normal.whole is None:
        return pd.Series(True, index=[*METRICS, "places"])
    return ~((now.whole - normal.whole).abs() > SAME_VIEW)


def places_apart(now, normal):
    """How far each of the ten places is from where it normally is, in meters. now, normal: from learn() or mix().

    Empty when one of the two does not know its places, or when they are not the same ones: after a red card.
    """
    if now.places is None or normal.places is None or not now.places.index.equals(normal.places.index):
        return pd.Series(dtype=float)
    way = spots_of(now.places) - spots_of(normal.places)
    return pd.Series(np.hypot(*way.T), index=now.places.index).dropna()


def usual_stray(places, phase, seconds, learned_from):
    """How far a place usually is from the normal one when nothing has changed, in meters (root mean square).

    places: their numbers, 1 is the deepest one. The rest as in usual_distance().
    """
    noise = np.where(np.asarray(places) <= BACK_LINE, *PLACE_NOISE[phase])
    return np.hypot(noise * uncertainty(seconds, learned_from), PLACE_FLOOR)


def how_far_places(now, normal, phase):
    """How far the ten places are from the normal ones, all together: 1 is the edge. No answer: NaN.

    Each of them is measured against how far it usually strays. The rest is explained in compare().
    """
    far = places_apart(now, normal)
    if far.empty or not same_view(now, normal)["places"]:
        return np.nan
    strays = far.to_numpy() / usual_stray(far.index, phase, now.seconds, normal.seconds)
    return np.sqrt((strays ** 2).mean()) / PLACE_LIMIT


def compare(now, normal, phase):
    """How far is one part of a match from the normal? One value per metric, and one for the ten places ("places").

    now, normal: from learn() or mix(): the last minutes and the first ones, or two halves
    phase:       "with" or "without"

    1 is the edge: a metric is LIMIT usual distances away, or the places PLACE_LIMIT. When nothing has changed, all
    values together are nearer than that in 19 of 20 moments. A minus says that a metric is smaller than normal. The
    value of the places has no sign: it is the distance of all ten (how_far_places). No answer (NaN) for whatever was
    not seen in the same way in both of them (same_view).
    """
    distance = (now.average - normal.average) / usual_distance(phase, now.seconds, normal.seconds) / LIMIT
    return pd.Series([*distance.to_numpy(), how_far_places(now, normal, phase)],
                     index=[*METRICS, "places"]).where(same_view(now, normal))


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
