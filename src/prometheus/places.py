"""Average places: where the ten outfield players of a team stand, and who stands there (Day 20).

The simple way is one average per name. It goes wrong when players change places. In the first half of
the sample match one away player is the left centre-back for 40 minutes and then plays on the right side.
His average lies between the two, where he hardly ever stood. After a substitution it is the same: the
substitute often plays somewhere else, and teammates move over (Day 19).

So a team is described by its places, not by its names:

  1. Once per second of play, look where the players stand, measured from the centre of the team. The
     whole team goes up and down the pitch with the ball, and that would hide its shape. Without one of
     its players the centre would be somewhere else, so all of them have to be in view.
  2. In every look each player gets one place, so that the whole team fits best, whoever it is.
  3. Every place moves to the average of the players who stood on it. Repeat 2 and 3 until nothing changes.

What comes out are ten places and, for every second, who stands where. In the literature this is called
role assignment (Bialkowski et al., 2014). It needs a map to start from, but which one matters little:
without the ball, 8 other starting points for each of the four teams of the two sample matches gave the
same places in 29 of 32 trials, and with the ball, when the players roam more, in 22 (checks/plot_places.py).

  looks()           the players once per second, measured from the centre of their team
  give_places()     who stands on which place, when the places are known
  find_places()     the places of a team; with parts (halves, before and after a goal) one map for each part
  average_places()  one row per place: where it is, and who stands there most
  places_moved()    how far every place is from where it was in another part
  maps_apart()      the same for two maps that have nothing to do with each other: two matches, or two teams
  player_places()   one row per player: the place on which he stands most
  changed_places()  the players who stand on another place than in another part
"""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from prometheus.shape import FRONT_LINE, outfield_rows
from prometheus.time_windows import frames_in

ENOUGH = 30       # seconds: fewer looks than this tell more about the moment than about the team, no answer
MAX_ROUNDS = 200  # a whole match needs 5 to 50
FROM_CENTRE = ["ahead", "left"]


def looks(view, table, team):
    """The outfield players of a team once per second of play: one row per player and look.

    view:  the match with this team attacking to the right (normalize_direction)
    table: the metric table of the moments that count, for example phases["home"]["without"], or a part
           of it. Its empty frames (NaN) are skipped.

    x, y are the position on the pitch. ahead, left are the same position measured from the centre of the
    team, in meters: ahead = towards the opponents' goal, left = towards its own left wing. Only frames with
    the whole team in view are used, and with the usual number of players (ten, or nine after a red card).

    A look is always taken on the full second of the clock. So what is seen now does not depend on whether some
    frame half an hour ago has counted.
    """
    per_second = frames_in(table, 1 / 60)
    complete = table["n_players"].where(table["missing"] == 0)
    usual = complete.mode().max()  # no frame that counts: NaN, and nothing is equal to that
    full_second = (table["timestamp"] * per_second).round() % per_second == 0
    chosen = table.index[(complete == usual) & full_second]
    rows = outfield_rows(view[view["frame"].isin(chosen)], team).sort_values("frame", kind="stable")
    rows = rows[["period", "frame", "timestamp", "player_id", "x", "y"]].astype({"player_id": str})
    from_centre = rows[["x", "y"]] - rows.groupby("frame")[["x", "y"]].transform("mean")
    return rows.assign(ahead=from_centre["x"], left=from_centre["y"]).reset_index(drop=True)


# ---------------------------------------------------------------- arrays: this part is asked thousands of times
#
#   looks    look x player x 2: ahead and left of every player in every look, in meters
#   players  look x player: who that is, as a number for his name
#   spots    place x 2: ahead and left of every place
#   stands   look x player: on which spot he stands, 0 is the first one

def spots_of(places):
    """Where the places of a table are."""
    return np.column_stack([places[side].to_numpy(dtype=float) for side in FROM_CENTRE])


def in_arrays(rows):
    """The rows of looks() as arrays: looks, players, and the names behind their numbers."""
    per_look = (rows["frame"] == rows["frame"].iloc[0]).sum() if len(rows) else 1
    players, names = pd.factorize(rows["player_id"], sort=True)
    return spots_of(rows).reshape(-1, per_look, 2), players.reshape(-1, per_look), names.to_numpy()


def give_spots(looks, spots):
    """The spot of every player in every look.

    In every look each spot gets one player, so that all squared distances together are as small as possible
    (scipy finds that).
    """
    ahead, left = (looks[:, :, None, side] - spots[:, side] for side in (0, 1))  # look, player, spot
    return np.array([linear_sum_assignment(look)[1] for look in ahead ** 2 + left ** 2],
                    dtype=int).reshape(-1, len(spots))


def settle(looks, spots):
    """Give spots, move every spot to the average of its players, and repeat until nothing changes: spots, stands."""
    before = None
    for _ in range(MAX_ROUNDS):
        stands = give_spots(looks, spots)
        if np.array_equal(stands, before):
            break
        spots, before = np.column_stack([np.bincount(stands.ravel(), looks[:, :, side].ravel()) / len(looks)
                                         for side in (0, 1)]), stands
    return spots, stands


def find_spots(looks, players, known=None):
    """The places of a team in these looks: spots, stands.

    known: spots to begin with, they keep their order. When there are none, or not as many as players (after a red
           card), the places are found anew, from the deepest to the highest.
    """
    if known is not None and len(known) == looks.shape[1] and not np.isnan(known).any():
        return settle(looks, known)
    # The first map: the averages of the names that are there most of the time.
    there = np.bincount(players.ravel())
    names = np.argsort(-there, kind="stable")[:looks.shape[1]]
    start = np.column_stack([np.bincount(players.ravel(), looks[:, :, side].ravel()) for side in (0, 1)])
    spots, stands = settle(looks, start[names] / there[names, None])
    order = np.argsort(spots[:, 0], kind="stable")
    return spots[order], np.argsort(order)[stands]


# ---------------------------------------------------------------- tables

def give_places(rows, places):
    """The number of the place on which every player stands, one per row of looks().

    places: one row per place with ahead and left, its index is the number.
    """
    stands = give_spots(spots_of(rows).reshape(-1, len(places), 2), spots_of(places))
    return pd.Series(places.index.to_numpy()[stands.ravel()], index=rows.index, name="place")


def find_places(rows, parts=None, known=None):
    """The rows of looks() with a new column `place`: 1 is the deepest place of the team, the last one the highest.

    parts: one value per row, for example rows["period"], to compare the parts place by place. Then the
    numbers come from one map of all rows, and from there every part settles on a map of its own. With the
    common map alone a change would stay hidden: a player who leaves his place is given to the next one,
    and all the places seem to stay where they are.

    known: places from before, for example average_places() of the first half. Then the search begins with
    them, and every place keeps its number. After a red card the team has fewer places: they are found anew.
    """
    if rows.empty:
        return rows.assign(place=pd.Series(dtype="int64"))
    looks, players, _ = in_arrays(rows)
    spots, stands = find_spots(looks, players, None if known is None else spots_of(known))
    if parts is not None:
        part_of = np.asarray(parts)[::len(spots)]  # all rows of a look are in the same part
        for part in np.unique(part_of):
            stands[part_of == part] = settle(looks[part_of == part], spots)[1]
    return rows.assign(place=stands.ravel() + 1)


def average_places(stands, parts=()):
    """One row per place: its average position (ahead, left, x, y), the player who stands there most, and his share.

    stands: from find_places(). parts: names of columns, for example ["period"], for one map per part.
    With fewer than ENOUGH looks there is no answer.
    """
    by_place = stands.groupby([*parts, "place"])
    average = by_place[[*FROM_CENTRE, "x", "y"]].mean()
    names = stands.groupby([*parts, "place", "player_id"]).size().rename("share").reset_index("player_id")
    most = names.sort_values("share", ascending=False, kind="stable")
    most = most[~most.index.duplicated()].reindex(average.index)
    seconds = by_place.size()
    return average.assign(player_id=most["player_id"], share=most["share"] / seconds).where(seconds >= ENOUGH)


def places_moved(average, before, after):
    """How far every place has moved from one part to another, in meters. average: from average_places() with parts."""
    way = average.loc[after, FROM_CENTRE] - average.loc[before, FROM_CENTRE]
    return np.hypot(way["ahead"], way["left"])


def maps_apart(one, other):
    """How far the ten places of two maps are apart on average, in meters: of a team in two matches, or of two teams.

    Their numbers mean nothing to each other. So every place goes with one place of the other map, in the way that fits
    best. No answer (NaN) when one of them has fewer places, for example after a red card.
    """
    one, other = (spots_of(places.dropna(subset=FROM_CENTRE)) for places in (one, other))
    if len(one) != len(other) or not len(one):
        return np.nan
    goes_with, = give_spots(one[None], other)
    return np.hypot(*(one - other[goes_with]).T).mean()


def player_places(stands, parts=()):
    """The place of every player: the one on which he stands most. stands, parts: as in average_places()."""
    looks_at = stands.groupby([*parts, "player_id", "place"]).size().rename("looks").reset_index("place")
    most = looks_at.sort_values("looks", ascending=False, kind="stable")
    return most.loc[~most.index.duplicated(), "place"].sort_index()


def changed_places(stands, part, before, after):
    """The players who stand on another place than before: one row for each, with his place then (was) and now.

    stands: from find_places(), with a column `part` that has the values before and after
    Who only plays in one of the two parts is not in the list. The front line is left out when it swaps
    places with itself: forwards do that all the time.
    """
    own = player_places(stands, [part])
    table = pd.DataFrame({"was": own.loc[before], "now": own.loc[after]}).dropna().astype(int)
    swap = table.min(axis=1) > stands["place"].max() - FRONT_LINE
    return table[(table["was"] != table["now"]) & ~swap]
