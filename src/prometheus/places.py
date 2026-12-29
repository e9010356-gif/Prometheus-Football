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


def give_players(looks, spots):
    """The spot of every player in every look. looks: look x player x 2, spots: spot x 2, both in meters.

    In every look each spot gets one player, so that all squared distances together are as small as possible
    (scipy finds that).
    """
    squared = ((looks[:, :, None] - spots) ** 2).sum(axis=3)  # look, player, spot
    return np.array([linear_sum_assignment(look)[1] for look in squared], dtype=int).reshape(-1, len(spots))


def give_places(rows, places):
    """The number of the place on which every player stands, one per row of looks().

    places: one row per place with ahead and left, its index is the number.
    """
    who = give_players(rows[FROM_CENTRE].to_numpy().reshape(-1, len(places), 2), places[FROM_CENTRE].to_numpy())
    return pd.Series(places.index.to_numpy()[who.ravel()], index=rows.index, name="place")


def settle(rows, places):
    """Give places, move every place to the average of its players, and repeat until nothing changes."""
    looks = rows[FROM_CENTRE].to_numpy().reshape(-1, len(places), 2)
    spots, before = places[FROM_CENTRE].to_numpy(dtype=float), None
    for _ in range(MAX_ROUNDS):
        who = give_players(looks, spots)
        if np.array_equal(who, before):
            break
        # In every look each spot has one player: put them in the order of the spots, then average over the looks.
        spots, before = np.take_along_axis(looks, who.argsort(axis=1)[:, :, None], axis=1).mean(axis=0), who
    place = pd.Series(places.index.to_numpy()[who.ravel()], index=rows.index, name="place")
    return pd.DataFrame(spots, index=places.index, columns=FROM_CENTRE).rename_axis("place"), place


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
    players = (rows["frame"] == rows["frame"].iloc[0]).sum()
    if known is not None and len(known.dropna(subset=FROM_CENTRE)) == players:
        places, place = settle(rows, known)
    else:
        # The first map: the averages of the names that are there most of the time.
        names = rows["player_id"].value_counts().sort_index().sort_values(ascending=False, kind="stable")
        start = rows.groupby("player_id")[FROM_CENTRE].mean().loc[names.index[:players]]
        places, place = settle(rows, start.reset_index(drop=True))
        order = places["ahead"].rank(method="first").astype(int)
        places, place = places.set_axis(order).sort_index(), place.map(order)

    if parts is not None:
        place = pd.concat([settle(part, places)[1] for _, part in rows.groupby(np.asarray(parts))]).sort_index()
    return rows.assign(place=place)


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
    one, other = (places[FROM_CENTRE].dropna().to_numpy(dtype=float) for places in (one, other))
    if len(one) != len(other) or not len(one):
        return np.nan
    goes_with, = give_players(one[None], other)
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
