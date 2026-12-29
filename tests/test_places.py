"""The ten places of a team, on small hand-made matches: who stands where is written down in every test.

One home team in its own view (it attacks to the right), five frames per second. SPOTS are its ten places,
from the deepest to the highest, measured from the centre of the team (the average of each column is 0).
Player h1 stands on place 1, h2 on place 2, and so on, until a test says something else.
"""
import numpy as np
import pandas as pd
import pytest

from prometheus.places import (average_places, changed_places, find_places, give_places, looks, maps_apart,
                               places_moved, player_places)
from prometheus.schema import COLUMNS

FPS = 5
SPOTS = np.array([(-13, 5), (-12, -5), (-11, 15), (-10, -15), (-1, 5), (0, -5), (1, 15), (2, -15), (21, 8), (23, -8)],
                 dtype=float)
NAMES = [f"h{number}" for number in range(1, 11)]


def a_team(*parts, centre=lambda frame: (0.0, 0.0), players=NAMES):
    """The match and a metric table that counts every frame.

    parts: (seconds, spots, names), one after the other. Player number i of the names stands on spot i.
    centre: where the centre of the team is in every frame
    """
    rows, frame = [], 0
    for seconds, spots, names in parts:
        for _ in range(seconds * FPS):
            frame += 1
            x0, y0 = centre(frame)
            rows += [(1, frame, frame / FPS, "home", name, False, x0 + x, y0 + y, 1.0, True)
                     for name, (x, y) in zip(names, spots)]
            rows.append((1, frame, frame / FPS, "home", "keeper", True, x0 - 40.0, 0.0, 1.0, True))
            rows.append((1, frame, frame / FPS, "away", "a1", False, 30.0, 0.0, 1.0, True))
    match = pd.DataFrame(rows, columns=COLUMNS)
    outfield = match[(match["team"] == "home") & ~match["is_goalkeeper"]]
    table = outfield.groupby("frame").agg(period=("period", "first"), timestamp=("timestamp", "first"),
                                          n_players=("x", "size")).astype({"n_players": float})
    return match, table.assign(missing=0)


def the_looks(*parts, **options):
    match, table = a_team(*parts, **options)
    return looks(match, table, "home")


def swapped(*pairs):
    """The names after these pairs of players have changed places."""
    names = list(NAMES)
    for a, b in pairs:
        i, j = names.index(a), names.index(b)
        names[i], names[j] = names[j], names[i]
    return names


def spots_of(average):
    return average[["ahead", "left"]].to_numpy(dtype=float)


# ---------------------------------------------------------------- looks

def test_one_look_per_second_measured_from_the_centre_of_the_team():
    rows = the_looks((4, SPOTS, NAMES), centre=lambda frame: (frame, -frame))  # the whole team walks away
    assert rows["frame"].unique().tolist() == [5, 10, 15, 20]                  # on every full second of the clock
    assert set(rows["player_id"]) == set(NAMES)                                # no goalkeeper, no opponents, no ball
    first = rows[rows["player_id"] == "h1"]
    assert first[["x", "y"]].to_numpy().tolist() == [[-8, 0], [-3, -5], [2, -10], [7, -15]]
    assert first[["ahead", "left"]].to_numpy().tolist() == [[-13, 5]] * 4


def test_empty_frames_of_the_table_do_not_count():
    match, table = a_team((10, SPOTS, NAMES))
    table.loc[(table.index <= 7) | (table.index > 27), "n_players"] = np.nan  # another phase, or the game is stopped
    assert looks(match, table, "home")["frame"].unique().tolist() == [10, 15, 20, 25]


def test_only_frames_with_the_usual_number_of_players():
    match, table = a_team((3, SPOTS, NAMES), (1, SPOTS[:9], NAMES[:9]), (1, SPOTS, NAMES))
    rows = looks(match, table, "home")
    assert rows.groupby("frame").size().tolist() == [10] * 4
    assert not rows["frame"].between(16, 20).any()
    # After a red card nine is the usual number, and the team has nine places.
    match, table = a_team((1, SPOTS, NAMES), (3, SPOTS[:9], NAMES[:9]))
    rows = looks(match, table, "home")
    assert rows.groupby("frame").size().tolist() == [9] * 3
    assert find_places(rows)["place"].nunique() == 9


def test_nobody_sees_a_player():
    match, table = a_team((3, SPOTS, NAMES))
    match.loc[(match["player_id"] == "h1") & (match["frame"] <= 5), "is_visible"] = False
    table.loc[table.index <= 5, ["n_players", "missing"]] = [9, 1]
    assert looks(match, table, "home")["frame"].unique().tolist() == [10, 15]
    # Also when nine is what is seen most of the time: he is on the pitch, so this is no red card.
    table.loc[table.index <= 10, ["n_players", "missing"]] = [9, 1]
    assert looks(match, table, "home")["frame"].unique().tolist() == [15]


def test_a_look_does_not_depend_on_what_was_seen_before():
    # Without the first three frames the same moments are looked at later on, not other ones.
    match, table = a_team((10, SPOTS, NAMES))
    whole = looks(match, table, "home")
    table.loc[table.index <= 3, "n_players"] = np.nan
    pd.testing.assert_frame_equal(looks(match, table, "home"), whole)


def test_the_order_of_the_rows_does_not_matter():
    match, table = a_team((40, SPOTS, NAMES), (40, SPOTS, swapped(("h1", "h8"))))
    rows = looks(match, table, "home")
    mixed = looks(match.sample(frac=1, random_state=1), table, "home")
    key = ["frame", "player_id"]
    pd.testing.assert_frame_equal(find_places(mixed).sort_values(key, ignore_index=True),
                                  find_places(rows).sort_values(key, ignore_index=True))


# ---------------------------------------------------------------- who stands where

def test_every_place_gets_one_player_so_that_the_whole_team_fits():
    # The first player is nearer to the place at 10, but the second one needs it more.
    places = pd.DataFrame({"ahead": [0.0, 10.0], "left": [0.0, 0.0]}, index=[1, 2])
    rows = pd.DataFrame({"ahead": [6.0, 12.0, 11.0, -1.0], "left": 0.0})  # two looks of two players
    assert give_places(rows, places).tolist() == [1, 2, 2, 1]


def test_two_small_ways_are_better_than_one_long_one():
    # h2 stands exactly on place 1. But then h1 would have to go 4 m to place 2, and long ways count more: 4 x 4 = 16.
    # The other way round it is 1.4 m and 3.2 m: 2 + 10 = 12.
    rows = pd.DataFrame({"player_id": ["h1", "h2"], "ahead": [0.0, 1.0], "left": [0.0, 1.0]})
    places = pd.DataFrame({"ahead": [1.0, 0.0], "left": [1.0, 4.0]}, index=[1, 2])
    assert give_places(rows, places).tolist() == [1, 2]


def test_two_players_change_places():
    stands = find_places(the_looks((60, SPOTS, NAMES), (30, SPOTS, swapped(("h3", "h4")))))
    average = average_places(stands)
    assert average.index.tolist() == list(range(1, 11)) and spots_of(average).tolist() == SPOTS.tolist()
    assert average.loc[[3, 4], "player_id"].tolist() == ["h3", "h4"]
    assert average.loc[[2, 3, 4], "share"].tolist() == pytest.approx([1, 2 / 3, 2 / 3])
    he = stands[stands["player_id"] == "h3"]
    assert he["place"].tolist() == [3] * 60 + [4] * 30                 # the very second in which he moves over
    # The average of his name lies between the two places, where he never stands.
    assert he[["ahead", "left"]].mean().tolist() == pytest.approx([-32 / 3, 5])


def test_a_substitute_who_plays_somewhere_else():
    # h11 comes on for h4 but plays on the place of h7, and h7 moves over.
    names = [{"h4": "h7", "h7": "h11"}.get(name, name) for name in NAMES]
    average = average_places(find_places(the_looks((40, SPOTS, NAMES), (60, SPOTS, names))))
    assert spots_of(average).tolist() == SPOTS.tolist()
    assert average.loc[[4, 7], "player_id"].tolist() == ["h7", "h11"]
    assert average.loc[[4, 7], "share"].tolist() == pytest.approx([0.6, 0.6])


def test_places_are_numbered_from_the_deepest_to_the_highest():
    order = [9, 3, 0, 8, 5, 1, 7, 2, 6, 4]                             # the names say nothing about the places
    average = average_places(find_places(the_looks((40, SPOTS[order], NAMES))))
    assert average["ahead"].is_monotonic_increasing
    assert sorted(map(tuple, spots_of(average))) == sorted(map(tuple, SPOTS))


def test_places_are_found_although_nobody_stands_still():
    # Everybody roams around his place, most of the time within 6 m of it, and three of them change places.
    rng = np.random.default_rng(3)
    after = swapped(("h2", "h6"), ("h6", "h9"))
    match, table = a_team((400, SPOTS, NAMES), (400, SPOTS, after))
    roam = match["player_id"].isin(NAMES)
    match.loc[roam, ["x", "y"]] += rng.normal(0, 3, (roam.sum(), 2))
    stands = find_places(looks(match, table, "home"))
    average = average_places(stands)
    away = np.hypot(*(spots_of(average)[:, None] - SPOTS).transpose(2, 0, 1)).min(axis=1)
    assert away.max() < 0.6
    for name, places in stands.groupby("player_id")["place"]:
        most = places.value_counts(normalize=True).iloc[0]
        assert most > (0.4 if name in ("h2", "h6", "h9") else 0.8), name


# ---------------------------------------------------------------- parts

def test_a_place_that_moves_is_not_hidden():
    wide = SPOTS.copy()
    wide[2], wide[3] = (-11, 23), (-10, -23)                           # both 8 m further out, so the centre stays
    rows = the_looks((60, SPOTS, NAMES), (60, wide, NAMES))
    part = np.where(rows["frame"] <= 60 * FPS, "before", "after")
    average = average_places(find_places(rows, part).assign(part=part), ["part"])
    assert places_moved(average, "before", "after").tolist() == [0, 0, 8, 8, 0, 0, 0, 0, 0, 0]
    assert places_moved(average, "before", "before").max() == 0


def a_map(spots, numbers=None):
    return pd.DataFrame(spots, columns=["ahead", "left"], index=numbers)


def test_two_maps_are_compared_whatever_their_numbers_are():
    wide = SPOTS + np.array([(0, 0)] * 2 + [(0, 8), (0, -8)] + [(0, 0)] * 6)
    order = np.random.default_rng(3).permutation(10)
    assert maps_apart(a_map(SPOTS), a_map(SPOTS[order])) == 0
    assert maps_apart(a_map(wide), a_map(SPOTS[order], list("abcdefghij"))) == pytest.approx(2 * 8 / 10)
    # All together have to fit best: the first place goes with the second one, although it is nearer to the first one.
    assert maps_apart(a_map([(0, 0), (4, 0)]), a_map([(1, 0), (-9, 0)])) == pytest.approx((9 + 3) / 2)


def test_maps_with_another_number_of_places_are_not_compared():
    nine = SPOTS.copy()
    nine[9] = np.nan
    assert np.isnan(maps_apart(a_map(SPOTS), a_map(nine))) and np.isnan(maps_apart(a_map(nine[9:]), a_map(nine[9:])))


def test_a_change_is_not_hidden_when_the_players_roam():
    # The away team of Sample_Game_1 without the ball in both halves, rounded. Everybody roams around his place, and
    # the places are near to each other: on one common map a part of the change disappears.
    first = np.array([(-12, -1), (-11, -11), (-11, 11), (-4, 2), (-3, -19), (-1, 18), (3, -7), (7, 10), (15, -8),
                      (17, 5)])
    second = np.array([(-11, 2), (-12, -9), (-9, 11), (-1, -2), (-8, -19), (-1, 19), (5, -13), (5, 7), (17, -6),
                       (15, 9)])
    first, second = first - first.mean(axis=0), second - second.mean(axis=0)
    match, table = a_team((600, first, NAMES), (600, second, NAMES))
    roam = match["player_id"].isin(NAMES)
    match.loc[roam, ["x", "y"]] += np.random.default_rng(5).normal(0, 4.5, (roam.sum(), 2))
    rows = looks(match, table, "home")
    part = np.where(rows["frame"] <= 600 * FPS, 1, 2)
    truth = np.hypot(*(second - first).T).mean()                       # 3.6 m
    own = places_moved(average_places(find_places(rows, part).assign(part=part), ["part"]), 1, 2).mean()
    common = places_moved(average_places(find_places(rows).assign(part=part), ["part"]), 1, 2).mean()
    assert abs(own - truth) < 0.5
    assert common < truth - 0.6
    # The same when the first part is known already and the second one begins with its places.
    known = average_places(find_places(rows[part == 1]))
    way = average_places(find_places(rows[part == 2], known=known))[["ahead", "left"]] - known[["ahead", "left"]]
    assert abs(np.hypot(way["ahead"], way["left"]).mean() - truth) < 0.5


def test_the_same_place_keeps_its_number_in_every_part():
    # The players rotate, places 1 and 2 change their order, and the whole team stands 10 m further up.
    turned = SPOTS + np.array([(1, 0), (-1, 0)] + [(0, 0)] * 8)
    after = swapped(("h1", "h5"), ("h5", "h9"), ("h2", "h10"))
    rows = the_looks((60, SPOTS, NAMES), (60, turned, after), centre=lambda frame: (0 if frame <= 60 * FPS else 10, 0))
    part = np.where(rows["frame"] <= 60 * FPS, 1, 2)
    average = average_places(find_places(rows, part).assign(part=part), ["part"])
    assert places_moved(average, 1, 2).tolist() == [1, 1] + [0] * 8     # from the centre of the team
    assert spots_of(average.loc[2]).tolist() == turned.tolist()
    assert (average.loc[2, "x"] - average.loc[2, "ahead"] == 10).all()  # where it is on the pitch
    assert average.loc[1, "player_id"].tolist() == NAMES
    assert average.loc[2, "player_id"].tolist() == after


def test_the_search_can_begin_with_places_that_are_known():
    known = average_places(find_places(the_looks((60, SPOTS, NAMES))))
    # Later the deepest places change their order and the players rotate: every place keeps its number.
    turned, after = SPOTS + np.array([(1, 0), (-1, 0)] + [(0, 0)] * 8), swapped(("h1", "h5"), ("h5", "h9"))
    rows = the_looks((40, turned, after))
    average = average_places(find_places(rows, known=known))
    assert spots_of(average).tolist() == turned.tolist() and average["player_id"].tolist() == after
    assert spots_of(average_places(find_places(rows)))[0].tolist() == [-13, -5]  # alone it would begin to count anew
    # Nine places cannot come from ten, and neither can places without an answer.
    nine = average_places(find_places(the_looks((40, SPOTS[:9], NAMES[:9])), known=known))
    assert nine["player_id"].tolist() == NAMES[:9]
    unknown = known.assign(ahead=np.nan, left=np.nan)
    assert average_places(find_places(rows, known=unknown))["ahead"].is_monotonic_increasing


def before_and_after(names, after=SPOTS):
    """The usual team for 60 s and then these names on the places for 60 s, with a column that tells which."""
    rows = the_looks((60, SPOTS, NAMES), (60, after, names))
    part = np.where(rows["frame"] <= 60 * FPS, "before", "after")
    return find_places(rows, part).assign(part=part)


def test_who_stands_on_another_place():
    stands = before_and_after(swapped(("h3", "h7"), ("h1", "h9")))
    moved = changed_places(stands, "part", "before", "after")
    assert moved.to_dict("index") == {"h1": {"was": 1, "now": 9}, "h3": {"was": 3, "now": 7},
                                      "h7": {"was": 7, "now": 3}, "h9": {"was": 9, "now": 1}}
    own = player_places(stands, ["part"])
    assert own["before"].to_dict() == {name: place for place, name in enumerate(NAMES, start=1)}
    assert own["after"][["h1", "h2", "h3"]].tolist() == [9, 2, 7]


def test_the_place_of_a_player_is_where_he_stands_most():
    stands = find_places(the_looks((40, SPOTS, NAMES), (30, SPOTS, swapped(("h2", "h5"))),
                                   (20, SPOTS, swapped(("h2", "h6")))))
    assert player_places(stands)[["h2", "h5", "h6"]].tolist() == [2, 5, 6]
    # 40 s on his own place, 30 s and 20 s on two others: together they are more, but no other one alone is.


def test_forwards_who_swap_sides_are_no_news():
    assert len(changed_places(before_and_after(swapped(("h9", "h10"))), "part", "before", "after")) == 0
    # A forward who goes back into midfield is, and so is the player who comes up for him.
    moved = changed_places(before_and_after(swapped(("h8", "h10"))), "part", "before", "after")
    assert moved["now"].to_dict() == {"h8": 10, "h10": 8}


def test_a_substitution_moves_only_the_teammates():
    # h11 comes on for h4 on the place of h7, and h7 moves over: he is the only one who was there before and after.
    names = [{"h4": "h7", "h7": "h11"}.get(name, name) for name in NAMES]
    moved = changed_places(before_and_after(names), "part", "before", "after")
    assert moved.to_dict("index") == {"h7": {"was": 7, "now": 4}}


# ---------------------------------------------------------------- no forced answers

def test_a_few_seconds_are_no_answer():
    rows = the_looks((40, SPOTS, NAMES), (29, SPOTS, NAMES))
    part = np.where(rows["frame"] <= 40 * FPS, 1, 2)
    average = average_places(find_places(rows, part).assign(part=part), ["part"])
    assert average.loc[1].notna().all(axis=None) and average.loc[2].isna().all(axis=None)
    assert average_places(find_places(rows[rows["frame"] <= 30 * FPS])).notna().all(axis=None)  # 30 are enough


def test_a_team_that_never_had_the_ball():
    match, table = a_team((10, SPOTS, NAMES))
    rows = looks(match, table.assign(n_players=np.nan), "home")
    stands = find_places(rows)
    assert len(rows) == 0 and "place" in stands
    assert len(average_places(stands)) == 0


# ---------------------------------------------------------------- live

def test_a_live_match_sees_the_same_players_at_the_same_places():
    match, table = a_team((50, SPOTS, NAMES), (20, SPOTS, swapped(("h3", "h10"))))
    rows = looks(match, table, "home")
    so_far = looks(match[match["frame"] <= 203], table.loc[:203], "home")
    pd.testing.assert_frame_equal(so_far, rows[rows["frame"] <= 203])
    # Once the places are known, every new second only needs one more look.
    known = average_places(find_places(so_far))
    one_by_one = pd.concat([give_places(look, known) for _, look in rows.groupby("frame")])
    pd.testing.assert_series_equal(one_by_one, find_places(rows)["place"], check_dtype=False)
