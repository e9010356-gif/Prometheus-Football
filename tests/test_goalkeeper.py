"""Who is the goalkeeper, and what if somebody else goes in goal? On small hand-made matches, then on the real one.

One frame per second, 200 seconds per half. Both teams stand still in a 4-4-2 and change sides at half-time.
Every test writes down who stands where, from which frame to which frame.
"""
import numpy as np
import pandas as pd
import pytest

from prometheus.goalkeeper import find_goalkeepers, goalkeeper_series, time_at_the_back
from prometheus.schema import BALL, COLUMNS, normalize_direction, validate
from prometheus.team_metrics import match_metrics

HALF = 200
GOAL = (-48.0, 0.0)
OUTFIELD = {"d1": (-25, -20), "d2": (-27, -7), "d3": (-27, 7), "d4": (-25, 20), "m1": (-10, -20), "m2": (-12, -6),
            "m3": (-12, 6), "m4": (-10, 20), "f1": (3, -6), "f2": (4, 6)}


def outfield(*without):
    """The ten outfield players as (name, place, first frame, last frame): all of them play the whole match."""
    return [(name, place, 1, 2 * HALF) for name, place in OUTFIELD.items() if name not in without]


ELEVEN = [*outfield(), ("keeper", GOAL, 1, 2 * HALF)]


def a_match(*home):
    """A match in the common data format in which nobody is marked as a goalkeeper yet.

    home: (name, place, first frame, last frame) of everybody in the home team, in its own view.
    """
    away = [(f"away_{name}", *rest) for name, *rest in ELEVEN]
    rows = []
    for frame in range(1, 2 * HALF + 1):
        period, side = (1, 1) if frame <= HALF else (2, -1)
        now = (period, frame, float((frame - 1) % HALF + 1))
        for team, players, sign in (("home", home, side), ("away", away, -side)):
            rows += [(*now, team, name, False, sign * x, sign * y, 1.0, True)
                     for name, (x, y), first, last in players if first <= frame <= last]
        rows.append((*now, BALL, BALL, False, 0.0, 0.0, 1.0, True))
    return pd.DataFrame(rows, columns=COLUMNS)


def keepers(match):
    """The goalkeepers of the home team that are found: [names in the first half, names in the second half]."""
    found = match[find_goalkeepers(match) & (match["team"] == "home")]
    return [sorted(found.loc[found["period"] == period, "player_id"].unique()) for period in (1, 2)]


def test_the_goalkeepers_of_both_teams_are_found():
    match = a_match(*ELEVEN)
    match["is_goalkeeper"] = find_goalkeepers(match)
    assert validate(match)
    assert set(match.loc[match["is_goalkeeper"], "player_id"]) == {"keeper", "away_keeper"}
    assert match["is_goalkeeper"].sum() == 2 * 2 * HALF  # in every frame, and nobody else


def test_a_goalkeeper_who_is_replaced():
    at_half_time = a_match(*outfield(), ("first", GOAL, 1, HALF), ("second", GOAL, HALF + 1, 2 * HALF))
    assert keepers(at_half_time) == [["first"], ["second"]]
    # During a half: for one frame both are there, and the new one comes from the touchline.
    later = a_match(*outfield(), ("first", GOAL, 1, 320), ("second", (0.0, 34.0), 320, 330), ("second", GOAL, 331, 400))
    assert keepers(later) == [["first"], ["first", "second"]]


def test_a_goalkeeper_who_is_sent_off():
    # Half a minute later a forward goes off for the second goalkeeper. In between nobody is one.
    match = a_match(*outfield("f2"), ("f2", OUTFIELD["f2"], 1, 300), ("first", GOAL, 1, 270),
                    ("second", GOAL, 300, 400))
    assert keepers(match) == [["first"], ["first", "second"]]
    in_between = match[match["frame"].between(271, 299)]
    assert not find_goalkeepers(match)[in_between.index[in_between["team"] == "home"]].any()


def test_an_outfield_player_who_is_in_goal_for_a_whole_half():
    # All substitutes are used and the goalkeeper is hurt: a defender does it after half-time, and only then he is one.
    match = a_match(*outfield("d4"), ("d4", OUTFIELD["d4"], 1, HALF), ("first", GOAL, 1, HALF),
                    ("d4", GOAL, HALF + 1, 2 * HALF))
    assert keepers(match) == [["first"], ["d4"]]


def test_a_team_that_plays_in_the_opponents_half():
    # The whole team stands 38 m further up. Its goalkeeper is still at the back, although he is close to the halfway line.
    match = a_match(*[(name, (x + 38, y), first, last) for name, (x, y), first, last in ELEVEN])
    assert keepers(match) == [["keeper"], ["keeper"]]


def test_the_last_minute_does_not_make_a_goalkeeper():
    # The goalkeeper goes up for a corner, a defender is the deepest player, and a substitute the most advanced one.
    match = a_match(*outfield(), ("keeper", GOAL, 1, 370), ("keeper", (45.0, 0.0), 371, 400),
                    ("late", (47.0, 5.0), 375, 400))
    assert keepers(match) == [["keeper"], ["keeper"]]


def test_a_hidden_goalkeeper_is_still_the_goalkeeper():
    # The mark says who he is, not whether he is seen.
    match = a_match(*ELEVEN)
    hidden = (match["player_id"] == "keeper") & (match["frame"] % 3 == 0)
    match.loc[hidden, ["is_visible", "confidence"]] = [False, 0.2]
    assert find_goalkeepers(match)[hidden].all()
    assert keepers(match) == [["keeper"], ["keeper"]]


def test_the_order_of_the_rows_does_not_matter():
    match = a_match(*outfield(), ("first", GOAL, 1, 320), ("second", GOAL, 320, 400))
    mixed = match.sample(frac=1, random_state=2)
    pd.testing.assert_series_equal(find_goalkeepers(mixed).sort_index(), find_goalkeepers(match))


def test_when_two_goalkeepers_are_there_the_one_in_the_goal_counts():
    match = a_match(*outfield(), ("first", GOAL, 1, 320), ("second", (0.0, 34.0), 320, 330), ("second", GOAL, 331, 400))
    match["is_goalkeeper"] = find_goalkeepers(match)
    depth = goalkeeper_series(normalize_direction(match, "home"), "home")["gk_depth"]
    assert len(depth) == 2 * HALF
    assert depth.loc[[319, 320, 321, 330, 331]].tolist() == [4.5, 4.5, 52.5, 52.5, 4.5]


# ---------------------------------------------------------------- the real match

def test_the_real_goalkeepers_are_found_without_any_doubt(real_match):
    share = time_at_the_back(real_match)
    assert share[share > 0.5].index.tolist() == [("away", 1, "Player25"), ("away", 2, "Player25"),
                                                 ("home", 1, "Player11"), ("home", 2, "Player11")]
    assert share[share > 0.5].min() > 0.97 and share[share <= 0.5].max() < 0.01


def replaced(match, frame, both):
    """The same match, but after this frame the home goalkeeper has another name.

    both: in this frame the two are there, as at every substitution in the Metrica data (the new one at the touchline)
    """
    match = match.astype({"player_id": str})
    keeper = match["player_id"] == "Player11"
    comes = match[keeper & (match["frame"] == frame) & both].assign(player_id="Player99", x=0.0, y=34.0)
    match.loc[keeper & (match["frame"] > frame), "player_id"] = "Player99"
    match = pd.concat([match, comes]).sort_values("frame", kind="stable", ignore_index=True)
    return match.assign(is_goalkeeper=find_goalkeepers(match))


@pytest.mark.parametrize("change, both", [(100_000, True), (71_268, False)])  # in the second half; at half-time
def test_a_new_goalkeeper_changes_no_metric(real_match, real_tables, change, both):
    # Only a name changes, so every number has to stay the same. Five minutes to each side of the change are enough.
    part = real_match[real_match["frame"].between(change - 7500, change + 7500)]
    tables = match_metrics(replaced(part, change, both))
    for team, table in tables.items():
        assert len(table) == 15_001
        pd.testing.assert_frame_equal(table, real_tables[team].loc[table.index], rtol=0, atol=1e-9)


@pytest.mark.parametrize("seconds", [2, 5, 60, 900])
def test_a_live_match_knows_the_goalkeepers_at_once(real_match, seconds):
    for period in (1, 2):
        so_far = real_match[(real_match["period"] == period) & (real_match["timestamp"] <= seconds)]
        assert np.array_equal(find_goalkeepers(so_far), so_far["is_goalkeeper"])
