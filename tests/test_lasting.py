"""Does it last? The count, on small hand-made answers, one letter per minute (from 5:00 on)."""
import numpy as np
import pandas as pd
import pytest

from hand_made import NAMES, SPOTS, a_match, a_team
from prometheus.lasting import LASTS, count_points, episodes, reasons_for
from prometheus.shuffle import shuffled_minutes
from prometheus.time_windows import between

def points(scores, kind="team"):
    return count_points(scores, "home", kind)["points"].tolist()


# ---------------------------------------------------------------- the count

@pytest.mark.parametrize("with_ball, without, expected", [
    ("..TT.T", "......", [0, 0, 1, 2, 0, 1]),     # a usual minute sets it back to 0
    ("..TT..", "...TT.", [0, 0, 1, 3, 4, 0]),     # a minute can give two points, and one phase is enough to go on
    ("TPT", "...", [1, 2, 3]),                    # the reason may change
    ("Ttt.", "....", [1, 1, 1, 0]),               # nothing new, no point, but it is not as usual, either
    ("Tt.t", "....", [1, 1, 0, 1]),               # after a usual minute it begins again: this is a first answer
    ("TttT", ".TT.", [1, 2, 3, 4]),               # what is new without the ball counts for itself
    ("T--T", "----", [1, 1, 1, 2]),               # no answer at all: the count waits
    ("T--T", "-.--", [1, 0, 0, 1]),               # one usual answer is enough
    ("--T-", "----", [0, 0, 1, 1])])
def test_the_points_of_every_minute(with_ball, without, expected):
    assert points(a_match(with_ball, without)) == expected
    assert points(a_match(without, with_ball)) == expected


def test_both_halves_begin_at_zero():
    assert points(a_match("..TT T.", ".... ..")) == [0, 0, 1, 2, 1, 0]
    assert points(a_match("..T- -T", ".... --")) == [0, 0, 1, 0, 0, 1]


def test_the_team_and_the_game_are_counted_apart():
    scores = a_match("TTGGT", "...T.")
    assert points(scores, "team") == [1, 2, 0, 1, 2]  # at the third minute only the game has moved
    assert points(scores, "game") == [0, 0, 1, 2, 0]


def test_what_the_table_of_the_count_says():
    count = count_points(a_match("T--", "--T"), "home", "team")
    assert count.index.tolist() == [1500, 3000, 4500] and count["timestamp"].tolist() == [300, 360, 420]
    assert count["with"].tolist() == [True, False, False] and count["without"].tolist() == [False, False, True]
    assert count["no_decision"].isna().tolist() == [True, False, True]  # one of the two answers is enough
    assert count["no_decision"].iloc[1] == "too little play"


# ---------------------------------------------------------------- the verdict

def verdicts(scores):
    found = episodes(scores)
    return list(zip(found["period"], found["begin"] / 60, found["end"] / 60, found["points"], found["verdict"]))


def test_the_verdict():
    assert LASTS == 9
    enough, few = "T" * 9, "T" * 8
    assert verdicts(a_match(enough + ".", "." * 10)) == [(1, 5, 13, 9, "lasting")]
    assert verdicts(a_match(few + ".", "." * 9)) == [(1, 5, 12, 8, "temporary")]
    assert verdicts(a_match(few, "." * 8)) == [(1, 5, 12, 8, "open")]               # the half is over
    assert verdicts(a_match(few + "--", "." * 8 + "--")) == [(1, 5, 12, 8, "open")]
    assert verdicts(a_match(few + " T.", "." * 8 + " ..")) == [(1, 5, 12, 8, "open"), (2, 5, 5, 1, "temporary")]
    assert verdicts(a_match(".TTTTT.", ".TTTT..")) == [(1, 6, 10, 9, "lasting")]    # with and without the ball
    assert verdicts(a_match("...T. T....", "..... .....")) == [(1, 8, 8, 1, "temporary"), (2, 5, 5, 1, "temporary")]
    assert verdicts(a_match(".....", ".....")) == []


def test_when_it_is_known():
    found = episodes(a_match("." + "T" * 10 + ".TT", "." * 14))
    assert found["known"].iloc[0] / 60 == 14 and np.isnan(found["known"].iloc[1])  # the ninth point, not the last
    assert found["end"].iloc[0] / 60 == 15


def test_every_team_and_kind_has_its_own_rows_in_time_order():
    scores = a_match("...GG.", "......") | a_match(".T....", "....TT", "away")
    found = episodes(scores)
    assert list(zip(found["team"], found["kind"], found["begin"] / 60)) == [
        ("away", "team", 6), ("home", "game", 8), ("away", "team", 9)]


def test_the_moment_that_describes_it_best():
    scores = a_match("TTTP.", ".....")
    one = episodes(scores).iloc[0]
    assert one["with"] == 3000 and pd.isna(one["without"])          # the most common reason, of that the middle one
    assert reasons_for(one, scores) == {"with": "Width: 45.1 m, normally 40.0 m"}
    scores = a_match("T.", "P.")
    assert reasons_for(episodes(scores).iloc[0], scores) == {"with": "Width: 45.0 m, normally 40.0 m",
                                                             "without": "The ten places: moved by 5.0 m"}
    scores = a_match("T...", "TTTT")                                # three usual minutes with the ball are no reason
    assert reasons_for(episodes(scores).iloc[0], scores)["with"] == "Width: 45.0 m, normally 40.0 m"


def test_the_other_kind_is_never_the_reason():
    # At 6:00 and 7:00 the game has moved, too. That is not why the team is not as usual without the ball.
    scores = a_match(".GG.", ".TT.")
    found = episodes(scores).set_index("kind")
    assert list(reasons_for(found.loc["team"], scores)) == ["without"]
    assert list(reasons_for(found.loc["game"], scores)) == ["with"]


def test_a_live_match_gives_the_same_so_far():
    rng = np.random.default_rng(1)
    words = ["".join(rng.choice(list("..TTPGt-"), 40)) for _ in range(2)]
    scores = a_match(*words)
    whole, every = count_points(scores, "home", "team"), episodes(scores)
    for minutes in range(41):
        so_far = {key: table.iloc[:minutes] for key, table in scores.items()}
        pd.testing.assert_frame_equal(count_points(so_far, "home", "team"), whole.iloc[:minutes])
        known = episodes(so_far)
        over = known[known["verdict"] != "open"]
        final = every.set_index(["kind", "begin"])["verdict"]
        assert [final[one.kind, one.begin] for one in over.itertuples()] == over["verdict"].tolist()


# ---------------------------------------------------------------- whole minutes in another order

def test_blocks_of_minutes_are_dealt_out_for_both_series_alike():
    # Two halves of 5 and 4 minutes: blocks of 2 minutes leave one minute of the first half. Every minute has a width
    # and a player of its own.
    halves = [[(60, value, SPOTS, [*NAMES[:-1], f"p{value}"]) for value in range(10 * period, 10 * period + length)]
              for period, length in ((1, 5), (2, 4))]
    table, rows = a_team(*halves)
    series = {"with": (table, rows), "without": (table.assign(width=-table["width"]), rows)}
    seen = set()
    for seed in range(20):
        dealt = shuffled_minutes(series, np.random.default_rng(seed), 2)
        new, players = dealt["with"]
        pd.testing.assert_frame_equal(new[["period", "timestamp"]], table[["period", "timestamp"]])
        order = [between(new[new["period"] == period], minute, minute + 1)["width"].unique().tolist()
                 for period, length in ((1, 5), (2, 4)) for minute in range(length)]
        assert all(len(one) == 1 for one in order)                   # every minute is still in one piece
        order = [int(one) for one, in order]
        assert order.pop(4) == 14                                    # what is left over stays
        pairs = list(zip(order[::2], order[1::2]))
        assert sorted(pairs) == [(10, 11), (12, 13), (20, 21), (22, 23)]
        seen.add(tuple(pairs))
        # The other series has the same order, and the players are where the metrics are.
        assert (dealt["without"][0]["width"] == -new["width"]).all()
        assert players["frame"].is_monotonic_increasing and len(players) == len(rows)
        for column in ("period", "timestamp"):
            assert (players[column].to_numpy() == new.loc[players["frame"], column].to_numpy()).all()
        own = players[players["player_id"].str.startswith("p")]
        assert own["player_id"].tolist() == [f"p{width:.0f}" for width in new.loc[own["frame"], "width"]]
    assert [len(set(blocks)) for blocks in zip(*seen)] == [4] * 4    # every block has been everywhere
