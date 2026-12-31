"""How far is a team from its normal: on small hand-made matches (hand_made.py)."""
import numpy as np
import pandas as pd
import pytest

from hand_made import SPOTS, a_normal, a_team, out_of_view, swapped
from prometheus.deviation import (HOW, KINDS, PARTS, WHERE, by_kind, common_state, deviation, farthest, runs_outside,
                                  typical, whole_halves)
from prometheus.normal_profile import LIMIT, METRICS, MINUTE_NOISE, PLACE_LIMIT, compare, learn, usual_stray
from prometheus.places import ENOUGH
from prometheus.shuffle import shuffled

DROPPED = SPOTS + np.array([(0, 0)] * 4 + [(-8, 0)] * 4 + [(0, 0)] * 2)  # the midfield 8 m nearer to the back line


def at(table, period, minute):
    """The row of one moment."""
    return table[(table["period"] == period) & (table["timestamp"] == 60 * minute)].iloc[0]


# ---------------------------------------------------------------- one number and its reason

def test_the_largest_distance_is_the_score():
    distance = pd.Series({"width": 0.4, "depth": -1.3, "places": 0.9, "gk_depth": np.nan})
    assert farthest(distance) == (1.3, "depth")                      # the sign says only: less than normal
    score, what = farthest(distance * np.nan)
    assert np.isnan(score) and what is None


def test_a_team_that_never_changes():
    team = a_team([(1800, 40)], [(1800, 40)])
    scores = deviation(*team, "with")
    # The first half has to learn for 15 minutes and is judged from 20:00 on, the second one from its first 5 minutes.
    minutes = (scores["timestamp"] / 60).groupby(scores["period"])
    known = scores["score"].notna()
    assert minutes.agg(["min", "max", "size"]).to_numpy().tolist() == [[5, 30, 26]] * 2
    assert (scores["timestamp"] / 60)[known].groupby(scores["period"]).min().tolist() == [20, 5]
    assert (scores.loc[known, "score"] < 1e-9).all() and (scores["seconds"] == 300).all()
    assert scores.columns.tolist() == ["period", "timestamp", "seconds", "seen", "age", "confidence", "no_decision",
                                       *PARTS, "score", "what", "now", "normal"]
    assert team[0].loc[scores.index, "timestamp"].tolist() == scores["timestamp"].tolist()  # the index is the frame


def test_a_metric_leaves_its_normal():
    table, rows = a_team([(1500, 40), (900, 40)])
    table.loc[table["timestamp"] > 1500, "width"] = 43.5             # 3.5 m wider from 25:00 on
    scores = deviation(table, rows, "without")
    usually = MINUTE_NOISE["without"]["width"] * np.sqrt(60 / 300 + 60 / 900)
    assert at(scores, 1, 25)["score"] == 0
    assert at(scores, 1, 27)["width"] == pytest.approx(2 / 5 * 3.5 / usually / LIMIT)  # two of the five minutes
    now = at(scores, 1, 30)
    assert now["score"] == now["width"] == pytest.approx(3.5 / usually / LIMIT) and now["score"] > 0.9
    assert now[["what", "now", "normal"]].tolist() == ["width", 43.5, 40]
    assert at(scores, 1, 40)["score"] == now["score"]                # the normal does not get used to it


def test_the_places_leave_their_normal():
    scores = deviation(*a_team([(1500, 40), (900, 40, DROPPED)]), "with")
    now = at(scores, 1, 30)
    back, others = usual_stray([1, 10], "with", 300, 900)
    assert now["places"] == pytest.approx(np.sqrt(4 / 10) * 8 / others / PLACE_LIMIT) and others > back
    assert now[["what", "now", "normal"]].tolist() == ["places", pytest.approx(4 * 8 / 10), 0]
    assert now["score"] == now["places"] and (scores[METRICS].dropna() == 0).all(axis=None)


def test_new_names_on_the_same_places_are_no_deviation():
    scores = deviation(*a_team([(1500, 40), (900, 40, SPOTS, swapped("h3", "h7"))]), "with")
    assert at(scores, 1, 35)["score"] == 0


def test_no_answer_with_too_little_play():
    team = a_team([(1200, 40), (270, None), (ENOUGH, 40), (400, None), (300, 40)])
    scores = deviation(*team, "with")
    assert at(scores, 1, 25)[["seconds", "score"]].tolist() == [ENOUGH, 0]                  # just enough
    assert at(scores, 1, 24)["seconds"] == 60 and at(scores, 1, 29)["seconds"] == ENOUGH
    assert at(scores, 1, 31)[["seconds"]].tolist() == [0]
    for minute in (30, 31):                                          # 10 s and nothing
        now = at(scores, 1, minute)
        assert now[[*PARTS, "score", "now", "normal"]].isna().all() and pd.isna(now["what"])
        assert now["no_decision"] == "too little play" and pd.isna(now["confidence"])


@pytest.mark.parametrize("parts, moments", [([(200, 40)], 0), ([(400, None), (1, 40)], 2)])
def test_the_first_minutes_of_a_match(parts, moments):
    scores = deviation(*a_team(parts), "with")                       # not five minutes yet, or nobody had the ball
    assert len(scores) == moments and scores["score"].isna().all() and "places" in scores


@pytest.mark.parametrize("minutes, play, answer", [(5, 30, True), (5, 29, False), (10, 60, True), (10, 59, False),
                                                   (3, 30, True), (3, 29, False)])
def test_how_much_play_is_enough(minutes, play, answer):
    # A tenth of the minutes that are judged, and 30 s at least.
    team = a_team([(900, 40), (60 * minutes - play, None), (play, 40)])
    scores = deviation(*team, "with", minutes=minutes, before=a_normal(600, 40))
    now = at(scores, 1, 15 + minutes)
    assert now["seconds"] == play and pd.notna(now["score"]) == answer


# ---------------------------------------------------------------- when it stays beyond the edge, and what it is about

def scored(*halves):
    """What runs_outside() needs. One list of scores per half, one score per minute, None = no decision."""
    return pd.concat([pd.DataFrame({"period": period, "score": np.array(half, dtype=float)})
                      for period, half in enumerate(halves, start=1)], ignore_index=True)


@pytest.mark.parametrize("at_least, runs", [(1, [[1, 2], [4], [6], [7, 8, 9]]), (2, [[1, 2], [7, 8, 9]]),
                                            (3, [[7, 8, 9]]), (4, [])])
def test_runs_beyond_the_edge(at_least, runs):
    # A run ends with a normal moment (1 is still normal), with a moment without a decision, and with the half.
    moments = scored([0.5, 1.1, 1.2, None, 1.3, 1.0, 1.4], [1.2, 1.3, 1.1])
    assert [run.index.tolist() for run in runs_outside(moments, at_least)] == runs


def test_no_runs():
    assert runs_outside(scored([0.5, 1.0, None])) == [] and runs_outside(scored([])) == []


def test_the_typical_moment_of_a_run():
    run = pd.DataFrame({"what": ["depth", "places", "places", "places"], "now": [39.0, 9.0, 5.0, 6.0]})
    assert typical(run)["now"] == 6                                  # the most common reason, and of that the middle
    assert typical(run.iloc[:1])["what"] == "depth"


def test_every_part_is_of_one_kind():
    assert sorted(part for parts in KINDS.values() for part in parts) == sorted(PARTS)
    assert list(KINDS) == [*WHERE, *HOW]


def test_the_largest_distance_of_each_kind_with_its_sign():
    moments = pd.DataFrame(0.0, index=[7, 8, 9], columns=PARTS)
    moments.loc[7, ["line_height", "gk_depth"]] = 0.5, -0.9          # less by more than the other one is more
    moments.loc[8, ["line_height", "gk_depth"]] = 0.9, -0.5
    moments.loc[8, "places"] = np.nan                                # only nine players to be seen
    moments.loc[9] = np.nan                                          # no decision
    kinds = by_kind(moments)
    assert kinds["Up the pitch"].tolist()[:2] == [-0.9, 0.9] and kinds.index.tolist() == [7, 8, 9]
    assert np.isnan(kinds.loc[8, "The ten places"])
    assert kinds.loc[8].drop(["The ten places", "Up the pitch"]).eq(0).all()
    assert kinds.loc[9].isna().all()


# ---------------------------------------------------------------- how sure, or no decision

def hidden(table, begin, end, share):
    """In this share of the seconds between two minutes too few players are in view."""
    second = np.ceil(table["timestamp"])
    gone = (second > 60 * begin) & (second <= 60 * end) & (second % 20 < 20 * share)
    table.loc[gone, ["n_players", *METRICS]] = np.nan
    return table


@pytest.mark.parametrize("share, answer", [(0.05, "high"), (0.1, "high"), (0.15, "medium"), (0.3, "medium"),
                                           (0.35, "low"), (0.5, "low"), (0.55, "too few players in view")])
def test_the_fewer_players_are_in_view_the_less_sure_it_is(share, answer):
    table, rows = a_team([(1800, 40)])
    for begin, end in ((25, 30), (0, 15)):                           # in the last minutes, or while it is learned
        now = at(deviation(hidden(table.copy(), begin, end, share), rows, "with", every=5), 1, 30)
        assert now["seen"] == pytest.approx(1 - share)
        assert answer in (now["confidence"], now["no_decision"])
        assert pd.isna(now["score"]) == (answer not in ("high", "medium", "low"))
    # At the other moments it is as sure as before.
    assert at(deviation(hidden(table.copy(), 25, 30, share), rows, "with", every=5), 1, 25)["confidence"] == "high"


@pytest.mark.parametrize("play, answer", [(60, "high"), (59, "medium"), (45, "medium"), (44, "low"), (30, "low")])
def test_little_play_is_less_sure(play, answer):
    team = a_team([(900, 40), (300 - play, None), (play, 40)])
    assert at(deviation(*team, "with", every=5, before=a_normal(600, 40)), 1, 20)["confidence"] == answer


def test_a_normal_from_little_play_is_less_sure():
    # In the first 15 minutes the team had the ball for 40 s, and never again: nothing else can be compared with it.
    now = at(deviation(*a_team([(40, 40), (860, None), (300, 40)]), "with"), 1, 20)
    assert now["seconds"] == 300 and now["confidence"] == "low"
    now = at(deviation(*a_team([(20, 40), (880, None), (300, 40)]), "with"), 1, 20)
    assert now["no_decision"] == "normal not known yet" and pd.isna(now["score"])


def test_no_decision_when_the_view_is_another_one():
    # From 25:00 on one player is out of view, and the team seems to be 10 m narrower. It is the same team.
    table, rows = a_team([(1500, 40), (900, 30)])
    seen = deviation(table, rows, "with")
    assert at(seen, 1, 27)["score"] > 1
    scores = deviation(out_of_view(table, 25), rows, "with")
    assert at(scores, 1, 26)["score"] == at(seen, 1, 26)["score"]                   # one of five minutes does no harm
    late = scores[scores["timestamp"] >= 28 * 60]
    assert (late["no_decision"] == "another view than before").all() and late["score"].isna().all() and len(late) == 13
    # Without one of the opponents only the gap between the teams is not known.
    scores = deviation(out_of_view(table, 25, column="opponents_missing"), rows, "with")
    now = at(scores, 1, 30)
    assert np.isnan(now["line_opp_gap"]) and now["width"] == at(seen, 1, 30)["width"] and now["score"] > 1


def test_no_decision_when_there_is_nothing_new():
    scores = deviation(*a_team([(1500, 40), (300, None), (60, 40)]), "with")
    moments = [at(scores, 1, minute) for minute in (25, 26, 27, 28, 29, 31)]
    assert [now["age"] for now in moments] == [0, 60, 120, 180, 240, 0]
    assert [now["no_decision"] for now in moments[3:5]] == ["nothing new"] * 2    # there was a minute of play before
    assert all(pd.isna(now["no_decision"]) for now in moments[:3] + moments[5:]) and moments[3]["seconds"] == 120
    assert pd.isna(moments[3]["score"]) and pd.isna(moments[3]["confidence"])


def test_it_says_whether_too_little_is_played_or_too_little_is_seen():
    # 60 s of play in the last minutes, but for 40 of them too few players are in view.
    table, rows = a_team([(1500, 40), (240, None), (60, 40)])
    table.loc[table["timestamp"] > 1760, ["n_players", *METRICS]] = np.nan
    now = at(deviation(table, rows, "with"), 1, 30)
    assert now["seconds"] == 20 and now["no_decision"] == "too few players in view"
    now = at(deviation(*a_team([(1500, 40), (280, None), (20, 40)]), "with"), 1, 30)
    assert now["seconds"] == 20 and now["no_decision"] == "too little play"


def test_the_first_half_is_no_news_for_the_second_one():
    scores = deviation(*a_team([(1500, 40)], [(400, None), (300, 40)]), "with")
    assert np.isnan(at(scores, 2, 5)["age"]) and at(scores, 2, 5)["no_decision"] == "too little play"
    assert at(scores, 2, 10)["age"] == 0


def test_while_it_learns_there_is_no_decision():
    scores = deviation(*a_team([(1500, 40)], [(600, 40)]), "with")
    first = scores[scores["period"] == 1]
    learning = first["timestamp"] < 1200
    assert set(first.loc[learning, "no_decision"]) == {"normal not known yet"} and learning.sum() == 15
    assert set(first.loc[~learning, "confidence"]) == set(scores.loc[scores["period"] == 2, "confidence"]) == {"high"}


# ---------------------------------------------------------------- two halves

def test_the_second_half_is_first_judged_by_the_first_one():
    # At half-time the midfield drops. Until 20:00 that is not normal, then the half knows itself: this is its normal.
    team = a_team([(1500, 40)], [(1800, 40, DROPPED)])
    scores = deviation(*team, "without")
    second = scores[scores["period"] == 2].set_index("timestamp")
    assert second.loc[300, "what"] == "places" and second.loc[300, "now"] == pytest.approx(4 * 8 / 10)
    assert second.loc[300, "score"] == pytest.approx(
        np.sqrt(4 / 10) * 8 / usual_stray([10], "without", 300, 240)[0] / PLACE_LIMIT)
    assert (second.loc[300:1140, "score"].diff().dropna() < 0).all()  # its own play comes in little by little
    assert (second.loc[1200:, "score"] < 1e-9).all()


def test_when_it_is_known_that_the_team_stands_in_another_way_that_is_its_normal():
    # half_time.new_places() has said so after 7 minutes. From then on only this half tells where the places are.
    team = a_team([(1500, 40)], [(1800, 40, DROPPED)])
    scores, usual = (deviation(*team, "without", new_places=known) for known in (7, None))
    second = scores[scores["period"] == 2].set_index("timestamp")
    pd.testing.assert_frame_equal(scores.iloc[:-24], usual.iloc[:-24])
    assert (second.loc[:360, "score"] > 0.8).all() and (second.loc[420:, "score"] < 1e-9).all()
    assert usual.iloc[-24][["timestamp", "what"]].tolist() == [420, "places"] and usual.iloc[-24]["score"] > 0.7


def test_whole_halves_and_what_is_different():
    first, second = whole_halves(*a_team([(1200, 40)], [(1200, 40, DROPPED)])).values()
    assert (first.seconds, second.seconds) == (1200, 1200)
    distance = compare(second, first, "with")
    assert farthest(distance)[1] == "places" and (distance[METRICS] == 0).all()


def test_the_places_of_both_halves_are_the_same_ones():
    # The two deepest places change their order. Without a memory of the first half they would swap their numbers.
    turned = SPOTS + np.array([(2, 0), (-1, 0)] + [(0, 0)] * 8)
    first, second = whole_halves(*a_team([(600, 40)], [(600, 40, turned)])).values()
    assert (second.places["ahead"] - first.places["ahead"]).tolist() == [2, -1] + [0] * 8


def test_the_state_that_both_halves_have():
    # Level for 500 s in both halves, ahead for 100 s and 1000 s: together that is more, but not in the first half.
    # In 900 s of the first half nobody plays: they do not count.
    table, _ = a_team([(500, 40), (100, 40), (900, None)], [(500, 40), (1000, 40)])
    level = (table["timestamp"] <= 500).to_numpy()
    assert common_state(table, pd.Series(np.where(level, "level", "ahead"), index=table.index)) == "level"


def test_only_the_moments_with_the_same_score():
    # Ahead the team is 2 m narrower. It is ahead for a third of the first half, and for all of the second one.
    table, rows = a_team([(800, 40), (400, 38)], [(1200, 38)])
    ahead = pd.Series((table["width"] == 38).to_numpy(), index=table.index)
    every, same = whole_halves(table, rows), whole_halves(table, rows, ahead)
    assert every[2].average["width"] - every[1].average["width"] == pytest.approx(-4 / 3)
    assert same[2].average["width"] - same[1].average["width"] == 0
    assert (same[1].seconds, same[2].seconds) == (400, 1200) and same[1].places["share"].tolist() == [1] * 10
    level = whole_halves(table, rows, ~ahead)                        # never in the second half
    assert level[2].seconds == 0 and compare(level[2], level[1], "with").isna().all()


# ---------------------------------------------------------------- the same live, and from a file

def a_restless_team(seed, halves=2):
    """A team whose metrics and players never stand still, with many interruptions: about 27 minutes in each half."""
    rng = np.random.default_rng(seed)
    parts = [[(int(length), 40 if n % 3 else None) for n, length in enumerate(rng.integers(10, 40, 66))]
             for _ in range(halves)]
    table, rows = a_team(*parts)
    plays = table["n_players"].notna()
    table.loc[plays, METRICS] += rng.normal(0, 3, (plays.sum(), len(METRICS)))
    rows[["ahead", "left"]] += rng.normal(0, 3, (len(rows), 2))
    return table, rows


def test_a_live_match_gives_the_same():
    table, rows = a_restless_team(5)
    everything = deviation(table, rows, "with")
    assert everything["score"].notna().sum() > 25
    for frames in (7000, 12000):
        so_far = table.iloc[:frames]
        live = deviation(so_far, rows[rows["frame"] <= so_far.index[-1]], "with")
        pd.testing.assert_frame_equal(live, everything.loc[:so_far.index[-1]])
    # Also when it becomes known in the ninth minute of the second half. Before that a live match cannot say it.
    everything, half_time = deviation(table, rows, "with", new_places=9), (table["period"] == 1).sum()
    for minute in (8.99, 9, 20):
        so_far = table.iloc[:half_time + round(minute * 300)]
        live = deviation(so_far, rows[rows["frame"] <= so_far.index[-1]], "with", new_places=9 if minute >= 9 else None)
        pd.testing.assert_frame_equal(live, everything.loc[:so_far.index[-1]])


def test_with_a_normal_from_before_the_first_half_begins_at_once():
    team, before = a_team([(1500, 42)]), a_normal(600, 40)
    scores = deviation(*team, "with", before=before)
    assert scores["score"].notna().all() and at(scores, 1, 5)["normal"] == 40
    assert at(scores, 1, 5)["what"] == "ball_distance"               # 2 m are far for the smallest of the metrics
    # In a live match the second half can begin with a file of the first one: it is judged in the same way.
    table, rows = a_restless_team(6)
    both, second = deviation(table, rows, "with"), table["period"] == 2
    first = learn(table[~second], rows[rows["period"] == 1])
    alone = deviation(table[second], rows[rows["period"] == 2], "with", before=first)
    pd.testing.assert_frame_equal(alone, both[both["period"] == 2])


@pytest.mark.parametrize("minutes, every, first", [(5, 1, 20), (3, 2.5, 18), (10, 2, 26)])
def test_against_a_slow_second_calculation(minutes, every, first):
    table, rows = a_restless_team(minutes, halves=1)
    scores = deviation(table, rows, "without", minutes, every)
    assert (scores["timestamp"].iloc[:3] / 60).tolist() == [minutes, minutes + every, minutes + 2 * every]
    known = scores[scores["score"].notna()]
    assert known["timestamp"].iloc[0] / 60 == first                  # 15 minutes to learn, and these minutes after them
    learned = learn(table[table["timestamp"] <= 900], rows[rows["timestamp"] <= 900])
    for _, line in known.iterrows():
        last, seen = (part[(part["timestamp"] > line["timestamp"] - 60 * minutes)
                           & (part["timestamp"] <= line["timestamp"])] for part in (table, rows))
        distance = compare(learn(last, seen, learned), learned, "without")
        assert line[PARTS].tolist() == pytest.approx(distance[PARTS].tolist())
        assert line["score"] == pytest.approx(distance.abs().max()) and line["score"] == abs(line[line["what"]])


# ---------------------------------------------------------------- a shuffled match

def test_a_shuffled_match_has_the_same_spells_in_another_order():
    halves = [[(20, 40, SPOTS), (10, None), (30, 41, DROPPED), (5, None), (40, 42, SPOTS, swapped("h1", "h2"))],
              [(15, 43, DROPPED), (8, None), (25, 44, SPOTS)]]
    table, rows = a_team(*halves)
    new, players_then = shuffled(table, rows, np.random.default_rng(1))
    assert not new["width"].equals(table["width"])
    pd.testing.assert_series_equal(new["n_players"], table["n_players"])      # it is played in the same moments
    pd.testing.assert_frame_equal(new[["period", "timestamp"]], table[["period", "timestamp"]])
    assert new["width"].value_counts().to_dict() == table["width"].value_counts().to_dict()
    order = new["width"].dropna().loc[lambda values: values != values.shift()].tolist()
    assert sorted(order[:5]) == sorted(set(order[:5]))                        # no spell is torn into pieces
    # The players belong to the same spells: whoever is seen in a frame fits to the metrics of that frame.
    assert players_then["frame"].tolist() == rows["frame"].tolist()
    where = {40: SPOTS, 41: DROPPED, 42: SPOTS, 43: DROPPED, 44: SPOTS}
    for frame, look in players_then.groupby("frame"):
        assert look[["ahead", "left"]].to_numpy().tolist() == where[new.loc[frame, "width"]].tolist()
        assert (look["player_id"].iloc[0] == "h2") == (new.loc[frame, "width"] == 42)
    again, _ = shuffled(table, rows, np.random.default_rng(1))
    pd.testing.assert_frame_equal(again, new)


def test_a_change_is_gone_in_a_shuffled_match():
    # 40 m wide for 30 spells, then 60 m for 20. Dealt out anew, the last 20 spells are like all the others: 48 m.
    team = a_team([part for width in [40] * 30 + [60] * 20 for part in ((10, width), (2, None))])
    late = team[0]["timestamp"] > 30 * 12
    widths = [shuffled(*team, np.random.default_rng(seed))[0].loc[late, "width"].mean() for seed in range(40)]
    assert team[0].loc[late, "width"].mean() == 60 and np.mean(widths) == pytest.approx(48, abs=1)
