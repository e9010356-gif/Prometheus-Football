"""What is normal: on small hand-made halves (hand_made.py)."""
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from hand_made import FPS, NAMES, SPOTS, a_normal, a_table, a_team, out_of_view, players, swapped
from prometheus.normal_profile import (LIMIT, METRICS, MINUTE_NOISE, PLACE_FLOOR, PLACE_LIMIT, REMEMBERED, START,
                                       Normal, Play, compare, how_far_places, learn, load_normals, match_normals,
                                       minute_noise, mix, normal_of_half, normal_over_time, normal_range, places_apart,
                                       same_view, save_normals, usual_distance, usual_stray)
from prometheus.places import ENOUGH
from prometheus.time_windows import between, window_seconds


# ---------------------------------------------------------------- learn

def test_the_normal_is_the_average_of_the_play():
    normal = learn(a_table([(60, 40), (100, None), (30, 43)]))      # 100 s in between do not count
    assert normal.seconds == 90
    assert normal.average["width"] == pytest.approx((60 * 40 + 30 * 43) / 90)
    assert normal.average.index.tolist() == METRICS
    assert normal.places is None                                     # nobody asked for them


def test_only_what_is_in_view_counts():
    # In 30 of the 120 seconds too few players are in view: this is play, but it teaches nothing.
    table = a_table([(90, 40), (30, 60), (100, None)])
    table.loc[table["width"] == 60, ["n_players", *METRICS]] = np.nan
    normal = learn(table)
    assert (normal.seconds, normal.unseen, normal.seen) == (90, 30, 0.75) and normal.average["width"] == 40
    assert learn(a_table([(90, 40)])).seen == 1 and learn(a_table([(90, None)])).seen == 0


def test_a_metric_needs_half_of_the_play():
    # A camera that follows the ball sees the goalkeeper only when the ball is near him.
    table = a_table([(100, 40)])
    table.loc[table["timestamp"] > 50, "gk_depth"] = np.nan
    assert learn(table).average["gk_depth"] == 40
    table.loc[table["timestamp"] > 49, "gk_depth"] = np.nan
    normal = learn(table)
    assert np.isnan(normal.average["gk_depth"]) and normal.average.drop("gk_depth").eq(40).all()


def test_the_normal_places_and_who_stands_there():
    rows = pd.concat([players(60), players(30, names=swapped("h3", "h4"), begin=60)])
    places = learn(a_table([(90, 40)]), rows).places
    assert places[["ahead", "left"]].to_numpy().tolist() == SPOTS.tolist()
    assert places["player_id"].tolist() == NAMES
    assert places["share"].tolist() == pytest.approx([1, 1, 2 / 3, 2 / 3] + [1] * 6)


def test_two_players_who_share_a_place():
    # Both stand there for a minute. Only one name can be shown: always the same one, whoever comes first in the data.
    rows = pd.concat([players(60), players(60, names=swapped("h3", "h4"), begin=60)], ignore_index=True)
    table = a_table([(120, 40)])
    places = learn(table, rows).places
    assert places.loc[[3, 4], "player_id"].tolist() == ["h3", "h3"] and places.loc[[3, 4], "share"].tolist() == [.5, .5]
    turned = rows.iloc[::-1].sort_values("frame", kind="stable", ignore_index=True)
    pd.testing.assert_frame_equal(learn(table, turned).places, places)


def test_known_places_keep_their_numbers():
    # The two deepest places change their order: the numbers follow the places, not the order.
    turned = SPOTS + np.array([(2, 0), (-1, 0)] + [(0, 0)] * 8)
    first = a_normal(60, 40)
    second = learn(a_table([(60, 40)]), players(60, turned, swapped("h1", "h9")), known=first)
    assert second.places[["ahead", "left"]].to_numpy().tolist() == turned.tolist()
    assert second.places.loc[[1, 9], "player_id"].tolist() == ["h9", "h1"]


@pytest.mark.filterwarnings("error")
def test_nothing_has_been_played_yet():
    table, rows = a_team([(60, 40)])
    normal = learn(table[:0], rows[:0])
    assert normal.seconds == 0 and normal.average.isna().all() and normal.places.empty
    assert learn(table[:1]).seconds == 0                             # one frame does not say how long a frame lasts


def test_any_minutes_of_a_half_are_the_same_as_these_minutes_alone():
    # Play keeps sums and takes differences between them. Here they are added up anew, and the places are looked for in
    # a table that only has these minutes. Everybody roams, one metric has more holes, and some frames are not in view.
    rng = np.random.default_rng(8)
    table, rows = a_team([(int(length), 40 if n % 3 else None) for n, length in enumerate(rng.integers(10, 60, 60))])
    plays = table["n_players"].notna()
    table[METRICS] += rng.normal(0, 3, (len(table), len(METRICS)))
    table.loc[rng.random(len(table)) < 0.4, "gk_depth"] = np.nan
    table.loc[plays & (rng.random(len(table)) < 0.2), ["n_players", *METRICS]] = np.nan
    rows[["ahead", "left"]] += rng.normal(0, 3, (len(rows), 2))
    play, first, answers = Play(table, rows), learn(between(table, 0, 6), between(rows, 0, 6)), 0
    for begin, end in [(0, 6), (0, 0), (4, 9), (7.35, 7.95), (12.5, 13.1), (10, 25), (20, 99)]:
        for known in (None, first):
            now, minutes = play.learn(begin, end, known), between(table, begin, end)
            pd.testing.assert_frame_equal(now.places, learn(minutes, between(rows, begin, end), known).places)
            assert (now.seconds, now.unseen) == pytest.approx((
                minutes["n_players"].count() / FPS, (minutes["missing"].count() - minutes["n_players"].count()) / FPS))
            average = minutes[METRICS].mean().where(minutes[METRICS].count() >= minutes["missing"].count() / 2)
            assert now.average.tolist() == pytest.approx(average.tolist(), nan_ok=True)
            answers += now.places["share"].notna().any()
    assert answers >= 8 and play.learn(4, 9, places=False).places is None


# ---------------------------------------------------------------- mix

def test_the_second_half_begins_with_the_first_one():
    first = a_normal(600, 40)
    nothing_yet = learn(a_table([(100, None)]), players(0), known=first)
    normal = mix(first, nothing_yet)
    assert normal.seconds == REMEMBERED                              # ten minutes count like four
    assert normal.average.tolist() == [40] * len(METRICS)
    pd.testing.assert_frame_equal(normal.places, first.places)


def test_its_own_play_takes_over_little_by_little():
    first = a_normal(600, 40)
    after = {seconds: mix(first, a_normal(seconds, 50)) for seconds in (80, 240, 720)}
    assert [normal.average["width"] for normal in after.values()] == pytest.approx([42.5, 45, 47.5])
    assert [normal.seconds for normal in after.values()] == [320, 480, 960]


def test_what_was_not_in_view_is_mixed_as_well():
    first, own = a_normal(600, 40), a_normal(240, 50)
    first.unseen, own.unseen = 200, 60                               # 75% and 80% in view
    normal = mix(first, own)
    assert (normal.seconds, normal.unseen) == (480, pytest.approx(80 + 60))  # ten minutes count like four, unseen or not
    anew = mix(first, own, changed=["width"])
    assert (anew.seconds, anew.unseen) == (240, 60)


def test_a_short_first_half_counts_for_less():
    normal = mix(a_normal(60, 40), a_normal(60, 50))                 # one minute against one minute
    assert (normal.average["width"], normal.seconds) == (45, 120)


@pytest.mark.filterwarnings("error")
def test_a_team_that_never_had_the_ball_before():
    never, own = learn(a_table([(600, None)]), players(0)), a_normal(100, 50)
    normal = mix(never, own)
    assert (normal.average["width"], normal.seconds) == (50, 100)
    assert normal.places["player_id"].tolist() == NAMES
    still_nothing = mix(never, never)
    assert still_nothing.seconds == 0 and still_nothing.average.isna().all()
    assert normal_over_time(a_table([(600, None)], [(600, None)]), 5).isna().all(axis=None)


def test_one_metric_can_be_missing():
    # The goalkeeper was not in view in one of the halves: then the other one has to do.
    table = a_table([(600, 40)], [(240, 50), (300, None)])
    table.loc[table["period"] == 1, "gk_depth"] = np.nan
    table.loc[table["period"] == 2, "line_height"] = np.nan
    first, own = (learn(half) for _, half in table.groupby("period"))
    metrics = ["gk_depth", "line_height", "width"]
    assert mix(first, own).average[metrics].tolist() == [50, 40, 45]
    assert at(table, 2, 9)[metrics].tolist() == [50, 40, 45]


def test_places_are_mixed_and_names_are_new():
    wide = SPOTS.copy()
    wide[2], wide[3] = (-11, 23), (-10, -23)                         # both 8 m further out
    first = a_normal(600, 40)
    own = learn(a_table([(80, 50)]), players(80, wide, swapped("h3", "h7")), known=first)
    places = mix(first, own).places
    assert places.loc[[3, 4], "left"].tolist() == [17, -17]          # 80 s against 240: a quarter of the way
    assert places.loc[[1, 5], ["ahead", "left"]].to_numpy().tolist() == [[-13, 5], [-1, 5]]
    assert places.loc[[3, 7], "player_id"].tolist() == ["h7", "h3"]  # a new name is no matter of luck
    assert first.places.loc[3, "left"] == own.places.loc[3, "left"] - 8 == 15  # the two halves themselves stay


def test_what_has_changed_is_not_mixed():
    wide = SPOTS + np.array([(0, 0)] * 2 + [(0, 8), (0, -8)] + [(0, 0)] * 6)
    first, own = a_normal(600, 40), learn(a_table([(240, 50)]), players(240, wide))
    normal = mix(first, own, changed=["places", "width"])
    assert normal.average[["width", "depth"]].tolist() == [50, 45]   # the depth is still half of each
    assert normal.places[["ahead", "left"]].to_numpy().tolist() == wide.tolist()
    assert normal.seconds == 240                                     # and all of it is as uncertain as the new part
    assert set(normal.changed) == {"places", "width"}
    assert mix(first, own).places.loc[3, "left"] == 19 and mix(first, own).changed == ()


def test_too_few_seconds_say_nothing_about_places():
    first = a_normal(600, 40)
    own = learn(a_table([(ENOUGH - 1, 50)]), players(ENOUGH - 1, names=swapped("h3", "h7")), known=first)
    normal = mix(first, own)
    pd.testing.assert_frame_equal(normal.places, first.places)
    assert normal.average["width"] > 40                              # the metrics already move
    enough = learn(a_table([(ENOUGH, 50)]), players(ENOUGH), known=first)
    assert enough.places["player_id"].tolist() == NAMES


def test_after_a_red_card_the_team_has_nine_places():
    first = a_normal(600, 40)
    own = learn(a_table([(240, 50)]), players(240, SPOTS[1:], NAMES[1:]), known=first)  # the deepest one is sent off
    normal = mix(first, own)
    assert normal.places["player_id"].tolist() == NAMES[1:]
    assert normal.places[["ahead", "left"]].to_numpy().tolist() == SPOTS[1:].tolist()   # place 1 is another one now
    assert normal.average["width"] == 45


# ---------------------------------------------------------------- the normal of a half that goes on

DROPPED = SPOTS + np.array([(0, 0)] * 4 + [(-8, 0)] * 4 + [(0, 0)] * 2)  # the midfield 8 m nearer to the back line


def test_a_half_knows_more_and_more():
    first, (table, rows) = a_normal(600, 40), a_team([(80, 40.1), (2000, 40.2)])
    after = {until: normal_of_half(Play(table, rows), first, "without", until) for until in (0, 80 / 60, 10, START)}
    assert [normal.seconds for normal in after.values()] == [240, 320, 840, 1140]
    own = (80 * 40.1 + 820 * 40.2) / 900
    assert [normal.average["width"] for normal in after.values()] == pytest.approx(
        [40, (80 * 40.1 + 240 * 40) / 320, (80 * 40.1 + 520 * 40.2 + 240 * 40) / 840, (900 * own + 240 * 40) / 1140])
    alone = normal_of_half(Play(table, rows), None, "without")
    assert (alone.seconds, alone.average["width"]) == (900, pytest.approx(own))


def test_a_change_at_half_time_is_not_mixed():
    first, (table, rows) = a_normal(600, 40), a_team([(1200, 40, DROPPED)])
    early, later = (normal_of_half(Play(table, rows), first, "without", until) for until in (START - 1, START))
    assert early.changed == () and later.changed == ("places",)      # only then does the half know itself
    assert early.places.loc[5, "ahead"] == pytest.approx(-1 - 8 * 840 / 1080)
    assert later.places.loc[5, "ahead"] == -9
    assert (early.seconds, later.seconds) == (840 + 240, 900)
    # A live match at 14:00 does not know yet either.
    table, rows = a_team([(840, 40, DROPPED)])
    assert normal_of_half(Play(table, rows), first, "without").changed == ()
    # Two meters are no change: teams stray that much.
    table, rows = a_team([(1200, 40, SPOTS + (DROPPED - SPOTS) / 4)])
    assert normal_of_half(Play(table, rows), first, "without").changed == ()


def test_what_is_known_sooner_is_not_mixed_from_then_on():
    # After 6 minutes it is known that the team stands in another way (half_time.py). The metrics are mixed as ever.
    first, (table, rows) = a_normal(600, 40), a_team([(1200, 45, DROPPED)])
    normal = normal_of_half(Play(table, rows), first, "without", 6, ("places",))
    assert normal.changed == ("places",) and normal.seconds == 360
    assert normal.places.loc[5, "ahead"] == -9
    assert normal.average["width"] == pytest.approx((360 * 45 + 240 * 40) / 600)
    # Places need 30 s of play. Before that nobody knows them, and the old ones are not told either.
    assert normal_of_half(Play(table, rows), first, "without", 0.4, ("places",)).places["share"].isna().all()
    # In the end the half asks once more what has changed, but what was known already stays known.
    table, rows = a_team([(1200, 40, SPOTS + (DROPPED - SPOTS) / 4)])
    assert normal_of_half(Play(table, rows), first, "without", START, ("places",)).changed == ("places",)


def test_a_whole_match_with_a_change_at_half_time():
    # The midfield drops, and the metrics by 0.8 m: that is much for the pressure and nothing for the others.
    table, rows = a_team([(1200, 40)], [(1200, 39.2, DROPPED)])
    counts, remembered = match_normals({"home": {"with": table}}, {("home", "with"): rows})
    second = counts["home", "with", 2]
    assert set(second.changed) == {"places", "ball_distance"}
    assert second.average["ball_distance"] == pytest.approx(39.2)
    assert second.average["width"] == pytest.approx((900 * 39.2 + 240 * 40) / 1140)
    assert remembered["home", "with", 2].changed == () and remembered["home", "with", 2].seconds == 1200
    # 2 m would not be enough for the places. But when both phases together have said so, it counts.
    table, rows = a_team([(1200, 40)], [(1200, 40, SPOTS + (DROPPED - SPOTS) / 4)])
    for known, changed in (((), ()), ({"home": 6}, ("places",)), ({"away": 6}, ())):
        counts, _ = match_normals({"home": {"with": table}}, {("home", "with"): rows}, known)
        assert (counts["home", "with", 1].changed, counts["home", "with", 2].changed) == ((), changed)


# ---------------------------------------------------------------- the normal at every moment

def at(table, period, minute):
    """The normal at one moment, for an average of the last 5 minutes."""
    now = normal_over_time(table, 5)
    return now[(table["period"] == period) & np.isclose(table["timestamp"], 60 * minute)].iloc[0]


def test_the_judged_minutes_are_no_part_of_the_normal():
    table = a_table([(600, 40), (1200, 50)])                         # a jump at 10:00
    assert at(table, 1, 15)["width"] == 40                           # the last 5 minutes are all after the jump
    assert at(table, 1, 15)["seconds"] == 600
    assert at(table, 1, 17.5)["width"] == pytest.approx((600 * 40 + 150 * 50) / 750)


def test_after_the_start_it_stays_as_it_is():
    table = a_table([(2700, lambda second: second / 60)])            # a slow drift: 1 m per minute
    for minute in (START + 5, 30, 45):
        assert at(table, 1, minute)["width"] == pytest.approx(START / 2, abs=0.01)
        assert at(table, 1, minute)["seconds"] == 60 * START


def test_no_answer_before_there_is_enough_play():
    now = normal_over_time(a_table([(400, None), (300, 40), (600, None)]), 5)
    known = now["width"].first_valid_index() / FPS
    assert known == 400 + ENOUGH + 5 * 60                            # 30 s of play, and they are 5 minutes old
    assert now["seconds"].isna().sum() == known * FPS - 1


def test_the_second_half_remembers_the_first_one():
    table = a_table([(600, 40), (600, None)], [(1800, 50)])
    assert at(table, 2, 1)["width"] == 40 and at(table, 2, 1)["seconds"] == REMEMBERED
    assert at(table, 2, 9)["width"] == 45                            # four minutes of its own by now
    assert at(table, 2, 25)["width"] == pytest.approx((240 * 40 + 900 * 50) / 1140)


def test_a_live_match_knows_the_same():
    rng = np.random.default_rng(4)
    table = a_table([(1500, lambda second: rng.normal(40, 5))], [(1500, lambda second: rng.normal(45, 5))])
    table.loc[rng.random(len(table)) < 0.4, ["n_players", "missing", *METRICS]] = np.nan
    everything = normal_over_time(table, 5)
    for frames in (3000, 7600, 9000, 14000):
        pd.testing.assert_frame_equal(normal_over_time(table.iloc[:frames], 5), everything.iloc[:frames])


@pytest.mark.parametrize("fps, minutes", [(5, 5), (6, 3), (5, 1)])
def test_against_a_slow_second_calculation(fps, minutes):
    rng = np.random.default_rng(fps + minutes)
    table = a_table([(1300, lambda second: rng.normal(40, 5))], [(1300, lambda second: rng.normal(45, 5))], fps=fps)
    away = (rng.random(len(table)) < 0.3) | (np.sin(table["timestamp"] / 30) > 0.3)
    table.loc[away, ["n_players", "missing", *METRICS]] = np.nan
    table.loc[rng.random(len(table)) < 0.1, "width"] = np.nan        # one metric has more holes than the others
    now = normal_over_time(table, minutes)
    for frame in rng.choice(table.index, 60, replace=False):
        period, clock = table.loc[frame, ["period", "timestamp"]]
        half = table[table["period"] == period]
        own = half[half["timestamp"] <= min(clock - 60 * minutes, 60 * START) + 1e-6]
        seconds, width = own["n_players"].count() / fps, own["width"].mean()
        if period == 2:
            first = table[table["period"] == 1]
            counts = min(first["n_players"].count() / fps, REMEMBERED)
            width = (seconds * np.nan_to_num(width) + counts * first["width"].mean()) / (seconds + counts)
            seconds += counts
        if seconds < ENOUGH:
            assert now.loc[frame].isna().all()
        else:
            assert now.loc[frame, ["width", "seconds"]].tolist() == pytest.approx([width, seconds])


def test_a_whole_match_in_one_go():
    table = a_table([(300, 40), (900, 46)], [(300, 40.5), (900, 46.2)])
    turned = SPOTS + np.array([(2, 0), (-1, 0)] + [(0, 0)] * 8)          # places 1 and 2 change their order
    seen = {("home", "with"): pd.concat([players(1200), players(1200, turned, swapped("h3", "h7"), period=2)])}
    counts, remembered = match_normals({"home": {"with": table}}, seen)
    first, whole = (300 * 40 + 600 * 46) / 900, (300 * 40 + 900 * 46) / 1200
    assert counts["home", "with", 1].average["width"] == pytest.approx(first)
    assert remembered["home", "with", 1].average["width"] == pytest.approx(whole)
    second = (300 * 40.5 + 600 * 46.2 + 240 * whole) / 1140              # 15 minutes of its own, 4 remembered
    assert counts["home", "with", 2].average["width"] == pytest.approx(second)
    assert counts["home", "with", 2].changed == ()                       # 0.2 m less than before is no change
    assert counts["home", "with", 2].places["player_id"].tolist() == swapped("h3", "h7")
    assert remembered["home", "with", 2].places["ahead"].tolist() == turned[:, 0].tolist()
    assert at(table, 1, 20)["width"] == pytest.approx(first) and at(table, 2, 20)["width"] == pytest.approx(second)


# ---------------------------------------------------------------- how far is far?

def test_the_more_play_the_nearer_an_average_is():
    one = usual_distance("with", 60, np.inf)                         # one minute, against a normal known for sure
    assert one.to_dict() == pytest.approx(MINUTE_NOISE["with"])
    assert usual_distance("with", 240, np.inf).to_dict() == pytest.approx((one / 2).to_dict())
    assert usual_distance("with", 120, 120).to_dict() == pytest.approx(one.to_dict())  # both are only half known


def test_how_far_the_last_minutes_may_be():
    # A team has the ball for a fifth of the time. So behind an average of five minutes there is one minute of play.
    table, normal = a_table([(120, 40), (480, None)]), a_normal(240, 40)
    assert normal_range(normal, "with", table, 5).to_dict() == pytest.approx(
        (2 * usual_distance("with", 60, 240)).to_dict())


def test_one_distance_for_every_moment():
    table = a_table([(300, None), (60, 40), (300, None)])
    seconds = window_seconds(table, 5)
    distances = usual_distance("without", seconds, pd.Series(240.0, index=table.index))
    assert distances.index.equals(table.index) and distances.columns.tolist() == METRICS
    frame = 360 * FPS                                                # the whole minute is in the window
    assert distances.loc[frame].to_dict() == pytest.approx(usual_distance("without", 60, 240).to_dict())


def test_every_spell_is_one_throw_of_the_dice():
    # Two spells of a minute at 0 and 2: both are 1 m from the average, one minute each.
    noise = minute_noise(a_table([(60, 0), (10, None), (60, 2)]))
    assert noise["width"] == pytest.approx(np.sqrt((1 + 1) / 2 * 2 / 1))
    # The same minutes cut into four spells: now they are four throws, and their average is surer.
    parts = [(30, 0), (10, None), (30, 0), (10, None), (30, 2), (10, None), (30, 2)]
    assert minute_noise(a_table(parts))["width"] == pytest.approx(np.sqrt(4 * (30 * 1) ** 2 / 120 / 60 * 4 / 3))


def test_the_noise_says_how_far_averages_are_apart():
    # 4000 spells of 10 s, each at a height of its own. Six of them fill a minute: its average is 6 / sqrt(6) off.
    rng = np.random.default_rng(1)
    height = rng.normal(40, 6, 4000)
    table = a_table([part for value in height for part in ((10, value), (1, None))], fps=1)
    noise = minute_noise(table)["width"]
    assert noise == pytest.approx(6 / np.sqrt(6), rel=0.03)
    minutes = height[:3996].reshape(-1, 6).mean(axis=1)
    assert np.sqrt(((minutes - 40) ** 2).mean()) == pytest.approx(noise, rel=0.05)


# ---------------------------------------------------------------- compare: 1 is the edge

def test_the_places_stray_less_with_more_play_but_never_not_at_all():
    assert usual_stray([1, 4, 5, 10], "with", 60, np.inf) == pytest.approx(np.hypot([3.5, 3.5, 4.0, 4.0], 1.5))
    assert usual_stray([1, 4, 5, 10], "without", 240, np.inf) == pytest.approx(np.hypot([.95, .95, 1.5, 1.5], 1.5))
    assert usual_stray([1, 10], "with", np.inf, np.inf).tolist() == [PLACE_FLOOR, PLACE_FLOOR]


def test_the_edge_of_a_metric():
    # Two minutes against two minutes are as uncertain as one minute against a normal known for sure.
    noise = MINUTE_NOISE["with"]
    normal, now = a_normal(120, 40), a_normal(120, 40 - 0.5 * LIMIT * noise["width"])
    distance = compare(now, normal, "with")
    assert distance["width"] == pytest.approx(-0.5)                  # a minus: less than normal
    assert distance["ball_distance"] == pytest.approx(-0.5 * noise["width"] / noise["ball_distance"])
    assert distance["places"] == 0 and distance.index.tolist() == [*METRICS, "places"]
    assert compare(a_normal(480, now.average["width"]), a_normal(480, 40), "with")["width"] == pytest.approx(-1)


def test_the_edge_of_the_places():
    normal, spots = a_normal(120, 40), SPOTS.copy()
    back, others = usual_stray([1, 10], "without", 120, 120)
    spots[:4, 1] += PLACE_LIMIT * back                               # the back four and the others at their own edge
    spots[4:, 1] += PLACE_LIMIT * others
    now = learn(a_table([(120, 40)]), players(120, spots), known=normal)
    assert compare(now, normal, "without")["places"] == pytest.approx(1)
    assert places_apart(now, normal).tolist() == pytest.approx([4.60] * 4 + [6.37] * 6, abs=0.005)
    now = learn(a_table([(120, 40)]), players(120, SPOTS + (spots - SPOTS) / 2), known=normal)
    assert compare(now, normal, "without")["places"] == pytest.approx(0.5)


def test_no_answer_for_the_places():
    normal, nine = a_normal(240, 40), learn(a_table([(240, 50)]), players(240, SPOTS[1:], NAMES[1:]))
    too_short = learn(a_table([(60, 50)]), players(ENOUGH - 1), known=normal)
    for now in (nine, too_short, learn(a_table([(240, 50)]))):       # a red card, too little play, nobody asked
        distance = compare(now, normal, "with")
        assert np.isnan(distance["places"]) and distance["width"] > 0
        assert places_apart(now, normal).empty
    assert compare(nine, learn(a_table([(240, 50)]), players(240, SPOTS[1:], NAMES[1:])), "with")["places"] == 0


@pytest.mark.filterwarnings("error")
def test_nothing_to_compare_with():
    never = learn(a_table([(600, None)]), players(0))
    assert compare(a_normal(60, 40), never, "with").isna().all() and compare(never, never, "with").isna().all()


def seen_less(seconds, value, share, column="missing"):
    """A Normal of play in which somebody was out of view for this share of the time."""
    return learn(out_of_view(a_table([(seconds, value)]), share=share, column=column), players(max(seconds, ENOUGH)))


def test_in_how_much_of_the_play_everybody_is_in_view():
    own, others = seen_less(600, 40, 0.4), seen_less(600, 40, 0.4, "opponents_missing")
    assert own.seen == 1 and own.average["width"] == 40              # with one player missing nothing is left out
    assert own.whole.drop("gk_depth").eq(0.6).all() and own.whole["gk_depth"] == 1
    assert others.whole["line_opp_gap"] == 0.6 and others.whole.drop("line_opp_gap").eq(1).all()
    table = a_table([(600, 40)])
    table.loc[table.index[:750], "gk_depth"] = np.nan                # the camera does not show him at first
    assert learn(table).whole[["gk_depth", "width"]].tolist() == [0.75, 1]


def test_only_the_same_view_can_be_compared():
    # 0.65 of the play is about as much as all of it, 0.55 is not (confidence.SAME_VIEW).
    normal = a_normal(600, 40)
    for share, same in ((0.35, True), (0.45, False)):
        for now, before in ((seen_less(300, 43, share), normal), (normal, seen_less(300, 43, share))):
            assert same_view(now, before).drop("gk_depth").eq(same).all() and same_view(now, before)["gk_depth"]
            distance = compare(now, before, "with")
            assert distance.drop("gk_depth").notna().eq(same).all() and np.isfinite(distance["gk_depth"])
            assert np.isnan(how_far_places(now, before, "with")) != same
    gap_only = compare(seen_less(300, 43, 1, "opponents_missing"), normal, "with")
    assert np.isnan(gap_only["line_opp_gap"]) and gap_only.drop("line_opp_gap").notna().all()
    # Two that are both seen like that are alike. And what nobody knows is no reason to be silent.
    assert compare(seen_less(300, 43, 1), seen_less(600, 40, 1), "with").notna().all()
    assert compare(seen_less(300, 43, 1), replace(normal, whole=None), "with").notna().all()


def test_a_half_does_not_remember_what_was_seen_in_another_way():
    # After half-time the camera shows less, and the team seems to be 2 m wider. For START minutes the first half counts,
    # too, and then the second one stands for itself.
    table, rows = a_team([(1200, 42)])
    table, first = out_of_view(table), a_normal(600, 40)
    early, later = (normal_of_half(Play(table, rows), first, "with", until) for until in (START - 1, START))
    assert early.average["width"] == pytest.approx((840 * 42 + 240 * 40) / 1080) and early.changed == ()
    assert early.whole["width"] == pytest.approx(240 / 1080) and early.whole["gk_depth"] == 1
    assert later.average["width"] == 42 and later.whole["width"] == 0 and later.seconds == 900
    assert "gk_depth" not in later.changed and later.average["gk_depth"] == pytest.approx((900 * 42 + 240 * 40) / 1140)
    # With the same view as in the first half it is remembered.
    first = seen_less(600, 40, 1)
    assert normal_of_half(Play(table, rows), first, "with").average["width"] == pytest.approx((900 * 42 + 240 * 40) / 1140)


# ---------------------------------------------------------------- the file

def test_what_is_saved_comes_back(tmp_path):
    path = tmp_path / "profiles" / "match.json"                      # the folder is made on the way
    normal, never = a_normal(100, 41.23456), learn(a_table([(100, None)]), players(0))
    normal.unseen = 25
    names = {"home": "Fortuna Düsseldorf", "away": "1. FC Nürnberg"}
    save_normals(path, "a match", {("home", "with", 1): normal, ("away", "without", 2): never}, names)
    clubs, back = load_normals(path)
    assert clubs == names and "Düsseldorf" in path.read_text(encoding="utf-8")   # also a person can read it
    assert list(back) == [("home", "with", 1), ("away", "without", 2)]
    assert (back["home", "with", 1].seconds, back["home", "with", 1].seen) == (100, 0.8)
    pd.testing.assert_series_equal(back["home", "with", 1].average, normal.average.round(3), check_names=False)
    pd.testing.assert_frame_equal(back["home", "with", 1].places, normal.places, check_dtype=False)
    assert back["away", "without", 2].average.isna().all() and back["away", "without", 2].places.empty
    # A half that begins with the file begins like one that begins with the match.
    own = a_normal(80, 50)
    from_the_file = mix(back["home", "with", 1], own).average["width"]
    assert from_the_file == pytest.approx(mix(normal, own).average["width"], abs=0.001)
    assert mix(back["away", "without", 2], own).average["width"] == 50


def test_the_file_is_plain_json(tmp_path):
    path = tmp_path / "match.json"
    too_short = learn(a_table([(10, None)]), players(10))            # no metrics, and places without an answer
    save_normals(path, "a match", {("home", "with", np.int64(1)): too_short})

    def no_nan(word):
        raise ValueError(f"{word} is not allowed in JSON")
    saved = json.loads(path.read_text(encoding="utf-8"), parse_constant=no_nan)
    assert saved["match"] == "a match" and saved["normals"][0]["period"] == 1
    assert set(saved["normals"][0]["average"].values()) == {None}
    clubs, normals = load_normals(path)
    assert clubs == {} and normals["home", "with", 1].places["share"].isna().all()


def test_a_file_of_another_version_is_refused(tmp_path):
    path = tmp_path / "match.json"
    path.write_text(json.dumps({"version": 0, "normals": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="format 0"):
        load_normals(path)


def test_a_normal_without_places_can_be_mixed():
    metrics_only = Normal(600, a_normal(60, 40).average)
    normal = mix(metrics_only, learn(a_table([(240, 50)])))
    assert normal.average["width"] == 45 and normal.places is None
    assert mix(metrics_only, a_normal(240, 50)).places["player_id"].tolist() == NAMES
