"""What is normal: on small hand-made halves whose averages can be worked out on paper.

In every table all metrics have the same value, so one of them ("width") stands for all. Five frames per second.
"""
import json

import numpy as np
import pandas as pd
import pytest

from prometheus.normal_profile import (METRICS, MINUTE_NOISE, REMEMBERED, START, Normal, learn, load_normals,
                                       match_normals, minute_noise, mix, normal_over_time, save_normals, usual_distance)
from prometheus.places import ENOUGH
from prometheus.time_windows import window_seconds

FPS = 5
SPOTS = np.array([(-13, 5), (-12, -5), (-11, 15), (-10, -15), (-1, 5), (0, -5), (1, 15), (2, -15), (21, 8), (23, -8)],
                 dtype=float)
NAMES = [f"h{number}" for number in range(1, 11)]


def a_table(*halves, fps=FPS):
    """The metric table of one phase. Each half is a list of (seconds, value): so long all metrics have this value.

    None instead of a value: the other phase, or the game is stopped. A function: the value at every second.
    """
    rows = []
    for period, parts in enumerate(halves, start=1):
        frame = 0
        for seconds, value in parts:
            for _ in range(round(seconds * fps)):
                frame += 1
                now = value(frame / fps) if callable(value) else value
                rows.append((period, frame / fps, np.nan if now is None else 10, np.nan if now is None else now))
    table = pd.DataFrame(rows, columns=["period", "timestamp", "n_players", "value"], dtype=float,
                         index=range(1, len(rows) + 1))
    return table[["period", "timestamp", "n_players"]].assign(**{metric: table["value"] for metric in METRICS})


def players(seconds, spots=SPOTS, names=NAMES, period=1, begin=0):
    """The rows of looks() for a team that does not move: player number i of the names stands on spot i."""
    return pd.DataFrame([(period, 100_000 * period + begin + second, begin + second, name, *spot, *spot)
                         for second in range(1, seconds + 1) for name, spot in zip(names, spots)],
                        columns=["period", "frame", "timestamp", "player_id", "x", "y", "ahead", "left"])


def a_normal(seconds, value, spots=SPOTS, names=NAMES):
    """A Normal with this value in all metrics, and with ten places."""
    return learn(a_table([(seconds, value)]), players(max(seconds, ENOUGH), spots, names))


def swapped(a, b):
    """The names after two players have changed places."""
    return [{a: b, b: a}.get(name, name) for name in NAMES]


# ---------------------------------------------------------------- learn

def test_the_normal_is_the_average_of_the_play():
    normal = learn(a_table([(60, 40), (100, None), (30, 43)]))      # 100 s in between do not count
    assert normal.seconds == 90
    assert normal.average["width"] == pytest.approx((60 * 40 + 30 * 43) / 90)
    assert normal.average.index.tolist() == METRICS
    assert normal.places is None                                     # nobody asked for them


def test_the_normal_places_and_who_stands_there():
    rows = pd.concat([players(60), players(30, names=swapped("h3", "h4"), begin=60)])
    places = learn(a_table([(90, 40)]), rows).places
    assert places[["ahead", "left"]].to_numpy().tolist() == SPOTS.tolist()
    assert places["player_id"].tolist() == NAMES
    assert places["share"].tolist() == pytest.approx([1, 1, 2 / 3, 2 / 3] + [1] * 6)


def test_known_places_keep_their_numbers():
    # The two deepest places change their order: the numbers follow the places, not the order.
    turned = SPOTS + np.array([(2, 0), (-1, 0)] + [(0, 0)] * 8)
    first = a_normal(60, 40)
    second = learn(a_table([(60, 40)]), players(60, turned, swapped("h1", "h9")), known=first)
    assert second.places[["ahead", "left"]].to_numpy().tolist() == turned.tolist()
    assert second.places.loc[[1, 9], "player_id"].tolist() == ["h9", "h1"]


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


def test_too_few_seconds_say_nothing_about_places():
    first = a_normal(600, 40)
    own = learn(a_table([(ENOUGH - 1, 50)]), players(ENOUGH - 1, names=swapped("h3", "h7")), known=first)
    normal = mix(first, own)
    pd.testing.assert_frame_equal(normal.places, first.places)
    assert normal.average["width"] > 40                              # the metrics already move


def test_after_a_red_card_the_team_has_nine_places():
    first = a_normal(600, 40)
    own = learn(a_table([(240, 50)]), players(240, SPOTS[1:], NAMES[1:]), known=first)  # the deepest one is sent off
    normal = mix(first, own)
    assert normal.places["player_id"].tolist() == NAMES[1:]
    assert normal.places[["ahead", "left"]].to_numpy().tolist() == SPOTS[1:].tolist()   # place 1 is another one now
    assert normal.average["width"] == 45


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
    table.loc[rng.random(len(table)) < 0.4, ["n_players", *METRICS]] = np.nan
    everything = normal_over_time(table, 5)
    for frames in (3000, 7600, 9000, 14000):
        pd.testing.assert_frame_equal(normal_over_time(table.iloc[:frames], 5), everything.iloc[:frames])


@pytest.mark.parametrize("fps, minutes", [(5, 5), (6, 3), (5, 1)])
def test_against_a_slow_second_calculation(fps, minutes):
    rng = np.random.default_rng(fps + minutes)
    table = a_table([(1300, lambda second: rng.normal(40, 5))], [(1300, lambda second: rng.normal(45, 5))], fps=fps)
    away = (rng.random(len(table)) < 0.3) | (np.sin(table["timestamp"] / 30) > 0.3)
    table.loc[away, ["n_players", *METRICS]] = np.nan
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
    table = a_table([(300, 40), (900, 46)], [(300, 50), (900, 60)])
    turned = SPOTS + np.array([(2, 0), (-1, 0)] + [(0, 0)] * 8)          # places 1 and 2 change their order
    seen = {("home", "with"): pd.concat([players(1200), players(1200, turned, swapped("h3", "h7"), period=2)])}
    counts, remembered = match_normals({"home": {"with": table}}, seen)
    first, whole = (300 * 40 + 600 * 46) / 900, (300 * 40 + 900 * 46) / 1200
    assert counts["home", "with", 1].average["width"] == pytest.approx(first)
    assert remembered["home", "with", 1].average["width"] == pytest.approx(whole)
    second = (900 * (300 * 50 + 600 * 60) / 900 + 240 * whole) / 1140   # 15 minutes of its own, 4 remembered
    assert counts["home", "with", 2].average["width"] == pytest.approx(second)
    assert counts["home", "with", 2].places["player_id"].tolist() == swapped("h3", "h7")
    assert remembered["home", "with", 2].places["ahead"].tolist() == turned[:, 0].tolist()
    assert at(table, 1, 20)["width"] == pytest.approx(first) and at(table, 2, 20)["width"] == pytest.approx(second)


# ---------------------------------------------------------------- how far is far?

def test_the_more_play_the_nearer_an_average_is():
    one = usual_distance("with", 60, np.inf)                         # one minute, against a normal known for sure
    assert one.to_dict() == pytest.approx(MINUTE_NOISE["with"])
    assert usual_distance("with", 240, np.inf).to_dict() == pytest.approx((one / 2).to_dict())
    assert usual_distance("with", 120, 120).to_dict() == pytest.approx(one.to_dict())  # both are only half known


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


# ---------------------------------------------------------------- the file

def test_what_is_saved_comes_back(tmp_path):
    path = tmp_path / "profiles" / "match.json"                      # the folder is made on the way
    normal, never = a_normal(100, 41.23456), learn(a_table([(100, None)]), players(0))
    save_normals(path, "a match", {("home", "with", 1): normal, ("away", "without", 2): never})
    back = load_normals(path)
    assert list(back) == [("home", "with", 1), ("away", "without", 2)]
    assert back["home", "with", 1].seconds == 100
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
    assert load_normals(path)["home", "with", 1].places["share"].isna().all()


def test_a_file_of_another_version_is_refused(tmp_path):
    path = tmp_path / "match.json"
    path.write_text(json.dumps({"version": 0, "normals": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="format 0"):
        load_normals(path)


def test_a_normal_without_places_can_be_mixed():
    normal = mix(Normal(600, a_normal(60, 40).average), learn(a_table([(240, 50)])))
    assert normal.average["width"] == 45 and normal.places is None
