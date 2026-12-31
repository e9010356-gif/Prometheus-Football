"""When does a team change, and what? Small halves of 40 minutes whose answers can be worked out on paper.

In every minute the team has the ball for 30 s, and is without it for the other 30 s. So a step after 20 of 40 minutes
has 10 minutes of play before and after it in each phase: it brings 5 d² for each of them, d in own distances.
"""
import numpy as np
import pandas as pd
import pytest

from hand_made import NAMES, SPOTS, a_table, out_of_view, players, swapped
from prometheus.changes import (AROUND, BETWEEN, ENOUGH, EVENT_PRICE, FAR, HALF_TIME_PRICE, NEAR, PLAYER_NOISE,
                                PLAYER_PRICE, PLAYER_TABLE, PRICE, TABLE, TEAMMATE_PRICE, both_levels, in_front_of,
                                moves_in_half, own_distances, own_strays, per_minute, place_steps, player_moves,
                                player_series, remembered, same_picture, since_last_change, team_changes, usual_view,
                                view_around)
from prometheus.confidence import SAME_VIEW
from prometheus.lasting import PHASES
from prometheus.normal_profile import METRICS, MINUTE_NOISE, REMEMBERED
from prometheus.steps import SHORTEST, Change, find_steps


def a_half(steps, minutes=40, period=1):
    """The tables of one team with and without the ball. All metrics are 0, but for these:

    steps: {(phase, metric): (minute of the step, usual distances)}, or a list of them, or a function: the usual
           distances at every minute
    """
    split = {}
    for phase in PHASES:
        turns = [(30, 0), (30, None)] if phase == "with" else [(30, None), (30, 0)]
        table = a_table(turns * minutes)
        for (where, metric), several in steps.items():
            if where != phase:
                continue
            if callable(several):
                table[metric] += several(table["timestamp"].to_numpy() / 60) * MINUTE_NOISE[phase][metric]
                continue
            for minute, size in several if isinstance(several, list) else [several]:
                late = table["timestamp"] > 60 * minute
                table.loc[late, metric] += size * MINUTE_NOISE[phase][metric]
        split[phase] = table.assign(period=period)
    return split


def both(metric, minute, size):
    return {(phase, metric): (minute, size) for phase in PHASES}


# ---------------------------------------------------------------- one value per minute

def test_one_row_per_minute():
    table = a_table([(30, 10), (30, 20), (45, None), (15, 7), (60, None), (30, 5)])
    values, play, view = per_minute(table)
    assert values.shape == play.shape == view.shape[:2] == (4, len(METRICS))
    assert play[:, 0].tolist() == [1, 0.25, 0, 0.5]                   # the last minute has only just begun
    assert values[[0, 1, 3], 0].tolist() == [15, 7, 5] and np.isnan(values[2]).all()
    assert (view == play[:, :, None]).all()                           # everybody is in view all the time


def test_how_much_is_in_view_in_every_minute():
    # In the second minute one player is out of view for 12 of 60 s. That is no reason to leave out the metrics.
    table = out_of_view(a_table([(120, 10), (60, None), (30, 10)]), 1, 2, share=0.2)
    width, gap, keeper = (METRICS.index(metric) for metric in ("width", BETWEEN, "gk_depth"))
    values, play, view = per_minute(table)
    assert play[:, width].tolist() == [1, 1, 0, 0.5] and view[:, width].tolist() == [[1, 1], [0.8, 1], [0, 0], [0.5, 0.5]]
    assert (view[:, gap] == view[:, width]).all() and view[1, keeper].tolist() == [1, 1]     # he was there
    # A player of the other team only matters for the gap between the teams, and the goalkeeper only for himself.
    table = out_of_view(a_table([(60, 10)]), share=0.5, column="opponents_missing")
    table.loc[table.index[:75], "gk_depth"] = np.nan
    values, play, view = per_minute(table)
    assert [view[0, metric].tolist() for metric in (width, gap, keeper)] == [[1, 1], [0.5, 1], [0.75, 1]]
    assert play[0, keeper] == 0.75 and values[0, keeper] == 10


def test_how_far_a_series_strays_itself():
    # 41 minutes make 40 pairs, and the table counts for 40 more. Nothing moves: half of it is left.
    assert TABLE == 40
    one = np.ones((41, 1))
    assert own_distances(100 * one, one)[:, 0] == pytest.approx(np.full(41, 100 * np.sqrt(2)))
    # Up and down by 1: every pair differs by 2, and that is 2² / (1 + 1) = 2.  (40 · 2 + 40) / 80 = 1.5
    up_and_down = np.where(np.arange(41) % 2, 1.0, -1.0)[:, None]
    assert abs(own_distances(up_and_down, one)) == pytest.approx(np.full((41, 1), 1 / np.sqrt(1.5)))
    # A step is only one pair of them: 6² / 2 = 18 in 80. The team does not seem to stray because it has changed.
    step = np.repeat([0.0, 6.0], [21, 20])[:, None]
    strays = np.sqrt((18 + 40) / 80)
    assert own_strays(step, one).tolist() == pytest.approx([strays])
    assert own_strays(step, 0 * one).tolist() == [1]                              # nothing known: as the tables say
    assert own_distances(step, one)[0, 0] == 0 and own_distances(step, one)[-1, 0] == pytest.approx(FAR)
    assert own_distances(step / 3, one)[-1, 0] == pytest.approx(2 / np.sqrt((2 + 40) / 80)) and strays < 1


def test_a_wild_minute_is_pulled_in():
    values, play = np.zeros((41, 2)), np.ones((41, 2))
    values[20], play[20] = [50, -50], [1, 0.25]
    result = own_distances(values, play)
    assert FAR == 3 and result[20].tolist() == pytest.approx([3, -6])         # with less play it may stray farther
    assert (np.delete(result, 20, axis=0) == 0).all()
    play[20] = 0
    assert np.isnan(own_distances(values, play)[20]).all()
    assert np.isnan(own_distances(values, 0 * play)).all()                    # nothing was played at all
    # Into which direction? To the level of most of the play, not to 0.
    most_are_90, most_are_0 = (np.repeat([0.0, 90.0], minutes)[:, None] for minutes in ([15, 26], [26, 15]))
    one, ninety = np.ones((41, 1)), 90 / np.sqrt((90 ** 2 / 2 + 40) / 80)
    assert own_distances(most_are_90, one)[[0, -1], 0].tolist() == pytest.approx([ninety - 3, ninety])
    assert own_distances(most_are_0, one)[[0, -1], 0].tolist() == pytest.approx([0, 3])


# ---------------------------------------------------------------- the metrics of a team

def strength(size, phases=2, table=TABLE):
    """A step of so many usual distances: one pair of 39 differs, by size² / (1/0.5 + 1/0.5)."""
    return phases * 5 * size ** 2 / ((size ** 2 / 4 + table) / (39 + table))


def test_a_change_of_a_team():
    assert PRICE == 34 and strength(1.3) < PRICE < strength(1.35)
    assert team_changes({"home": a_half(both("width", 20, 1.3))}).empty
    assert team_changes({"home": a_half(both("width", 20, 1.3))}, price=30)["minute"].tolist() == [20]
    found = team_changes({"home": a_half(both("width", 20, 1.35)), "away": a_half({})})
    one, = found.itertuples()
    assert (one.team, one.kind, one.period, one.minute, one.metric, one.also) == ("home", "team", 1, 20, "width", [])
    assert one.earliest <= 20 <= one.latest and one.strength == pytest.approx(strength(1.35))
    assert [one.was_with, one.now_with] == pytest.approx([0, 1.35 * MINUTE_NOISE["with"]["width"]])
    assert [one.was_without, one.now_without] == pytest.approx([0, 1.35 * MINUTE_NOISE["without"]["width"]])


@pytest.mark.parametrize("phase", PHASES)
def test_a_change_in_one_phase_only(phase):
    assert strength(1.35, 1) < PRICE < strength(1.9, 1)
    assert team_changes({"home": a_half({(phase, "width"): (20, 1.35)})}).empty
    one, = team_changes({"home": a_half({(phase, "width"): (20, 1.9)})}).itertuples()
    other, = {"with", "without"} - {phase}
    assert getattr(one, f"now_{phase}") > 0 and getattr(one, f"now_{other}") == 0


def test_metrics_that_change_together_are_one_change():
    steps = both("width", 20, 1.5) | both("depth", 20, 2) | both("mid_att_gap", 31, 2) | both("line_height", 20, 2)
    found = team_changes({"away": a_half(steps)})
    assert found[["kind", "minute", "metric"]].to_numpy().tolist() == [
        ["team", 20, "depth"], ["game", 20, "line_height"], ["team", 31, "mid_att_gap"]]   # the clearest one speaks
    assert found["also"].tolist() == [["width"], [], []]


def test_a_vague_step_belongs_to_the_clear_one_beside_it():
    # The step of the width is at 20:00, but it is so small that it may also have been at 22:00.
    found = team_changes({"home": a_half(both("width", 20, 1.4) | both("depth", 22, 3))})
    assert found[["minute", "earliest", "latest", "metric", "also"]].to_numpy().tolist() == [
        [22, 21.5, 22.5, "depth", ["width"]]]
    found = team_changes({"home": a_half(both("width", 20, 1.4) | both("depth", 26, 3))})
    assert found[["minute", "metric"]].to_numpy().tolist() == [[20, "width"], [26, "depth"]]
    assert found["latest"].iloc[0] < found["earliest"].iloc[1]


def test_there_and_back_are_two_changes():
    steps = {(phase, "width"): [(12, 2), (28, -2)] for phase in PHASES}
    found = team_changes({"home": a_half(steps)})
    assert found["minute"].tolist() == [12, 28]
    for phase in PHASES:
        two = 2 * MINUTE_NOISE[phase]["width"]
        assert found[[f"was_{phase}", f"now_{phase}"]].to_numpy().ravel().tolist() == pytest.approx([0, two, two, 0])


def two_halves(first, second):
    """The tables of one team in both halves."""
    return {phase: pd.concat([first[phase], second[phase]], ignore_index=True) for phase in PHASES}


def test_a_change_that_takes_its_time():
    # From 10:00 to 30:00 the team becomes 3 usual distances wider, always equally fast.
    def slowly(minute):
        return 3 * np.clip((minute - 10) / 20, 0, 1)

    one, = team_changes({"home": a_half({(phase, "width"): slowly for phase in PHASES})}).itertuples()
    assert (one.begin, one.end, one.minute, one.pace) == (10, 30, 20, "little by little")
    assert one.earliest < 20 < one.latest
    for phase in PHASES:  # with the ball is always the first half of a minute, so there it is a little behind
        three = 3 * MINUTE_NOISE[phase]["width"]
        assert [getattr(one, f"was_{phase}"), getattr(one, f"now_{phase}")] == pytest.approx([0, three], abs=0.1)
    # In a live match it is clear enough after 28 minutes. It still goes on, and nobody knows yet where it will end.
    def live(minutes):
        return team_changes({"home": {phase: table[table["timestamp"] <= 60 * minutes] for phase, table in
                                      a_half({(phase, "width"): slowly for phase in PHASES}).items()}})

    assert live(25).empty and live(28)[["begin", "end"]].to_numpy().tolist() == [[10, 28]]
    one, = team_changes({"home": a_half(both("width", 20, 3))}).itertuples()
    assert (one.begin, one.end, one.pace) == (20, 20, "suddenly")


def test_the_second_half_remembers_the_first_one():
    # The team is wider from the first minute after half-time on. Before that there are 20 minutes of play in each
    # phase, but they count for four: size² · 4 · 20 / 24 for each phase. Nothing moves in between, so all distances
    # are measured with 40 of 79 (own_strays), those of the first half too.
    def strength_of(size, counts=4):
        return 2 * size ** 2 * counts * 20 / (counts + 20) * (39 + TABLE) / TABLE

    assert REMEMBERED == 240 and strength_of(1.6) < PRICE < strength_of(1.65)
    first = a_half(both("width", 0, 5))
    assert team_changes({"home": two_halves(first, a_half(both("width", 0, 6.6), period=2))}).empty
    one, = team_changes({"home": two_halves(first, a_half(both("width", 0, 6.65), period=2))}).itertuples()
    assert (one.period, one.begin, one.end, one.earliest) == (2, 0, 0, 0)
    assert one.strength == pytest.approx(strength_of(1.65))
    usual = MINUTE_NOISE["with"]["width"]
    assert [one.was_with, one.now_with] == pytest.approx([5 * usual, 6.65 * usual])
    # A half alone begins with nothing: there is no change in it.
    assert team_changes({"home": a_half(both("width", 0, 3), period=2)}).empty
    # And a short half before it only counts for the play it has: two minutes in each phase.
    short = {"home": two_halves(a_half({}, minutes=4), a_half(both("width", 0, 1.65), period=2))}
    assert 19 < strength_of(1.65, counts=2) < 20
    assert team_changes(short, price=20).empty and len(team_changes(short, price=19)) == 1


def test_a_change_in_each_half():
    halves = two_halves(a_half(both("depth", 30, 2)), a_half(both("width", 25, 2), period=2))
    found = team_changes({"home": halves})
    assert found[["period", "minute", "metric"]].to_numpy().tolist() == [[1, 30, "depth"], [2, 0, "depth"],
                                                                         [2, 25, "width"]]
    # At half-time the depth goes back from its last level, not from the average of the first half.
    two = 2 * MINUTE_NOISE["with"]["depth"]
    assert found[["was_with", "now_with"]].to_numpy()[1].tolist() == pytest.approx([two, 0])


def test_a_change_of_the_first_half_does_not_come_back_at_half_time():
    # From 20:00 on the team is 4 usual distances wider, and so it is in the whole second half. On average it was only 2
    # wider in the first half. So whoever remembers that sees another change at half-time.
    halves = two_halves(a_half(both("width", 20, 4)), a_half(both("width", 0, 4), period=2))
    assert team_changes({"home": halves})[["period", "minute"]].to_numpy().tolist() == [[1, 20]]
    # With the width the depth has changed a little, too. In the first half nobody can be sure of that, and at half-time
    # it is nothing new.
    more = {half: both("width", minute, 5) | both("depth", minute, 2) for half, minute in ((1, 36), (2, 0))}
    halves = two_halves(a_half(more[1]), a_half(more[2], period=2))
    assert team_changes({"home": halves})[["period", "minute", "also"]].to_numpy().tolist() == [[1, 36, []]]


# ---------------------------------------------------------------- the picture changes, and not the team

def seen_less(split, *args, **more):
    """out_of_view() with the ball and without it."""
    return {phase: out_of_view(table, *args, **more) for phase, table in split.items()}


def test_another_picture_is_no_change():
    # From 20:00 on the team is 3 usual distances wider. When somebody is out of view since the same minute, nobody knows
    # whether that is the team or the picture.
    split = a_half(both("width", 20, 3) | both(BETWEEN, 20, 3))
    found = team_changes({"home": split})
    assert found[["minute", "metric"]].to_numpy().tolist() == [[20, "width"], [20, BETWEEN]] and SAME_VIEW == 0.4
    assert team_changes({"home": seen_less(split, 20)}).empty
    assert team_changes({"home": seen_less(split, 0, 20)}).empty               # or he is found again
    assert len(team_changes({"home": seen_less(split, 20, share=0.35)})) == 2  # not for long: that does little harm
    assert team_changes({"home": seen_less(split, 20, share=0.45)}).empty      # also not halfway between both pictures
    # When it is one of the opponents, only the gap between the teams is not known any more.
    assert team_changes({"home": seen_less(split, 20, column="opponents_missing")})["metric"].tolist() == ["width"]
    # The goalkeeper is measured on his own.
    split = a_half(both("gk_depth", 20, 3) | both("width", 20, 3))
    for table in split.values():
        table.loc[(table["timestamp"] > 1200) & (np.arange(len(table)) % 20 < 9), "gk_depth"] = np.nan
    assert team_changes({"home": split})["metric"].tolist() == ["width"]


def test_with_the_same_picture_all_the_time_nothing_is_lost():
    # The same player is out of view from the beginning to the end. Nine players tell it as well as ten.
    split = a_half(both("width", 20, 3))
    pd.testing.assert_frame_equal(team_changes({"home": seen_less(split)}), team_changes({"home": split}))


def test_what_happens_in_the_usual_picture_is_still_found():
    # The picture gets worse for the last 10 minutes. The change was before that.
    split = a_half({(phase, "width"): [(12, 3), (30, 5)] for phase in PHASES})
    assert team_changes({"home": split})["minute"].tolist() == [12, 30]
    assert team_changes({"home": seen_less(split, 30)})["minute"].tolist() == [12]
    # For five minutes in between nobody knows anything. That may have been the moment, and it says so.
    split = a_half(both("width", 20, 3))
    one, = team_changes({"home": seen_less(split, 17, 24)}).itertuples()
    assert one.earliest <= 18 and one.latest >= 23 and one.strength > PRICE


def test_what_was_seen_in_another_way_is_not_remembered():
    # The team seems to be much wider after half-time, but there the camera shows less, too.
    second = a_half({(phase, "width"): [(0, 5), (25, 3)] for phase in PHASES}, period=2)
    found = team_changes({"home": two_halves(a_half({}), second)})
    assert found[["period", "minute"]].to_numpy().tolist() == [[2, 0], [2, 25]]
    for halves in (two_halves(a_half({}), seen_less(second)), two_halves(seen_less(a_half({})), second)):
        assert team_changes({"home": halves})[["period", "minute"]].to_numpy().tolist() == [[2, 25]]
    # When only the last minutes of the first half are seen like that, all the others are remembered.
    found = team_changes({"home": two_halves(seen_less(a_half(both("width", 32, 1)), 32), second)})
    assert found[["period", "minute", "was_with"]].to_numpy()[0].tolist() == pytest.approx([2, 0, 0])


def test_the_view_of_a_single_minute_is_a_matter_of_luck():
    # Seven minutes of play. In the fourth one nobody is in view, and in the last one the phase is not played.
    whole, play = np.array([1.0, 1, 1, 0, 1, 1, 0]), np.array([1.0, 1, 1, 1, 1, 1, 0])
    view = np.stack([whole, play], axis=1)[:, None]
    assert AROUND == 2 and view_around(view)[:, 0].tolist() == pytest.approx([1, 3 / 4, 4 / 5, 4 / 5, 3 / 4, 2 / 3, 1])
    assert usual_view(view).tolist() == [3 / 4]         # near it: 2 + 2 · 3/4 + 7/12 minutes. For 4/5 it would be 1/3
    assert same_picture(play[:, None], view)[:, 0].tolist() == play.tolist()    # a minute like that proves nothing
    # But three of them in a row are another picture, and with them the minutes beside them.
    view[2:5, 0, 0] = 0
    assert view_around(view)[:, 0].tolist() == pytest.approx([2 / 3, 1 / 2, 2 / 5, 2 / 5, 1 / 4, 1 / 3, 1 / 2])
    assert usual_view(view).tolist() == [2 / 5]
    # It is about how much was played, not about how many minutes. Here nobody is in view in the last eight of twelve.
    little = np.stack([np.repeat([1.0, 0], [4, 8]), np.repeat([1.0, 0.1], [4, 8])], axis=1)[:, None]
    assert usual_view(little)[0] > 0.9
    # Nothing played at all: nobody knows a usual view, and nothing is left out because of that.
    assert np.isnan(usual_view(0 * view)).all() and same_picture(play[:, None], 0 * view)[:, 0].tolist() == play.tolist()


def test_which_columns_of_the_half_before_count():
    view = np.ones((5, 2, 2))
    average, counts = np.array([[40.0, 30]]), np.array([[4.0, 3]])
    assert in_front_of(view, (average, counts, np.array([1.0, 0.65])))[1].tolist() == [[4, 3]]
    assert in_front_of(view, (average, counts, np.array([1.0, 0.55])))[1].tolist() == [[4, 0]]
    assert in_front_of(view, (average, counts, np.array([0.5, 0.5]))) is None
    assert in_front_of(0 * view, (average, counts, np.array([0.5, 0.5])))[1].tolist() == [[4, 3]]  # nothing seen so far


def test_what_a_metric_remembers():
    values, play, view = np.arange(20.0).reshape(10, 2), np.full((10, 2), 0.25), np.full((10, 2, 2), 0.25)
    series = {metric: (values, play, view) for metric in ("width", "depth", BETWEEN, "line_height", "ball_depth")}

    def first(**ends):
        """The first minute that is remembered of every metric, after changes that end there."""
        found = {metric: [(Change(end - 1, end, end - 0.5, end, end, "", 50.0), None, None) for end in one]
                 for metric, one in ends.items()}
        minutes = {}
        for metric, (row, counts, seen) in since_last_change(series, found).items():
            assert seen.tolist() == [1, 1]
            minutes[metric] = int(counts[0, 0] / 0.25)
            assert row[0].tolist() == values[-minutes[metric]:].mean(axis=0).tolist()    # and all of them until half-time
        return [10 - minutes[metric] for metric in series]

    # The last change of the team counts for all of its metrics. Where the game is played is another matter.
    assert first() == [0, 0, 0, 0, 0] and first(width=[4]) == [4, 4, 4, 0, 0]
    assert first(width=[2, 6], depth=[5]) == [6, 6, 6, 0, 0] and first(**{BETWEEN: [3]}) == [3, 3, 3, 0, 0]
    assert first(ball_depth=[5], depth=[2]) == [2, 2, 2, 5, 5]
    # A slow change that goes on until the end leaves nothing behind it. Then it is the last three minutes.
    assert SHORTEST == 3 and [first(width=[end])[0] for end in (7, 8, 10)] == [7, 7, 7]


def test_the_half_before_as_one_row():
    values, play = np.array([[1.0, 5], [3, np.nan], [8, 7]]), np.array([[0.5, 1], [0.5, 0], [0, 1]])
    average, counts = remembered(values, play)
    assert average.tolist() == [[2, 6]] and counts.tolist() == [[1, 2]]
    assert remembered(values, 10 * play)[1].tolist() == [[4, 4]]
    assert np.isnan(remembered(values, 0 * play)[0]).all()


def test_the_levels_before_and_after_a_change():
    play = np.array([[1.0, 1], [0.5, 1], [1, 0], [1, 1]])
    values = np.array([[2.0, 10], [5, 10], [6, np.nan], [8, 30]])
    was, now = both_levels(values, play, 2, 2)                                   # a step: the averages
    assert was.tolist() == pytest.approx([3, 10]) and now.tolist() == pytest.approx([7, 30])
    clock = np.arange(20)[:, None] + 0.5
    was, now = both_levels(4 + 3 * np.clip((clock - 5) / 10, 0, 1), np.ones((20, 1)), 5, 15)
    assert [was[0], now[0]] == pytest.approx([4, 7])
    play[:2, 0] = 0
    was, now = both_levels(values, play, 2, 2)                                   # no play before it: no answer
    assert np.isnan(was[0]) and was[1] == pytest.approx(10)


# ---------------------------------------------------------------- the places of the players

def a_team(parts, phases=PHASES):
    """(seen, phases) of a home team. parts: (minutes, spots, names), one after the other."""
    seen, begin = {phase: [] for phase in PHASES}, 0
    for minutes, spots, names in parts:
        for minute in range(begin, begin + minutes):
            for phase, later in (("with", 0), ("without", 30)):
                if phase in phases:
                    seen[phase].append(players(30, spots, names, begin=60 * minute + later))
        begin += minutes
    empty = players(30).iloc[:0]
    rows = {("home", phase): pd.concat(parts, ignore_index=True) if parts else empty for phase, parts in seen.items()}
    return rows, {"home": a_half({}, begin)}


def test_two_players_swap_places():
    found = player_moves(*a_team([(25, SPOTS, NAMES), (15, SPOTS, swapped("h3", "h8"))]))
    assert found["player_id"].tolist() == ["h3", "h8"] and (found["strength"] >= PLAYER_PRICE).all()
    assert (found[["minute", "earliest", "latest"]] == 25).all(axis=None) and (found["period"] == 1).all()
    three, eight = SPOTS[2], SPOTS[7]
    assert found[["was_ahead", "was_left"]].to_numpy() == pytest.approx(np.array([three, eight]))
    assert found[["now_ahead", "now_left"]].to_numpy() == pytest.approx(np.array([eight, three]))
    assert found["meters"].tolist() == pytest.approx([np.hypot(*(three - eight))] * 2)


def test_three_meters_ahead_are_more_than_three_to_the_left():
    # A player usually strays more to the sides than ahead and back. The noise of the four columns: 2.1, 2.6, 1.9, 2.1.
    # These ones do not stray at all, so that three meters are much.
    def moved(by, **price):
        return player_moves(*a_team([(20, SPOTS, NAMES), (20, SPOTS + by, NAMES)]), **price)

    assert PLAYER_TABLE == 8
    ahead, left = (sum(strength(3 / usual, 1, 8) for usual in columns) for columns in ((2.1, 1.9), (2.6, 2.1)))
    assert left < PLAYER_PRICE == 97 < ahead
    assert len(moved([3, 0])) == 10 and moved([3, 0])["strength"].to_numpy() == pytest.approx(np.full(10, ahead))
    assert moved([0, 3]).empty and moved([0, 3], price=93)["strength"].to_numpy() == pytest.approx(np.full(10, left))


def a_whole_match(first, second):
    """(seen, phases) of a home team in both halves. first, second: the parts of a_team()"""
    first, second = a_team(first), a_team(second)
    seen = {key: pd.concat([rows, second[0][key].assign(period=2)], ignore_index=True)
            for key, rows in first[0].items()}
    later = {phase: table.assign(period=2) for phase, table in second[1]["home"].items()}
    return seen, {"home": two_halves(first[1]["home"], later)}


def test_a_new_place_since_half_time():
    # h3 and h8 swap places after 30 minutes, and go back at half-time. Then it is h1 and h9 who swap, for 12 minutes,
    # and after that h2 and h4 do.
    match = a_whole_match([(30, SPOTS, NAMES), (10, SPOTS, swapped("h3", "h8"))],
                          [(12, SPOTS, swapped("h1", "h9")), (28, SPOTS, swapped("h2", "h4"))])
    found = player_moves(*match)
    assert found[["period", "minute", "player_id"]].to_numpy().tolist() == [
        [1, 30, "h3"], [1, 30, "h8"], [2, 0, "h1"], [2, 0, "h3"], [2, 0, "h8"], [2, 0, "h9"],
        [2, 12, "h1"], [2, 12, "h2"], [2, 12, "h4"], [2, 12, "h9"]]
    # He is compared with the place on which he stood last, not with the average of the half.
    three = found[(found["period"] == 2) & (found["player_id"] == "h3")].iloc[0]
    assert three[["was_ahead", "was_left"]].tolist() == pytest.approx(list(SPOTS[7]))
    assert three[["now_ahead", "now_left"]].tolist() == pytest.approx(list(SPOTS[2]))


def test_only_his_last_place_is_remembered():
    # h3 moves twice in the first half: to the place of h8, and from there to that of h9. After half-time he is still
    # there, so that is no move, although he was somewhere else for most of the first half.
    first = [(12, SPOTS, NAMES), (14, SPOTS, swapped("h3", "h8")), (14, SPOTS, swapped("h3", "h9"))]
    found = player_moves(*a_whole_match(first, [(40, SPOTS, swapped("h3", "h9"))]))
    assert found[["period", "minute", "player_id"]].to_numpy().tolist() == [
        [1, 12, "h3"], [1, 12, "h8"], [1, 26, "h3"], [1, 26, "h8"], [1, 26, "h9"]]


def test_the_half_before_counts_for_four_minutes_of_play():
    # He goes d meters ahead at half-time. Before it there are 20 minutes of play in each phase, after it 5, 10 or 20.
    def strength_of(meters, after, counts=4):
        far = [meters / PLAYER_NOISE[phase][0] for phase in PHASES]      # one pair of 39 + 2 * after differs
        return sum(size ** 2 * counts * after / (counts + after) * (39 + 2 * after + 8) / (size ** 2 / 4 + 8)
                   for size in far)

    def moved(meters, minutes, before=40):
        spots = SPOTS.copy()
        spots[2, 0] += meters
        found = player_moves(*a_whole_match([(before, SPOTS, NAMES)], [(minutes, spots, NAMES)]), half_time=30)
        return dict(zip(found["player_id"], found["strength"]))

    assert REMEMBERED == 240
    for minutes in (10, 20, 40):
        assert moved(2.4, minutes) == {"h3": pytest.approx(strength_of(2.4, minutes / 2))}
    assert moved(2.4, 20, before=4) == {}


def test_the_first_minutes_after_half_time_do_not_stand_alone():
    # h3 goes away after three minutes. In the second half alone that would be hard to see: nobody knows where he was.
    second = [(3, SPOTS, NAMES), (12, SPOTS + np.where(np.arange(10) == 2, 4.0, 0)[:, None] * [1, 0], NAMES)]
    seen, phases = a_whole_match([(40, SPOTS, NAMES)], second)
    assert player_moves(seen, phases)[["player_id", "period", "minute"]].to_numpy().tolist() == [["h3", 2, 3]]
    alone = {key: rows[rows["period"] == 2] for key, rows in seen.items()}
    assert player_moves(alone, {"home": {phase: table[table["period"] == 2] for phase, table
                                         in phases["home"].items()}}).empty


def test_one_place_in_both_halves_is_no_move_at_half_time():
    # h3 leaves his place for good after 12 minutes of the second half. Until then he is where he always was, although
    # most of the second half is somewhere else.
    first, second = [(40, SPOTS, NAMES)], [(12, SPOTS, NAMES), (28, SPOTS, swapped("h3", "h8"))]
    found = player_moves(*a_whole_match(first, second))
    assert found[["player_id", "period", "minute"]].to_numpy().tolist() == [["h3", 2, 12], ["h8", 2, 12]]


def test_who_comes_on_after_half_time_has_no_place_before():
    names = ["new" if name == "h8" else name for name in NAMES]
    seen, phases = a_whole_match([(40, SPOTS, NAMES)], [(20, SPOTS, names), (20, SPOTS, [
        {"h3": "new", "new": "h3"}.get(name, name) for name in names])])
    assert player_moves(seen, phases)[["player_id", "period", "minute"]].to_numpy().tolist() == [
        ["h3", 2, 20], ["new", 2, 20]]


def h3_goes_ahead(meters, after=0):
    """(seen, phases) of a match in which h3 stands so many meters farther ahead from this minute of the 2nd half on."""
    spots = SPOTS + np.where(np.arange(10) == 2, meters, 0)[:, None] * [1, 0]
    return a_whole_match([(40, SPOTS, NAMES)], [(after, SPOTS, NAMES), (40 - after, spots, NAMES)])


def test_at_half_time_less_proof_is_enough():
    found = player_moves(*h3_goes_ahead(2))
    assert found[["player_id", "period", "minute"]].to_numpy().tolist() == [["h3", 2, 0]]
    assert HALF_TIME_PRICE == 60 < found["strength"].iloc[0] < EVENT_PRICE
    assert player_moves(*h3_goes_ahead(2), half_time=PLAYER_PRICE).empty
    # A minute later it is still half-time, because nobody knows a moment better than that. Two minutes later it is not.
    for minute in (1, 2, 3):
        match = h3_goes_ahead(2, minute)
        assert player_moves(*match, price=60, event=60)["minute"].tolist() == [minute]
        assert len(player_moves(*match)) == (minute == 1)


def test_when_the_whole_team_stands_in_another_way_a_player_needs_less_proof():
    # h3 is not clear enough alone. But when it is known that the team stands in another way, he has company.
    match = h3_goes_ahead(1.75)
    assert player_moves(*match).empty and player_moves(*match, new_places={"away": 6}).empty
    found = player_moves(*match, new_places={"home": 6})
    assert found[["player_id", "period", "minute"]].to_numpy().tolist() == [["h3", 2, 0]]
    assert TEAMMATE_PRICE < found["strength"].iloc[0] < HALF_TIME_PRICE


def test_the_last_minute_counts_although_it_is_not_over():
    # Two and a half minutes after the swap: only with the half one there are the three that a step needs.
    seen, phases = a_team([(20, SPOTS, NAMES), (3, SPOTS, swapped("h2", "h9"))])
    seen = {key: rows[rows["timestamp"] <= 60 * 22.5] for key, rows in seen.items()}
    phases = {"home": {phase: table[table["timestamp"] <= 60 * 22.5] for phase, table in phases["home"].items()}}
    assert player_moves(seen, phases, price=60)[["player_id", "minute"]].to_numpy().tolist() == [["h2", 20], ["h9", 20]]


def test_nobody_moves():
    found = player_moves(*a_team([(40, SPOTS, NAMES)]))
    assert found.empty and "meters" in found.columns
    # Two meters are no other place, and one minute is no change.
    assert player_moves(*a_team([(20, SPOTS, NAMES), (20, SPOTS + [2, 0], NAMES)])).empty
    assert player_moves(*a_team([(20, SPOTS, NAMES), (1, SPOTS, swapped("h1", "h2")), (19, SPOTS, NAMES)])).empty


def test_a_substitute_has_not_moved_but_his_teammate_has():
    # h5 goes off. The new player takes the place of h2, and h2 the one of h5.
    names = [{"h5": "h2", "h2": "new"}.get(name, name) for name in NAMES]
    found = player_moves(*a_team([(15, SPOTS, NAMES), (25, SPOTS, names)]))
    assert found[["player_id", "minute"]].to_numpy().tolist() == [["h2", 15]]


def test_with_too_little_play_without_the_ball_the_places_with_it_count():
    seen, phases = a_team([(20, SPOTS, NAMES), (20, SPOTS, swapped("h3", "h8"))])
    seen["home", "with"][["ahead", "left"]] *= 1.5
    ahead = player_moves(seen, phases)["now_ahead"].tolist()
    assert ahead == pytest.approx([SPOTS[7][0], SPOTS[2][0]])
    rows = seen["home", "without"]
    assert ENOUGH == 30
    for seconds, wide in ((30, 1), (29, 1.5)):
        after = rows[rows["timestamp"] <= 60 * 20 + 30 + seconds]     # so much of it is left after the swap ...
        before = rows[rows["timestamp"] > 60 * 20 - seconds]          # ... or before it
        for few in (after, before):
            found = player_moves({("home", "with"): seen["home", "with"], ("home", "without"): few}, phases)
            assert found["now_ahead"].tolist() == pytest.approx([wide * SPOTS[7][0], wide * SPOTS[2][0]])


@pytest.mark.parametrize("phase", PHASES)
def test_one_phase_alone_can_be_clear_enough(phase):
    found = player_moves(*a_team([(20, SPOTS, NAMES), (20, SPOTS, swapped("h3", "h8"))], phases=[phase]))
    assert found[["player_id", "minute"]].to_numpy().tolist() == [["h3", 20], ["h8", 20]]
    assert found["now_ahead"].tolist() == pytest.approx([SPOTS[7][0], SPOTS[2][0]])


# ---------------------------------------------------------------- a player seldom moves alone (Day 33)

def some_go_ahead(steps, minutes=40):
    """(seen, phases) of a home team in which some players go ahead. steps: {player: (after how many minutes, meters)}"""
    borders, parts = sorted({0, minutes, *(minute for minute, _ in steps.values())}), []
    for begin, end in zip(borders, borders[1:]):
        spots = SPOTS.copy()
        for player, (minute, meters) in steps.items():
            spots[NAMES.index(player), 0] += meters * (begin >= minute)
        parts.append((end - begin, spots, NAMES))
    return a_team(parts)


def brings(meters):
    """How clear it is when a player goes so many meters ahead after 20 of 40 minutes."""
    return sum(strength(meters / PLAYER_NOISE[phase][0], 1, PLAYER_TABLE) for phase in PHASES)


def happens(seconds, kind="substitution", team="home"):
    """A list of context_events() with one event in the first half."""
    return pd.DataFrame({"period": [1], "timestamp": [seconds], "kind": [kind], "team": [team]})


def who(found):
    return found[["player_id", "minute"]].to_numpy().tolist()


def test_in_the_minute_of_an_event_a_step_needs_less_proof():
    assert brings(2.3) < EVENT_PRICE == 80 < brings(2.5) < PLAYER_PRICE
    seen, phases = some_go_ahead({"h3": (20, 2.5)})
    assert player_moves(seen, phases).empty
    # He goes after 20 minutes, so the event has to be between 19:00 and 21:00.
    for seconds, found in ((1141, True), (1200, True), (1259, True), (1140, False), (1260, False), (600, False)):
        assert who(player_moves(seen, phases, happens(seconds))) == ([["h3", 20]] if found else [])
    assert who(player_moves(seen, phases, happens(1210, "goal", "away"))) == [["h3", 20]]
    assert player_moves(seen, phases, happens(1210, team="away")).empty          # a substitution of the opponents
    assert player_moves(seen, phases, happens(1210).assign(period=2)).empty
    assert player_moves(*some_go_ahead({"h3": (20, 2.3)}), happens(1210)).empty  # there is no change for nothing


def test_an_event_pulls_no_step_to_its_minute():
    # With the step one minute too late the line is still good enough for an event at 21:00. But the values say 20:00,
    # so this event has nothing to do with it.
    seen, phases = some_go_ahead({"h3": (20, 2.6)})
    values, play = player_series({phase: seen["home", phase] for phase in PHASES}, 1, 40)["h3"]
    prices = np.where(np.arange(41) == 21, EVENT_PRICE, PLAYER_PRICE)
    own = own_distances(values / [meters for phase in PHASES for meters in PLAYER_NOISE[phase]], play, PLAYER_TABLE)
    assert find_steps(own, play, prices)["minute"].tolist() == [21]
    assert player_moves(seen, phases, happens(21 * 60)).empty
    # And when he is clear without any help, his minute stays as it is.
    assert who(player_moves(*some_go_ahead({"h3": (20, 3)}), happens(21 * 60))) == [["h3", 20]]


def test_a_teammate_who_moves_is_company():
    assert TEAMMATE_PRICE == 50 < brings(2.1) < EVENT_PRICE and brings(3) > PLAYER_PRICE and NEAR == 2
    assert player_moves(*some_go_ahead({"h8": (20, 2.1)})).empty
    for minute in range(16, 25):
        found = who(player_moves(*some_go_ahead({"h3": (20, 3), "h8": (minute, 2.1)})))
        assert sorted(found) == [["h3", 20]] + [["h8", minute]] * (18 <= minute <= 22)
    assert who(player_moves(*some_go_ahead({"h3": (20, 3), "h8": (20, 1.8)}))) == [["h3", 20]]


def test_who_needs_help_himself_is_no_company():
    # Two of them beside each other, but nobody is clear alone.
    assert player_moves(*some_go_ahead({"h3": (20, 2.1), "h8": (20, 2.1)})).empty
    # The second one is only found beside h3. So he does not help the third one, who goes two minutes after him.
    for second, third in (("h8", "h5"), ("h5", "h8")):
        three = some_go_ahead({"h3": (20, 3), second: (22, 2.1), third: (24, 2.1)})
        assert who(player_moves(*three)) == [["h3", 20], [second, 22]]
    # But a step that an event makes clear is company for the others.
    two = some_go_ahead({"h3": (20, 2.5), "h8": (21, 2.1)})
    assert player_moves(*two).empty and who(player_moves(*two, happens(1190))) == [["h3", 20], ["h8", 21]]


def test_nobody_is_his_own_company():
    # One player who wanders about and goes twice to another place. Near his own clear steps a cheaper price would find
    # other ones in some of these halves. But no teammate moves, so everything stays as it is.
    usual, play, clear = [meters for phase in PHASES for meters in PLAYER_NOISE[phase]], np.full((40, 4), 0.3), 0
    for seed in range(300):
        rng = np.random.default_rng(seed)
        values = 1.4 * rng.normal(size=(40, 4)) * usual
        for minute in rng.integers(3, 38, size=2):
            values[minute:] += rng.normal(scale=7, size=4)
        alone = place_steps(values, play)
        found = moves_in_half({"h3": (values, play)}).get("h3", alone.iloc[:0])
        assert found["minute"].tolist() == alone["minute"].tolist()
        clear += len(alone) > 0
    assert clear > 150


def test_a_player_of_the_opponents_is_no_company():
    (home, phases), (away, other) = (some_go_ahead(steps) for steps in ({"h3": (20, 3)}, {"h8": (20, 2.1)}))
    seen = home | {("away", phase): away["home", phase] for phase in PHASES}
    found = player_moves(seen, phases | {"away": other["home"]})
    assert found[["team", "player_id"]].to_numpy().tolist() == [["home", "h3"]]


def test_an_event_and_a_teammate_at_different_times():
    # h3 is clear alone. h8 has nothing to do with him, but there is an event in his minute.
    two = some_go_ahead({"h3": (10, 3.3), "h8": (24, 2.6)})
    assert who(player_moves(*two)) == [["h3", 10]]
    assert who(player_moves(*two, happens(24 * 60 + 30))) == [["h3", 10], ["h8", 24]]


def test_every_team_and_half_has_its_own_events():
    seen, phases = some_go_ahead({"h3": (20, 2.5)})
    seen = {("away", phase): rows.assign(period=2) for (_, phase), rows in seen.items()}
    phases = {"away": {phase: table.assign(period=2) for phase, table in phases["home"].items()}}
    for period, team, found in ((2, "away", [["h3", 20]]), (1, "away", []), (2, "home", [])):
        assert who(player_moves(seen, phases, happens(1210, team=team).assign(period=period))) == found


def test_only_the_ones_who_move_are_told():
    seen, _ = some_go_ahead({"h3": (20, 3), "h8": (20, 2.1)})
    series = player_series({phase: seen["home", phase] for phase in PHASES}, 1, 40)
    assert len(series) == 10
    moves = moves_in_half(series)
    assert list(moves) == ["h3", "h8"] and [steps["minute"].tolist() for steps in moves.values()] == [[20], [20]]
    assert list(moves_in_half(series, beside=PLAYER_PRICE)) == ["h3"]
    early = {player: (values[:22], play[:22]) for player, (values, play) in series.items()}
    assert moves_in_half(early) == {}                                             # nobody knows it after two minutes


def test_the_lowest_price_counts():
    seen, _ = some_go_ahead({"h3": (20, 2.1)})
    values, play = player_series({phase: seen["home", phase] for phase in PHASES}, 1, 40)["h3"]
    assert 50 < brings(2.1) < 80
    for offers, found in (([(80, {20})], []), ([(50, {20})], [20]), ([(80, {20}), (50, {20})], [20]),
                          ([(50, {20}), (80, {20})], [20]), ([(50, {19, 21}), (80, {20})], []), ([(50, set())], [])):
        assert place_steps(values, play, offers=offers)["minute"].tolist() == found


def test_with_one_price_nothing_else_matters():
    seen, phases = some_go_ahead({"h3": (20, 3), "h8": (20, 2.5), "h5": (21, 2.1)})
    assert who(player_moves(seen, phases, happens(1210))) == [["h3", 20], ["h8", 20], ["h5", 21]]
    assert who(player_moves(seen, phases, happens(1210), event=PLAYER_PRICE, beside=PLAYER_PRICE)) == [["h3", 20]]
