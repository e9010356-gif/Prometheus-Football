"""From the tables of the engine to the facts of a record: hand-made teams, whose numbers can be worked out on paper.

The record of a whole match is in test_record.py.
"""
import math

import numpy as np
import pandas as pd
import pytest

from hand_made import NAMES, SPOTS, a_normal, a_table, a_team, out_of_view
from prometheus.change_list import Entry
from prometheus.changes import PLAYER_NOISE, halves_of, player_moves, team_changes
from prometheus.evidence import (Players, as_usual, count_fact, follows_the_ball, in_view, metric_fact, minute, places_fact,
                                 plain, spot, unseen_since, what_happens)
from prometheus.lasting import PHASES
from prometheus.normal_profile import MINUTE_NOISE, PLACE_FLOOR, PLACE_LIMIT, RANGE, learn
from prometheus.record import shows, two_levels


def test_numbers_as_they_are_said():
    assert [plain(value) for value in (12.345, -0.04, 7, np.float64(3.0), math.nan, None, math.inf)] == [
        12.3, 0.0, 7.0, 3.0, None, None, None]
    assert str(plain(-0.04)) == "0.0" and plain(958.4, 0) == 958 and isinstance(plain(958.4, 0), int)
    assert [repr(minute(value)) for value in (16.0, 35.5, 17.5333, np.int64(4), math.nan)] == [
        "16", "35.5", "17.53", "4", "None"]
    assert spot(-7.94, 16.76) == [-7.9, 16.8] and spot(math.nan, math.nan) is None


# ---------------------------------------------------------------- a metric

def facts_of(*halves, metric="width", normal=40.0, ball=None):
    """The facts about one metric of the home team. halves: as in a_table(), with the ball and without it alike.

    ball: how far the ball is from the own goal line at every second. None: it goes up and down around 40 m
    """
    table = a_table(*halves)
    table = table.assign(**{name: 40.0 for name in MINUTE_NOISE["with"] if name != metric})
    if metric != "ball_depth":
        table["ball_depth"] = ball(table["timestamp"]) if ball else 40 + 10 * np.sin(table["timestamp"])
    split = dict.fromkeys(PHASES, table)
    normals, parts = dict.fromkeys(PHASES, a_normal(900, normal)), {half[0]: half for half in halves_of(split)}
    return [metric_fact(one, parts[one["period"]], normals, split)
            for one in team_changes({"home": split}).to_dict("records") if one["metric"] == metric]


def minutes(count, value):
    return 60 * count, value


def test_a_step_of_a_metric():
    fact, = facts_of([minutes(20, 50.0), minutes(25, 42.0)])
    assert {name: fact[name] for name in ("about", "team", "metric", "name", "unit", "also", "pace", "begin", "end",
                                          "minute", "until")} == {
        "about": "metric", "team": "home", "metric": "width", "name": "Width", "unit": "m", "also": [],
        "pace": "suddenly", "begin": 20, "end": 20, "minute": 20, "until": None}
    for phase in PHASES:
        one, chart = fact[phase], fact["chart"][phase]
        assert (one["was"], one["now"]) == (50.0, 42.0) and one["ball"] == pytest.approx([40.0, 40.0], abs=0.1)
        assert chart["values"] == [50.0] * 20 + [42.0] * 25 and chart["play"] == [60.0] * 45 and chart["before"] is None
        # On average the ball is where it was. So the team should be as wide as before.
        assert one["expected"] == 50.0
        # 20 minutes of play against 25. The series itself is calmer than others: 43 pairs of minutes that do not differ,
        # one that does, and the table counts for 40 more.
        noise = MINUTE_NOISE[phase]["width"]
        calm = math.sqrt((40 + 8 ** 2 / noise ** 2 / 2) / 84)
        assert one["usual"] == pytest.approx(RANGE * noise * calm * math.sqrt(1 / 20 + 1 / 25), abs=0.05)
        assert chart["normal"]["level"] == 40.0
    assert fact["chart"]["behind"] == [0, 45]
    # One average of five minutes against the 15 that have taught the normal: 5 minutes of play, and 15.
    assert fact["chart"]["with"]["normal"]["range"] == pytest.approx(
        RANGE * MINUTE_NOISE["with"]["width"] * math.sqrt(1 / 5 + 1 / 15), abs=0.05)


def test_the_second_half_remembers_and_every_change_has_its_own_minutes():
    first, second = [minutes(45, 50.0)], [minutes(15, 50.0), minutes(15, 42.0), minutes(15, 50.0)]
    one, two = facts_of(first, second)
    assert [(fact["minute"], fact["until"], fact["chart"]["behind"]) for fact in (one, two)] == [
        (15, 30, [0, 30]), (30, None, [15, 45])]
    # Since the first half something else has changed when the second change comes. So it does not count for that one.
    assert one["chart"]["with"]["before"] == {"value": 50.0, "play": 240.0} and two["chart"]["with"]["before"] is None
    assert [(fact["with"]["was"], fact["with"]["now"]) for fact in (one, two)] == [(50.0, 42.0), (42.0, 50.0)]


def test_a_change_at_half_time_and_another_one():
    # The first one comes before the first minute. What comes after it does not remember the first half any more.
    one, two = facts_of([minutes(45, 70.0)], [minutes(20, 42.0), minutes(25, 52.0)])
    assert [(fact["begin"], fact["until"], fact["chart"]["behind"]) for fact in (one, two)] == [
        (0, 20, [0, 20]), (20, None, [0, 45])]
    assert one["chart"]["with"]["before"]["value"] == 70.0 and two["chart"]["with"]["before"] is None
    for fact in (one, two):
        assert two_levels(fact["chart"], "with", fact["begin"], fact["end"]) == pytest.approx(
            (fact["with"]["was"], fact["with"]["now"]))


def test_a_slow_change_and_then_another_one():
    # It is over when the team is as narrow as it will be, and only then the minutes of the next change begin.
    def width(second):
        return np.select([second <= 600, second <= 1320, second <= 2100], [60, 60 - (second - 600) / 36, 40], 62)

    one, two = facts_of([minutes(47, width)])
    assert one["pace"] == "little by little" and one["begin"] < one["minute"] < one["end"] < two["begin"] == two["end"]
    assert two["chart"]["behind"] == [one["end"], 47] and one["until"] == two["begin"]


def test_a_metric_of_the_size_of_the_team():
    fact, = facts_of([minutes(20, 950.4), minutes(25, 700.4)], metric="hull_area", normal=900.0)
    assert (fact["name"], fact["unit"], fact["with"]["was"], fact["with"]["now"]) == ("Hull area", "m²", 950, 700)
    assert fact["chart"]["with"]["values"][:2] == [950.4, 950.4]


def test_what_it_would_be_if_only_the_ball_had_gone_there():
    # Here the team is half a meter wider for every meter that the ball is farther up the pitch. In the first 20 minutes
    # the ball is around 60 m from its goal, then around 40 m. So 10 of the 18 meters come with the ball.
    def ball(second):
        return 60 - 20 * (second > 1200) + 10 * np.sin(second)

    fact, = facts_of([minutes(45, lambda second: 50 - 8 * (second > 1200) + 0.5 * (ball(second) - 60))], ball=ball)
    for phase in PHASES:
        assert fact[phase]["ball"] == pytest.approx([60.0, 40.0], abs=0.1)
        assert [fact[phase][name] for name in ("was", "now", "expected")] == pytest.approx([50.0, 32.0, 40.0], abs=0.15)


def test_how_a_metric_follows_the_ball():
    rng = np.random.default_rng(38)
    table = a_table([minutes(45, 0.0)], [minutes(45, 0.0)])
    parts = [table["period"] == 1, table["timestamp"] > 1200]
    table["ball_depth"] = np.select(parts, [50, 30], 70) + rng.uniform(-20, 20, len(table))
    table["depth"] = np.select(parts, [60, 20], 40) - 0.2 * table["ball_depth"]
    # The team has three levels, and the ball is somewhere else each time. But in all of them the slope is the same.
    assert follows_the_ball(table, "depth", 2, 20) == pytest.approx(-0.2)
    assert follows_the_ball(table, "depth", 2, 30) > 0                  # asked at the wrong moment: two levels in one
    assert math.isnan(follows_the_ball(table.assign(ball_depth=np.nan), "depth", 2, 20))


def test_the_ball_does_not_explain_itself():
    fact, = facts_of([minutes(20, 50.0), minutes(25, 20.0)], metric="ball_depth")
    assert fact["with"]["expected"] is None and fact["with"]["ball"] == [50.0, 20.0]
    fact, = facts_of([minutes(20, 5.0), minutes(25, -6.0)], metric="centroid_y", normal=5.0)
    assert fact["with"]["expected"] is None and (fact["with"]["was"], fact["with"]["now"]) == (5.0, -6.0)


def test_minutes_that_were_seen_in_another_way_are_not_on_the_chart():
    # From 35:00 on one player is out of view all the time. Nobody compares these minutes with the others.
    table = a_table([minutes(15, 50.0), minutes(30, 42.0)])
    table = table.assign(**{name: 40.0 for name in MINUTE_NOISE["with"] if name != "width"})
    split = dict.fromkeys(PHASES, out_of_view(table, 35, 45))
    one, = team_changes({"home": split}).to_dict("records")
    fact = metric_fact(one, next(halves_of(split)), dict.fromkeys(PHASES, a_normal(900, 40.0)), split)
    for phase in PHASES:
        chart = fact["chart"][phase]
        # In the two minutes around 35:00 some of the minutes next to them still look like the others.
        assert chart["play"][:33] == [60.0] * 33 and chart["play"][37:] == [0.0] * 8
        assert chart["values"][37:] == [None] * 8


def test_a_phase_that_was_not_played():
    table = a_table([minutes(20, 50.0), minutes(25, 42.0)]).assign(**{
        name: 40.0 for name in MINUTE_NOISE["with"] if name != "width"})
    never = a_table([(45 * 60, None)])
    split = {"with": never, "without": table}
    found, = team_changes({"home": split}, price=20).to_dict("records")
    half, = halves_of(split, price=20)
    fact = metric_fact(found, half, {"with": learn(never), "without": a_normal(900, 40.0)}, split)
    assert fact["with"] is None and fact["without"]["was"] == 50.0
    assert fact["chart"]["with"] == {"values": [None] * 45, "play": [0.0] * 45, "before": None, "normal": None}


# ---------------------------------------------------------------- the players

def a_change(*halves, **entry):
    """The players of the home team, and the entry of the first ones who go to another place. halves: as in a_team()."""
    table, rows = a_team(*halves)
    split, seen = dict.fromkeys(PHASES, table), dict.fromkeys(PHASES, rows)
    moves = player_moves({("home", phase): rows for phase in PHASES}, {"home": split}).assign(known=30.0)
    entries = [Entry("home", period, one[0]["minute"], one[0]["minute"], one[-1]["minute"], 30.0, one)
               for (period, _), one in ((key, same.to_dict("records")) for key, same in
                                        moves.groupby(["period", "minute"]))]
    return Players(split, seen, entries), entries


def there(*elsewhere):
    """SPOTS, but some players stand somewhere else: (name, ahead, left)."""
    spots = SPOTS.copy()
    for name, ahead, left in elsewhere:
        spots[NAMES.index(name)] = ahead, left
    return spots


def test_a_player_goes_up_front_and_comes_back():
    front = there(("h1", 17, -35))
    players, entries = a_change([(1200, 1.0), (900, 1.0, front), (600, 1.0)])
    (up,), (back,) = (players.fact(entry)["moves"] for entry in entries)
    assert (up["player"], up["minute"], up["until"], up["known"], up["phase"]) == ("h1", 20, 35, 30, "without")
    assert (up["was"], up["now"], up["from"], up["to"]) == ([-13.0, 5.0], [17.0, -35.0], "back", "front right")
    assert (up["meters"], up["words"]) == (50, "from back to front right, 50 m")
    assert (back["minute"], back["until"], back["was"], back["now"]) == (35, None, [17.0, -35.0], [-13.0, 5.0])
    # He stands there for 20 minutes, and then for 15. Of these 34 pairs of minutes only one differs, by 30 m and by 40 m,
    # and the table counts for 8 more.
    ahead, left = (noise * math.sqrt((8 + (way / noise) ** 2 / 2) / (8 + 34)) for noise, way in zip(
        PLAYER_NOISE["without"], (30, 40)))
    assert up["usual"] == pytest.approx(RANGE * math.hypot(ahead, left) * math.sqrt(1 / 20 + 1 / 15), abs=0.05)


def test_only_the_minutes_in_which_he_stands_there_count():
    # He goes up front at 20:00 of the first half, comes back at 20:00 of the second one, and goes up again at 33:00. The
    # places are exact, so one minute too many on the chart would show.
    front = there(("h1", 17, -35))
    players, entries = a_change([(1200, 1.0), (1500, 1.0, front)], [(1200, 1.0, front), (780, 1.0), (720, 1.0, front)])
    back, up = [-13.0, 5.0], [17.0, -35.0]
    assert [(entry.period, entry.minute) for entry in entries] == [(1, 20), (2, 20), (2, 33)]
    for entry, was, now in zip(entries, (back, up, back), (up, back, up)):
        h1, = (one for one in players.fact(entry)["chart"]["players"] if one["player"] == "h1")
        assert [h1["was"], h1["now"]] == [dict.fromkeys(PHASES, was), dict.fromkeys(PHASES, now)]


def test_two_who_go_one_after_the_other():
    # h1 goes up front at 20:00, and h2 takes his place at 23:00. Until then he has already come 4 m closer: 3 of the 23
    # minutes before his own move. For everybody else it is before 20:00, and after 23:00.
    front = ("h1", 17, -35)
    players, (one, other) = a_change([(1200, 1.0), (180, 1.0, there(front, ("h2", -12, -1), ("h3", -11, 18))),
                                      (1320, 1.0, there(front, ("h2", -13, 5)))])
    fact = players.fact(Entry("home", 1, 20, 20, 23, 30.0, one.moves + other.moves))
    chart = {row["player"]: (row["was"]["with"], row["now"]["with"]) for row in fact["chart"]["players"]}
    assert [(move["player"], move["minute"], move["was"]) for move in fact["moves"]] == [
        ("h1", 20, [-13.0, 5.0]), ("h2", 23, [-12.0, -4.5])]
    assert chart["h1"] == ([-13.0, 5.0], [17.0, -35.0]) and chart["h2"] == ([-12.0, -4.5], [-13.0, 5.0])
    assert chart["h3"] == ([-11.0, 15.0], [-11.0, 15.0])


def test_everybody_is_on_the_chart_before_and_after():
    substitute = [name if name != "h9" else "h14" for name in NAMES]
    front = there(("h1", 17, 5))
    players, entries = a_change([(1200, 1.0), (900, 1.0, front, substitute)])
    move = next(entry for entry in entries if any(one["player_id"] == "h1" for one in entry.moves))
    chart = {one["player"]: one for one in players.fact(move)["chart"]["players"]}
    assert set(chart) == {*NAMES, "h14"} and len(chart) == 11
    assert chart["h1"] == {"player": "h1", "goes": True, "was": {"with": [-13.0, 5.0], "without": [-13.0, 5.0]},
                           "now": {"with": [17.0, 5.0], "without": [17.0, 5.0]}}
    assert chart["h9"]["now"] is None and chart["h14"]["was"] is None and chart["h14"]["now"]["with"] == [21.0, 8.0]
    assert not chart["h2"]["goes"] and chart["h2"]["was"] == chart["h2"]["now"] == {"with": [-12.0, -5.0],
                                                                                    "without": [-12.0, -5.0]}


LATE = [name if name != "h9" else "h14" for name in NAMES]  # h14 has come on for h9


@pytest.mark.parametrize("halves, comes_on, goes_off", [
    # h1 goes up front at 20:00 and h2 to the left at 22:00. In between h14 has come on, and he goes back at 24:00
    ([[(1200, 1.0), (60, 1.0, there(("h1", 17, 5))), (60, 1.0, there(("h1", 17, 5)), LATE),
       (120, 1.0, there(("h1", 17, 5), ("h2", -12, 20)), LATE),
       (1260, 1.0, there(("h1", 17, 5), ("h2", -12, 20), ("h9", -5, -30)), LATE)]], "h14", None),
    # He comes on at half-time and goes back at 3:00, and h1 goes up front at 1:00. What was before is the first half
    ([[(1500, 1.0)], [(60, 1.0, SPOTS, LATE), (120, 1.0, there(("h1", 17, 5)), LATE),
                      (1320, 1.0, there(("h1", 17, 5), ("h9", -5, -30)), LATE)]], "h14", None),
    # h9 is hurt. He goes to the left at 20:00 and off at 24:00, and in that minute h1 goes up front. h2 has gone at 22:00
    ([[(1200, 1.0), (120, 1.0, there(("h9", -20, 38))), (120, 1.0, there(("h9", -20, 38), ("h2", -12, 20))),
       (1260, 1.0, there(("h1", 17, 5), ("h2", -12, 20)), LATE)]], None, "h9")])
def test_whoever_goes_somewhere_else_is_on_the_chart_before_and_after(halves, comes_on, goes_off):
    players, entries = a_change(*halves)
    moves = [one for entry in entries for one in entry.moves]
    period, minutes = entries[-1].period, [one["minute"] for one in moves]
    fact = players.fact(Entry("home", period, minutes[0], minutes[0], minutes[-1], 30.0, moves))
    chart = {one["player"]: one for one in fact["chart"]["players"]}
    assert (comes_on or goes_off) in {one["player"] for one in fact["moves"]}
    for one in fact["moves"]:                                      # the chart has to prove what is said about him
        row = chart[one["player"]]
        assert row["goes"] and (row["was"][one["phase"]], row["now"][one["phase"]]) == (one["was"], one["now"])
    assert shows(fact, {}, [])
    # Only then there are eleven. Who has nothing to do with it is there once, before or after.
    assert sum(one["was"] is not None for one in chart.values()) == (11 if comes_on else 10)
    assert sum(one["now"] is not None for one in chart.values()) == (11 if goes_off else 10)
    assert chart["h9" if comes_on else "h14"]["now" if comes_on else "was"] is None


def test_the_ten_are_those_who_play_most_around_the_change():
    # h14 comes on for h9 at 17:00. Of the ten minutes before 20:00 he plays three, so h9 is on the chart. But when it is
    # the move of h14, he is on it in any case, and h9 is not.
    late = [name if name != "h9" else "h14" for name in NAMES]
    players, _ = a_change([(1020, 1.0), (1680, 1.0, SPOTS, late)])
    assert set(players.ten(1, 0, 20, {}, True)) == {*NAMES}
    assert set(players.ten(1, 0, 20, {"h14": 20}, True)) == {*late}
    # Three minutes later he has played six of the last ten. That h9 was there for 17 minutes does not matter any more.
    assert set(players.ten(1, 0, 23, {}, True)) == set(players.ten(1, 20, None, {}, False)) == {*late}
    # Right after the change it is the other way round: here the first ten minutes count.
    assert set(players.ten(1, 11, None, {}, False)) == {*NAMES} and players.ten(2, 0, None, {}, False) == []


def test_at_half_time_the_first_half_is_what_was_before():
    front = there(("h1", 17, 5))
    players, entries = a_change([(1500, 1.0)], [(1500, 1.0, front)])
    (move,), chart = (players.fact(entries[0])[name] for name in ("moves", "chart"))
    assert (move["minute"], move["was"], move["now"]) == (0, [-13.0, 5.0], [17.0, 5.0])
    assert [one["was"]["with"] for one in chart["players"] if one["player"] == "h1"] == [[-13.0, 5.0]]


def test_the_last_minutes_that_somebody_has_seen():
    # There is no picture in the last 15 minutes of the first half. So the ten of before are those of the last minutes in
    # which there is one.
    front = there(("h1", 17, 5))
    players, entries = a_change([(1500, 1.0), (900, None)], [(1500, 1.0, front)])
    chart = players.fact(entries[0])["chart"]["players"]
    assert len(chart) == 10 and all(one["was"] and one["now"] for one in chart)


# ---------------------------------------------------------------- the ten places, and the count

def test_another_formation():
    moved = there(("h1", -3, 5), ("h2", -12, -9))                                 # 10 m and 4 m, for ten places 1.4 m
    first, second = a_normal(900, 40.0), a_normal(900, 40.0, moved)
    second.places = second.places.sort_index()
    remembered = {("away", phase, period): normal for phase in PHASES for period, normal in ((1, first), (2, second))}
    # The places keep their numbers in a match. Here they are numbered from the deepest to the highest in both.
    fact = places_fact(Entry("away", 2, 0, 0, 0, 6, places=6), remembered)
    assert (fact["about"], fact["team"], fact["known"], fact["chart"]["kind"]) == ("places", "away", 6, "ten_places")
    was, now = fact["chart"]["with"]["was"], fact["chart"]["with"]["now"]
    assert len(was) == len(now) == 10 and {one["player"] for one in was} == {*NAMES}
    assert {"player": "h1", "at": [-13.0, 5.0]} in was and {"player": "h1", "at": [-3.0, 5.0]} in now
    assert fact["with"]["moved"] == pytest.approx(
        np.mean([math.dist(a["at"], b["at"]) for a, b in zip(was, now)]), abs=0.05)
    assert PLACE_LIMIT * PLACE_FLOOR < fact["without"]["usual"] < fact["with"]["usual"] < 5


def test_nine_players_are_no_ten_places():
    remembered = {("away", phase, period): a_normal(900, 40.0, SPOTS[:number], NAMES[:number])
                  for phase in PHASES for period, number in ((1, 10), (2, 9))}
    fact = places_fact(Entry("away", 2, 0, 0, 0, 6, places=6), remembered)
    assert fact["with"] is fact["without"] is fact["chart"]["with"] is fact["chart"]["without"] is None


def test_the_count():
    scores = {("home", phase): pd.DataFrame({"what": ["width", "hull_area"], "now": [32.24, 611.7], "normal": [39.81, 800.2]},
                                            index=[7000, 8500]) for phase in PHASES}
    row = {"team": "home", "begin": 2400.0, "end": 3060.0, "points": 14, "verdict": "lasting", "with": pd.NA, "without": 7000}
    assert count_fact(row, scores) == {
        "about": "count", "team": "home", "begin": 40, "end": 51, "points": 14, "needed": 9, "lasts": True, "with": None,
        "without": {"what": "width", "name": "Width", "unit": "m", "now": 32.2, "normal": 39.8}, "chart": {"kind": "score"}}
    other = count_fact(row | {"verdict": "open", "with": 8500, "points": 6}, scores)
    assert not other["lasts"] and other["with"] == {"what": "hull_area", "name": "Hull area", "unit": "m²", "now": 612,
                                                    "normal": 800}


def test_an_answer_stays_on_its_side_of_the_edge():
    # 1 is the edge, and above it a team is not as usual. Two digits are enough, but not for 1.0004.
    table = pd.DataFrame({"period": 2, "timestamp": [60.0 * minute for minute in range(30, 36)], "what": "width",
                          "score": [0.994, 0.9996, 1.0, 1.0004, 1.234, math.nan], "now": 41.234, "normal": 50.0,
                          "confidence": "high", "age": [0.04, 60.04, 120.04, 3.0, 4.0, math.nan], "no_decision": None})
    said = as_usual("home", "with", table)
    assert said["score"] == [0.99, 1.0, 1.0, 1.01, 1.23, None] and said["age"] == [0.04, 60.04, 120.04, 3.0, 4.0, None]
    assert said["minute"] == [30, 31, 32, 33, 34, 35] and said["now"][0] == 41.23 and said["no_decision"] == [None] * 6


# ---------------------------------------------------------------- what belongs to a whole change

def test_who_has_to_be_in_view():
    table = a_table([(1200, 1.0), (600, None), (1200, 1.0)], [(600, 1.0)])
    gone = out_of_view(table, 0, 5)                                              # 5 of the 40 minutes that are played
    others = out_of_view(table, 0, 10, column="opponents_missing")
    def share(team, home, away):
        return in_view(Entry(team, 1, 20, 20, 20, 30), {"home": dict.fromkeys(PHASES, home),
                                                        "away": dict.fromkeys(PHASES, away)})
    assert share("home", gone, table) == pytest.approx(35 / 40) and share("away", gone, table) == 1
    assert share("home", others, table) == 1 and share("both", others, table) == pytest.approx(30 / 40)


MOVED, METRIC = [{"player_id": "h1"}], [{"metric": "line_opp_gap"}]


@pytest.mark.parametrize("entry, since", [
    (Entry("home", 2, 0, 0, 0, 6, moves=MOVED), None),             # seen until 38:00: as good as it gets
    (Entry("away", 2, 0, 0, 0, 6, moves=MOVED), 30),
    (Entry("away", 2, 0, 0, 0, 6, places=6), 30),
    (Entry("both", 2, 0, 0, 0, 6, metrics=METRIC), 20),            # here it is the other question: does a team drop back?
    (Entry("home", 2, 0, 0, 0, 6, metrics=METRIC), 20),
    (Entry("away", 2, 0, 0, 0, 6, moves=MOVED, metrics=METRIC), 30),  # one of both is enough
    (Entry("away", 2, 0, 0, 1, 6, moves=MOVED), None),             # not exactly at half-time
    (Entry("away", 1, 20, 20, 20, 26, moves=MOVED), None)])
def test_since_when_nobody_could_have_seen_it(entry, since):
    could = pd.DataFrame({"team": [(8, 20), (0, 40)], "home": [(8, 38), (0, 40)], "away": [(8, 30), (0, 40)]}, index=[1, 2])
    assert unseen_since(entry, could, 47.0) == since


def test_what_nobody_could_have_seen_in_the_whole_half():
    could = pd.DataFrame({"team": [None, (0, 40)], "home": [None, None], "away": [(8, 30), (0, 40)]}, index=[1, 2])
    assert [unseen_since(Entry(team, 2, 0, 0, 0, 6, moves=moves, metrics=metrics), could, 47.0) for team, moves, metrics in (
        ("both", [], METRIC), ("home", MOVED, []), ("away", MOVED, METRIC))] == [0, 0, 30]


def test_what_happens_before_and_after():
    with_ball = a_table([(600, 1.0), (1200, None)], [(600, 1.0)])
    without = a_table([(900, None), (600, 1.0), (300, None)], [(600, None)])
    split = {"with": with_ball, "without": without}
    shots = pd.DataFrame([(1, 300.0, "shot", "home"), (1, 1200.0, "shot", "away"), (1, 1200.2, "shot", "away"),
                          (1, 400.0, "pass", "home"), (2, 100.0, "shot", "home")],
                         columns=["period", "timestamp", "type", "team"])
    won = pd.DataFrame([(1, 100.0, "away"), (1, 1500.0, "away"), (2, 1.0, "home")], columns=["period", "timestamp", "team"])
    # 10 minutes with the ball, and from 15:00 to 25:00 without it. A shot at 20:00 sharp still comes before.
    assert what_happens(split, shots, won, 1, 0, 20) == {
        "play": 15.0, "shots": {"home": 1, "away": 1}, "balls_won": {"home": 0, "away": 1}}
    assert what_happens(split, shots, won, 1, 20, math.inf) == {
        "play": 5.0, "shots": {"home": 0, "away": 1}, "balls_won": {"home": 0, "away": 1}}
    assert what_happens(split, shots, won, 2, 0, math.inf) == {
        "play": 10.0, "shots": {"home": 1, "away": 0}, "balls_won": {"home": 1, "away": 0}}
