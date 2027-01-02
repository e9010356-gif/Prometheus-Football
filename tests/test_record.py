"""The record of a match: its form, whether its charts prove what it says, and its file.

The match is the small one that is made up (small_match.py): everybody knows what changes in it. evidence.py makes the
record, and its own tests are in test_evidence.py.
"""
import copy
import json
import math

import numpy as np
import pytest

import main
from hand_made_record import a_record
from prometheus.record import (FACTS, VERSION, in_lines, load_record, save_record, that_count, two_levels,
                               validate_record)
from small_match import AHEAD, NAME, small_match


def saved(match, folder):
    """The record that main.py saves for a match."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(main, "load", lambda name: match)
        patch.chdir(folder)
        main.main(NAME)
    return load_record(folder / "reports" / f"{NAME}.json")


@pytest.fixture(scope="module")
def whole(tmp_path_factory):
    """The record of the small match."""
    return saved(small_match(), tmp_path_factory.mktemp("small"))


@pytest.fixture
def record(whole):
    """A copy that a test can spoil."""
    return copy.deepcopy(whole)


# ---------------------------------------------------------------- what it says

def test_it_knows_the_whole_match(whole):
    assert [whole[name] for name in ("match", "title", "source", "clubs", "score", "large_change")] == [
        NAME, "small match", None, None, {"home": 0, "away": 1}, {"team": 5, "player": 15}]
    assert whole["halves"][0] == {"period": 1, "minutes": 40.0, "play": 40, "in_view": 40,
                                  "would_see": {"team": [3, 37], "home": [5, 35], "away": [5, 35]}}
    assert [(one["clock"], one["kind"], one["team"], one["score"]["away"]) for one in whole["events"]] == [
        ("25:00", "substitution", "home", 0), ("00:00", "half_time", None, 0), ("10:00", "goal", "away", 1)]


def test_a_change_is_a_list_of_facts_and_every_fact_has_its_chart(whole):
    told = [(change["kind"], change["team"], change["period"], change["minute"],
             [(fact["about"], fact["chart"]["kind"]) for fact in change["facts"]]) for change in whole["changes"]]
    assert told == [
        ("players", "home", 1, 25, [("players", "on_the_pitch")]),
        # The first fact says what has changed: the formation. Then the players who have moved for it.
        ("team", "away", 2, 0, [("places", "ten_places"), ("players", "on_the_pitch")]),
        ("both", "both", 2, 26, [("metric", "over_time")] * 2 + [("count", "score")] * 2)]


def test_who_goes_where(whole):
    alone, formation, _ = whole["changes"]
    move, = alone["facts"][0]["moves"]
    assert (move["player"], move["minute"], move["until"], move["phase"]) == ("h7", 25, None, "without")
    assert move["words"] == "3 m up the pitch" and move["from"] == move["to"] == "middle left"
    # Everything is measured from the centre of the ten, and that goes a tenth of his way with him.
    assert move["now"][0] - move["was"][0] == pytest.approx(0.9 * AHEAD, abs=0.5) and move["meters"] == 3
    assert alone["proofs"] == ["players"] and alone["same_time"] == ["substitution, home (h13 for h3)"]
    # h3 has gone off and h13 has come on. Both are on the chart, each of them once.
    chart = {one["player"]: one for one in alone["facts"][0]["chart"]["players"]}
    assert len(chart) == 11 and chart["h3"]["now"] is None and chart["h13"]["was"] is None
    assert [player for player, one in chart.items() if one["goes"]] == ["h7"]
    assert chart["h13"]["now"]["with"] == pytest.approx(chart["h3"]["was"]["with"], abs=2)
    places, players = formation["facts"]
    assert places["with"]["moved"] > places["with"]["usual"] and places["without"]["moved"] > places["without"]["usual"]
    assert [one["player"] for one in players["moves"]] == ["a2", "a5", "a1", "a8"]
    assert [len(places["chart"][phase][name]) for phase in ("with", "without") for name in ("was", "now")] == [10] * 4


def test_which_team_drops_back_and_what_the_ball_has_to_do_with_it(whole):
    change = whole["changes"][2]
    assert change["farther"] is True and [fact["team"] for fact in change["facts"]] == ["home", "away", "away", "home"]
    for fact in change["facts"][:2]:
        assert (fact["metric"], fact["name"], fact["unit"], fact["until"]) == (
            "line_opp_gap", "Back line to opponents", "m", None)
        for phase in ("with", "without"):
            # It is not because the ball is somewhere else: that would change hardly anything.
            one = fact[phase]
            assert one["now"] - one["was"] > 3 * one["usual"] > 0
            assert abs(one["expected"] - one["was"]) < one["usual"]


def test_before_and_after_a_change(whole):
    # The only shot of the match is the goal at 10:00 of the second half, before the home team has crept back far.
    shots = [(change["before"]["shots"]["away"], change["after"]["shots"]["away"]) for change in whole["changes"]]
    assert shots == [(0, 0), (0, 1), (1, 0)]
    # At half-time the first half comes before. And all of it is played, but for the seconds in which the ball is lost.
    play = [(change["before"]["play"], change["after"]["play"]) for change in whole["changes"]]
    assert play[0] == pytest.approx((25, 15), abs=0.3) and play[1] == pytest.approx((40, 40), abs=0.3)


def test_a_match_that_goes_on(whole, tmp_path):
    # After 20 minutes of the second half the first two changes are known, and nothing else. The moment in which that was
    # is the same as when the match is over.
    match = small_match()
    positions, events = (rows[(rows["period"] == 1) | (rows["timestamp"] <= 1200)]
                         for rows in (match.positions, match.events))
    now = saved(match._replace(positions=positions, events=events), tmp_path)
    assert [half["minutes"] for half in now["halves"]] == [40.0, 20.0]
    assert [(change["team"], change["period"], change["minute"], change["known"]) for change in now["changes"]] == [
        (change["team"], change["period"], change["minute"], change["known"]) for change in whole["changes"][:2]]
    assert all(len(own["minute"]) == 36 + 16 for own in now["as_usual"])       # one answer per minute from 5:00 on


# ---------------------------------------------------------------- the chart proves it

def test_the_numbers_of_a_step_can_be_worked_out_on_paper():
    # Ten minutes with 10 m, and ten with 20 m. The half before had 12 m, which counts for five minutes more.
    chart = {"behind": [0, 20], "with": {"values": [10] * 10 + [20] * 10, "play": [60] * 20,
                                         "before": {"value": 12, "play": 300}}}
    assert two_levels(chart, "with", 10, 10) == pytest.approx(((10 * 10 + 5 * 12) / 15, 20))
    # When something else has changed in this half, not all of its minutes are behind it.
    wild = chart["with"] | {"before": None, "values": [99] * 4 + chart["with"]["values"][4:18] + [99] * 2}
    assert two_levels({"behind": [4, 18], "with": wild}, "with", 10, 10) == pytest.approx((10, 20))
    # Minutes with little play count for little, and those without any for nothing.
    some = chart["with"] | {"before": None, "play": [60] * 9 + [0] + [30] * 5 + [60] * 5,
                            "values": [10] * 9 + [None] + [26] * 5 + [20] * 5}
    assert two_levels({"behind": [0, 20], "with": some}, "with", 10, 10) == pytest.approx((10, 22))
    # A slow change: from minute 5 to minute 15 always one meter more.
    slope = {"values": [10.0] * 5 + [10.5 + minute for minute in range(10)] + [20.0] * 5, "play": [60] * 20, "before": None}
    assert two_levels({"behind": [0, 20], "with": slope}, "with", 5, 15) == pytest.approx((10, 20))


def spoil_the_metric(facts):
    facts[2][0]["with"]["now"] += 1


def spoil_a_minute(facts):
    own = facts[2][0]["chart"]["with"]
    own["values"] = [value and value - 1 for value in own["values"]]


def spoil_a_player(facts):
    facts[0][0]["moves"][0]["now"][0] += 0.1


def lose_a_player(facts):
    facts[1][1]["chart"]["players"] = facts[1][1]["chart"]["players"][1:]


def one_more_player(facts):
    next(one for one in facts[1][1]["chart"]["players"] if not one["goes"])["goes"] = True


def spoil_the_places(facts):
    facts[1][0]["without"]["moved"] += 0.5


def spoil_the_count(facts):
    facts[2][2]["points"] += 30


def end_the_count_too_soon(facts):
    facts[2][2]["end"] = facts[2][2]["begin"]


@pytest.mark.parametrize("spoil, chart", [
    (spoil_the_metric, "change 3: the chart over_time"), (spoil_a_minute, "change 3: the chart over_time"),
    (spoil_a_player, "change 1: the chart on_the_pitch"), (lose_a_player, "change 2: the chart on_the_pitch"),
    (one_more_player, "change 2: the chart on_the_pitch"), (spoil_the_places, "change 2: the chart ten_places"),
    (spoil_the_count, "change 3: the chart score"), (end_the_count_too_soon, "change 3: the chart score")])
def test_what_the_chart_does_not_show_is_refused(record, spoil, chart):
    validate_record(record)
    spoil([change["facts"] for change in record["changes"]])
    with pytest.raises(ValueError, match=f"{chart} does not show what is said"):
        validate_record(record)


def test_the_count_only_counts_its_own_kind(record):
    # The same answers do not prove that the game is played in another place.
    record["changes"][2]["kind"] = "game"
    with pytest.raises(ValueError, match="change 3: the chart score"):
        validate_record(record)


def test_what_was_not_played_has_to_prove_nothing(record):
    for change in record["changes"]:
        for fact in change["facts"]:
            if fact["about"] in ("metric", "places", "count"):
                fact["with"] = None
    record["changes"][1]["facts"][0]["chart"]["with"] = None
    validate_record(record)


def test_the_points_of_a_count_are_exactly_its_answers():
    record = a_record()                                                           # made up (hand_made_record.py)
    validate_record(record)
    change = record["changes"][2]
    fact, (with_ball, without) = change["facts"][1], record["as_usual"]
    # At 32:00 nobody has played since 31:00, at 33:00 it is for another reason, and at 20:00 it was before that. The ones of
    # the first half belong to another half, although their minutes are in there.
    assert that_count(fact, change, record["as_usual"]) == {"with": [30, 31], "without": [34, 35, 36]}
    for points in (4, 6):
        with pytest.raises(ValueError, match="change 3: the chart score"):
            validate_record(record | {"changes": [*record["changes"][:2], change | {"facts": [fact | {"points": points}]}]})
    # With a second of play between 31:00 and 32:00 there is something new in that answer.
    with_ball["age"][with_ball["minute"].index(32)] = 69.0
    assert that_count(fact, change, record["as_usual"])["with"] == [30, 31, 32]
    # Exactly on the edge is still as usual. And for another kind of change the other reasons count.
    without["score"][without["minute"].index(36)] = 1.0
    assert that_count(fact, change, record["as_usual"])["without"] == [34, 35]
    assert that_count(fact, change | {"kind": "game"}, record["as_usual"]) == {"with": [33], "without": []}
    assert that_count(fact | {"team": "away"}, change, record["as_usual"]) == {}


# ---------------------------------------------------------------- the form

@pytest.mark.parametrize("where, value, problem", [
    (["version"], 99, "version is 99"),
    (["match"], None, "match is None, and not a text"),
    (["clubs"], {"home": "A"}, "clubs needs exactly these parts: home, away"),
    (["score"], {"away": 1, "home": 0}, "score needs exactly these parts: home, away"),
    (["score", "home"], True, "home is True, and not a whole number"),
    (["halves", 1, "play"], 21.5, r"halves\[1\].play is 21.5, and not a whole number"),
    (["halves", 1, "minutes"], "40", "minutes is '40', and not a number"),
    (["halves", 1, "minutes"], math.nan, "minutes is nan, and not a number"),
    (["changes"], {}, "changes has to be a list"),
    (["changes", 0, "kind"], "formation", "kind is 'formation'. It has to be one of these: both, game, players, team"),
    (["changes", 0, "team"], [], r"team is \[\]. It has to be one of these"),
    (["changes", 2, "farther"], 1, "farther is 1, and not true or false"),
    (["changes", 0, "facts", 0], "h7 moves", "about is None. It has to be one of these: count, metric, places, players"),
    (["changes", 0, "facts", 0, "about"], "places", r"changes\[0\].facts\[0\] needs exactly these parts: about, team, known"),
    (["changes", 0, "facts"], [], "change 1 has no fact"),
    (["changes", 0, "earliest"], 26, "change 1 has to be between its earliest and its latest minute"),
    (["changes", 0, "period"], 2, "the changes have to be in time order"),
    (["as_usual", 0, "what", 30], "speed", r"what\[30\] is 'speed'"),
])
def test_another_form_is_refused(record, where, value, problem):
    *path, last = where
    part = record
    for step in path:
        part = part[step]
    part[last] = value
    with pytest.raises(ValueError, match=problem):
        validate_record(record)


def test_something_more_or_something_less_is_refused(record):
    with pytest.raises(ValueError, match="record needs exactly these parts"):
        validate_record(record | {"comment": "the coach was angry"})
    del record["changes"][0]["same_time"]
    with pytest.raises(ValueError, match=r"changes\[0\] needs exactly these parts"):
        validate_record(record)


def test_every_fact_has_one_kind_of_chart():
    assert {about: form["chart"]["kind"] for about, form in FACTS.items()} == {
        "places": {"ten_places"}, "metric": {"over_time"}, "players": {"on_the_pitch"}, "count": {"score"}}


# ---------------------------------------------------------------- the file

def test_the_file(record, tmp_path):
    path = tmp_path / "new" / "one.json"
    save_record(path, record)
    assert load_record(path) == record
    # Everybody can read it: names with their own letters, one change after the other, and no endless lines of parts.
    record["clubs"] = {"home": "Düsseldorf", "away": "Nürnberg"}
    save_record(path, record)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert ' "clubs": {"home": "Düsseldorf", "away": "Nürnberg"},' in lines and 200 < len(lines) < 600
    assert json.loads("\n".join(lines)) == record


def test_a_wrong_record_is_neither_written_nor_read(record, tmp_path):
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    save_record(good, record)
    record["changes"][0]["facts"][0]["moves"][0]["was"][0] += 5
    with pytest.raises(ValueError, match="does not show"):
        save_record(bad, record)
    assert not bad.exists()
    bad.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="does not show"):
        load_record(bad)
    bad.write_text(json.dumps(record | {"version": VERSION + 1}), encoding="utf-8")
    with pytest.raises(ValueError, match=f"format {VERSION + 1}, but this program reads format {VERSION}"):
        load_record(bad)


def test_short_parts_stay_in_one_line():
    value = {"a": [1, 2], "b": {"c": None, "d": "é"}, "e": list(range(30)), "f": []}
    assert in_lines(value) == json.dumps(value, ensure_ascii=False)
    assert in_lines(value, width=30) == (
        '{\n "a": [1, 2],\n "b": {"c": null, "d": "é"},\n "e": ' + json.dumps(list(range(30))) + ',\n "f": []\n}')
    assert in_lines([{"a": [1]}, {"b": [2]}], width=12) == '[\n {"a": [1]},\n {"b": [2]}\n]'
    with pytest.raises(ValueError):
        in_lines({"a": np.nan})
