"""One list of all changes: which of them belong together, how sure that is, and when a live match knows it.

Most tests write down by hand what the three rules have found. The last ones play a small match.
"""
import numpy as np
import pandas as pd
import pytest

from hand_made import NAMES, SPOTS, swapped
from prometheus.change_list import CLOSE, LATE, LENGTH, SURE, Entry, all_changes, one_list
from prometheus.changes import BETWEEN, NEAR, PLAYER_PRICE, PRICE, team_changes
from prometheus.deviation import deviation
from prometheus.half_time import new_places
from prometheus.lasting import LASTS, PHASES
from prometheus.normal_profile import MINUTE_NOISE
from test_changes import a_whole_match, h3_goes_ahead, happens

MOVES = ["team", "player_id", "period", "minute", "strength", "known"]
LEVELS = {"was_with": 10.0, "now_with": 15.0, "was_without": 10.0, "now_without": 15.0}
CHANGES = ["team", "kind", "period", "minute", "earliest", "latest", "begin", "end", "strength", "metric", "also", "known",
           *LEVELS]
COUNTED = ["team", "kind", "period", "begin", "points", "verdict", "known", "about"]


def the_list(moves=(), changes=(), counted=(), places=None):
    """one_list() of rows that are written as short as possible.

    moves:   (player, minute)                   changes: (metric, minute, earliest, latest)
    counted: (first point in minutes, about)    Whatever is not told is a clear change of the home team in the 1st half
    """
    def table(rows, columns, short, usual):
        return pd.DataFrame([usual | (row if isinstance(row, dict) else dict(zip(short, row))) for row in rows],
                            columns=columns)

    usual = {"team": "home", "period": 1, "strength": 200.0, "known": 45}
    counted = [one if isinstance(one, dict) else (60 * one[0], *one[1:]) for one in counted]
    changes = table(changes, CHANGES, ["metric", "minute", "earliest", "latest"],
                    usual | LEVELS | {"kind": "team", "also": []})
    steps = {when: changes[when].astype(float).fillna(changes["minute"]) for when in ("begin", "end")}
    return one_list(
        changes.assign(**steps), table(moves, MOVES, ["player_id", "minute"], usual),
        table(counted, COUNTED, ["begin", "about", "verdict", "points", "kind"],
              usual | {"kind": "team", "verdict": "lasting", "points": LASTS, "known": 2600}), places or {})


def short(entries):
    """What an entry is made of: (minute, earliest, latest), the players, the metrics, and the first points."""
    return [((one.minute, one.earliest, one.latest), [move["player_id"] for move in one.moves],
             [change["metric"] for change in one.metrics], [count["begin"] / 60 for count in one.counted])
            for one in entries]


# ---------------------------------------------------------------- what belongs together

def test_nothing_has_changed():
    assert the_list() == []


def test_teammates_who_move_at_the_same_time_are_one_change():
    assert NEAR == 2
    found = the_list([("a", 20), ("b", 22), ("c", 24), ("d", 27)])   # at most two minutes from one to the next
    assert short(found) == [((20, 20, 24), ["a", "b", "c"], [], []), ((27, 27, 27), ["d"], [], [])]
    assert [one.kind for one in found] == ["players", "players"]
    # The clearest one says when it was, and of two in the same minute he comes first.
    a, b, c = ({"player_id": name, "minute": minute, "strength": strength}
               for name, minute, strength in (("a", 20, 100), ("b", 22, 120), ("c", 22, 300)))
    assert short(the_list([a, b, c])) == [((22, 20, 22), ["a", "c", "b"], [], [])]
    # Not the opponents, and not somebody in the other half.
    apart = the_list([("a", 20), {"player_id": "b", "minute": 20, "team": "away"},
                      {"player_id": "c", "minute": 20, "period": 2}])
    assert [(one.period, one.team, one.moves[0]["player_id"]) for one in apart] == [
        (1, "away", "b"), (1, "home", "a"), (2, "home", "c")]


def test_the_metrics_change_with_the_players():
    assert CLOSE == 5
    found, = the_list([("a", 32), ("b", 34)], [("width", 35, 21, 38)])
    assert short([found]) == [((32, 32, 34), ["a", "b"], ["width"], [])]   # the players know better when it was
    assert found.kind == "team"
    # Its best moment is too far away: nobody knows whether it belongs to them.
    assert len(the_list([("a", 32)], [("width", 37, 21, 38)])) == 1
    assert short(the_list([("a", 32)], [("width", 38, 21, 39)])) == [((32, 32, 32), ["a"], [], []),
                                                                     ((38, 21, 39), [], ["width"], [])]
    # It is near, but it cannot have been in the same minute.
    assert len(the_list([("a", 32)], [("width", 35, 33, 38)])) == 2
    assert len(the_list([("a", 32)], [("width", 30, 25, 31)])) == 2
    # Two changes of the players: it goes with the nearer one. And two of the metrics are never one entry.
    assert [len(one.metrics) for one in the_list([("a", 30), ("b", 36)], [("width", 35, 21, 38)])] == [0, 1]
    assert [len(one.metrics) for one in the_list([("a", 20)], [("width", 19, 15, 21), ("depth", 22, 20, 24)])] == [1, 1]


def test_where_the_game_is_played_is_another_matter():
    moved = {"metric": "line_height", "minute": 32, "earliest": 30, "latest": 34, "kind": "game"}
    found = the_list([("a", 32)], [moved], [(33, {"line_height"}, "lasting", 9, "game"), (33, {"width", "places"})])
    assert [(one.kind, short([one])[0][1:]) for one in found] == [
        ("team", (["a"], [], [33])), ("game", ([], ["line_height"], [33]))]


def test_what_lasts_goes_with_a_change_of_the_same_kind():
    moved = {"metric": "line_height", "minute": 32, "earliest": 31, "latest": 34, "kind": "game"}
    # The game has moved after the players did. The team is not as usual because of the players.
    found = the_list([("a", 30)], [moved], [(33, {"width", "places"})])
    assert [(one.kind, len(one.counted)) for one in found] == [("team", 1), ("game", 0)]
    # And a narrower team is no reason why the game is played elsewhere.
    found = the_list(changes=[("width", 32, 31, 34)], counted=[(33, {"line_height"}, "lasting", 9, "game")])
    assert sorted((one.kind, len(one.counted)) for one in found) == [("game", 1), ("team", 0)]


def counts_of(entries):
    """The first points of the counts that belong to each entry."""
    return [one[3] for one in short(entries)]


def test_what_lasts_belongs_to_the_last_change_before_it():
    width, depth = ("width", 16, 8, 34), ("depth", 38, 37, 39)
    assert counts_of(the_list(changes=[width], counted=[(40, {"hull_area"})])) == [[40]]
    assert counts_of(the_list(changes=[width, depth], counted=[(40, {"hull_area"})])) == [[], [40]]
    # But when it is the width that is not as usual, nobody has to guess.
    assert counts_of(the_list(changes=[width, depth], counted=[(40, {"width"})])) == [[40], []]
    also = {"metric": "width", "minute": 16, "earliest": 8, "latest": 34, "also": ["hull_area"]}
    assert counts_of(the_list(changes=[also, depth], counted=[(40, {"hull_area"})])) == [[40], []]
    # A change cannot be the reason for what has been there before it.
    assert len(the_list([("a", 20)], counted=[(20, {"places"})])) == 2


def test_the_same_change_is_told_once_however_late_the_count_comes():
    # A usual minute takes all points away, and then the count begins again. The normal of this half does not change any
    # more, so a team that is narrower since 10:00 is not as usual for the rest of it, again and again.
    width = ("width", 10, 9, 11)
    assert counts_of(the_list(changes=[width], counted=[(14, {"width"}), (30, {"width"}), (41, {"width"})])) == [
        [14, 30, 41]]
    assert counts_of(the_list([("a", 10)], counted=[(14, {"places"}), (41, {"places", "depth"})])) == [[14, 41]]
    moved = {"metric": "line_height", "minute": 10, "earliest": 9, "latest": 11, "kind": "game"}
    assert counts_of(the_list(changes=[moved], counted=[(41, {"line_height"}, "lasting", 9, "game")])) == [[41]]
    # Another metric may have changed with it. That should show soon, but not for ever.
    assert LATE == 10
    assert counts_of(the_list(changes=[width], counted=[(21, {"depth"})])) == [[21]]
    late = the_list(changes=[width], counted=[(22, {"depth"})])
    assert short(late)[1] == ((19.5, 17, 22), [], [], [22]) and [one.kind for one in late] == ["team", "team"]
    # And the places of the players never have to do with a metric alone.
    assert counts_of(the_list(changes=[width], counted=[(14, {"places"})])) == [[], [14]]


def test_a_slow_change_goes_on_for_longer_than_its_best_moment():
    slow = {"minute": 32, "earliest": 30, "latest": 34, "begin": 15, "end": 49}
    width = slow | {"metric": "width"}
    # The team is not as usual long before the middle of the change, and so it is a part of it.
    assert counts_of(the_list(changes=[width], counted=[(20, {"width"}), (30, {"width"})])) == [[20, 30]]
    assert counts_of(the_list([("a", 32)], [width], [(20, {"width"})])) == [[20]]
    assert counts_of(the_list(changes=[width], counted=[(15, {"width"})])) == [[15], []]
    # A player who moves in the meantime may belong to it, when his moment is near its middle.
    assert [len(the_list([("a", minute)], [width])) for minute in (26, 27, 37, 38)] == [2, 1, 1, 2]
    # One team sees a step, the other one a slope. And the team that becomes longer little by little explains both.
    step = {"minute": 20, "earliest": 18, "latest": 22, "begin": 20, "end": 20}
    gaps = [gap("home", 32) | slow, gap("away", 20) | step]
    assert [len(one.metrics) for one in the_list(changes=gaps)] == [2]
    assert [one.team for one in the_list(changes=[gaps[1], slow | {"metric": "depth"}])] == ["home"]
    assert [one.team for one in the_list(changes=[gaps[1], slow | {"metric": "depth", "begin": 23}])] == ["both", "home"]


def test_the_count_says_why():
    # The metrics are not as usual since 40:00. A forward who has dropped at 33:00 is no reason, but the width is.
    moves, changes = [("a", 33)], [("width", 16, 8, 34)]
    for about, belongs_to in (({"depth"}, "width"), ({"places"}, "a"), ({"depth", "places"}, "a")):
        entries = the_list(moves, changes, [(40, about)])
        one, = (one for one in entries if one.counted)
        assert [part.get("metric", part.get("player_id")) for part in one.moves + one.metrics] == [belongs_to]


def test_the_half_was_over_before_it_could_last():
    # Then it is told, but it proves nothing. And with few points, or without any change before it, it is not even told.
    entry, = the_list([("a", 40)], counted=[(43, {"places"}, "open", 5)])
    assert len(entry.counted) == 1 and not entry.lasts and entry.kind == "players"
    assert the_list([("a", 40)], counted=[(43, {"places"}, "open", 4)])[0].counted == []
    assert the_list([("a", 40)], counted=[(43, {"places"}, "temporary", 8)])[0].counted == []
    assert the_list(counted=[(43, {"places"}, "open", 8)]) == []


def test_half_time():
    moves = [{"player_id": name, "minute": minute, "period": 2} for name, minute in (("a", 0), ("b", 1), ("c", 5))]
    found = the_list(moves, places={"home": 6})
    assert short(found) == [((0, 0, 1), ["a", "b"], [], []), ((5, 5, 5), ["c"], [], [])]
    assert [one.places for one in found] == [6, None] and [one.kind for one in found] == ["team", "players"]
    # Nobody alone is clear enough, but the team stands in another way.
    alone, = the_list(places={"away": 9})
    assert (alone.team, alone.period, alone.minute, alone.known, alone.kind) == ("away", 2, 0, 9, "team")
    # When its places are not as usual in these minutes, this is why.
    count = {"begin": 360, "about": {"places"}, "period": 2, "team": "away"}
    rows = pd.DataFrame([{"kind": "team", "points": 9, "verdict": "lasting", "known": 700} | count])
    both, = one_list(*(pd.DataFrame(columns=columns) for columns in (CHANGES, MOVES)), rows, {"away": 9})
    assert (both.places, len(both.counted), both.confidence) == (9, 1, "high")
    # A metric that may have changed at half-time goes with it.
    width = {"metric": "width", "minute": 3, "earliest": 0, "latest": 8, "period": 2}
    assert len(the_list(moves[:2], [width], places={"home": 6})) == 1
    assert len(the_list(moves[:1], [width | {"earliest": 1}], places={"home": 6})) == 2


# ---------------------------------------------------------------- what both teams see

def gap(team, minute, strength=100.0, closer=False, **more):
    """The gap from the back line of this team to the opponents has changed, by default from 10 to 15 m."""
    levels = {name: 25.0 - meters for name, meters in LEVELS.items()} if closer else {}
    return {"team": team, "kind": "both", "metric": BETWEEN, "minute": minute, "earliest": minute - 1,
            "latest": minute + 1, "strength": strength} | levels | more


def test_a_gap_between_the_teams_is_a_change_of_both():
    # One of the two has dropped back. Both of them see it, and nobody can tell whose doing it is.
    both, = the_list(changes=[gap("home", 20, 50, known=31), gap("away", 21, 80, known=28)])
    assert (both.team, both.kind, both.minute, both.known, both.farther) == ("both", "both", 21, 28, True)
    assert [one["team"] for one in both.metrics] == ["away", "home"]                  # the clearer one comes first
    # One of them alone does not know more.
    alone, = the_list(changes=[gap("away", 20, closer=True)])
    assert (alone.team, alone.kind, alone.farther, [one["team"] for one in alone.metrics]) == (
        "both", "both", False, ["away"])
    # Hardly any play with the ball: then the other phase says whether it is larger now.
    assert the_list(changes=[gap("home", 20, was_with=np.nan, now_with=np.nan)])[0].farther
    # Two gaps are the same one when they are at the same time, and both become larger or both smaller.
    for other in (gap("away", 23), gap("away", 20, closer=True), gap("away", 20, period=2), gap("home", 21)):
        assert [one.team for one in the_list(changes=[gap("home", 20), other])] == ["both", "both"]
    # Each of them has one partner only.
    assert [len(one.metrics) for one in the_list(changes=[gap("home", 20, 90), gap("away", 21), gap("home", 22)])] == [1, 2]


def test_a_team_that_becomes_longer_at_the_same_time_has_changed_the_gap():
    assert LENGTH == {"depth", "def_mid_gap", "mid_att_gap"}
    gaps = [gap("home", 20, 50, known=31), gap("away", 21, 80, known=28)]
    own = {"metric": "def_mid_gap", "minute": 27, "earliest": 18, "latest": 36, "known": 35}
    # The opponents see it, too, and that is not told again. But they may have been the first to see it.
    one, = the_list(changes=[own, *gaps])
    assert (one.team, one.kind, one.minute, one.latest, one.known) == ("home", "team", 27, 36, 28)
    assert [(row["team"], row["metric"]) for row in one.metrics] == [("home", "def_mid_gap"), ("home", BETWEEN)]
    assert len(the_list(changes=[own | {"metric": "width", "also": ["depth"]}, *gaps])) == 1
    # Whatever is clearer says when it was. But when somebody goes to another place, he does.
    vague = own | {"strength": 40.0}
    one, = the_list(changes=[vague, *gaps])
    assert (one.minute, one.latest, [row["metric"] for row in one.metrics]) == (20, 21, [BETWEEN, "def_mid_gap"])
    assert the_list([("a", 25)], [vague, *gaps])[0].minute == 25
    assert the_list(changes=[own, gaps[1]])[0].known == 28
    # A narrower team is no reason for it, and a longer one at another time is not, either.
    for other in (own | {"metric": "width"}, own | {"minute": 26, "earliest": 25, "latest": 27},
                  own | {"period": 2}):
        assert sorted(one.team for one in the_list(changes=[other, *gaps])) == ["both", "home"]
    # When both teams become longer, everybody has a change of his own.
    found = the_list(changes=[own, own | {"team": "away"}, *gaps])
    assert [(one.team, len(one.metrics)) for one in found] == [("away", 2), ("home", 2)]


def test_players_who_move_do_not_explain_the_gap_but_a_new_formation_does():
    gaps = [gap(team, 1, period=2) for team in ("home", "away")]
    players = [{"player_id": "a", "minute": 0, "period": 2}]
    assert [one.team for one in the_list(players, gaps)] == ["home", "both"]
    for known in (players, []):                              # with a player who is sure to have moved, and without any
        formation, = the_list(known, gaps, places={"home": 6})
        assert (formation.team, formation.places, len(formation.metrics)) == ("home", 6, 1)
        assert (formation.minute, formation.earliest, formation.latest) == (0, 0, 0)


def test_what_the_count_says_about_the_gap():
    # Both teams are not as usual any more, and that is told with the change.
    rows = [{"begin": 24 * 60, "about": {BETWEEN: True}, "team": team, "known": 60 * known}
            for team, known in (("home", 34), ("away", 33))]
    both, = the_list(changes=[gap("home", 20), gap("away", 20)], counted=rows)
    assert len(both.counted) == 2 and both.lasts and both.confidence == "high" and both.known == 33
    # When only the count has seen it, it is the same.
    only, = the_list(counted=rows)
    assert (only.team, only.kind, only.farther, only.known, len(only.counted)) == ("both", "both", True, 33, 2)
    closer, = the_list(counted=[rows[0] | {"about": {BETWEEN: False}}])
    assert (closer.team, closer.farther) == ("both", False)
    # When one team explains it, the count of the other one says nothing new.
    own = {"metric": "depth", "minute": 20, "earliest": 18, "latest": 22}
    home, = the_list(changes=[own, gap("home", 20), gap("away", 20)], counted=rows)
    assert (home.team, [one["team"] for one in home.counted]) == ("home", ["home"])
    # But when the places of the other one are not as usual, either, that is its own affair.
    found = the_list(changes=[own, gap("home", 20), gap("away", 20)], counted=[
        rows[0], rows[1] | {"about": {BETWEEN: True, "places": True}}])
    assert [(one.team, len(one.counted)) for one in found] == [("home", 1), ("away", 1)]


# ---------------------------------------------------------------- how sure is that?

def an_entry(moves=(), metrics=(), counted=(), places=None):
    """An entry with so clear moves and metrics, and these verdicts of the count."""
    return Entry("home", 1, 20, 20, 20, 25, [{"strength": one} for one in moves],
                 [{"strength": one, "kind": "team"} for one in metrics],
                 [{"verdict": one, "kind": "team"} for one in counted], places)


@pytest.mark.parametrize("parts, sure", [
    (dict(moves=[PLAYER_PRICE + 1]), "medium"),                      # one player, just clear enough
    (dict(moves=[SURE * PLAYER_PRICE + 1]), "high"),                 # one player, far clearer than that
    (dict(moves=[60, PLAYER_PRICE + 1]), "high"),                    # and a teammate beside him
    (dict(moves=[60, PLAYER_PRICE - 1]), "medium"),                  # two who both need help
    (dict(metrics=[PRICE + 1]), "medium"),
    (dict(metrics=[SURE * PRICE + 1]), "high"),
    (dict(counted=["lasting"]), "medium"),
    (dict(metrics=[PRICE + 1], counted=["lasting"]), "high"),        # two rules agree
    (dict(metrics=[PRICE + 1], counted=["open"]), "medium"),
    (dict(moves=[60], metrics=[PRICE + 1]), "high"),
    (dict(places=6), "medium"),
    (dict(places=6, moves=[60]), "high")])
def test_two_proofs_or_a_very_clear_one(parts, sure):
    assert SURE == 1.5 and an_entry(**parts).confidence == sure


def test_a_live_match_has_known_it_by_the_first_of_the_rules():
    moves = [{"player_id": "a", "minute": 30, "known": 41}, {"player_id": "b", "minute": 31, "known": 38}]
    width = {"metric": "width", "minute": 32, "earliest": 28, "latest": 36, "known": np.nan}
    entry, = the_list(moves, [width])
    assert entry.known == 38
    entry, = the_list(moves, [width | {"known": 37}], [(33, {"width"})])
    assert entry.known == 37
    entry, = the_list(moves, [], [(33, {"places"})], {})
    assert entry.known == 38
    assert the_list(counted=[(33, {"places"})])[0].known == pytest.approx(2600 / 60)


# ---------------------------------------------------------------- a small match

OUTWARDS = SPOTS + np.sign(SPOTS) * [0, 8]  # everybody 8 m farther away from the middle


def play(minutes_of_the_second_half=40):
    """A home team that changes three times. Returns (phases, seen), as far as the match has been played.

    At 30:00 of the first half h3 and h8 swap their places. Since half-time everybody stands 8 m farther outside, and
    h3 and h8 are back. And from 20:00 of the second half on another metric is not what it was.
    """
    seen, phases = a_whole_match([(30, SPOTS, NAMES), (10, SPOTS, swapped("h3", "h8"))], [(40, OUTWARDS, NAMES)])
    for phase, table in phases["home"].items():
        late = (table["period"] == 2) & (table["timestamp"] > 1200)
        table.loc[late, "mid_att_gap"] += 3 * MINUTE_NOISE[phase]["mid_att_gap"]

    def so_far(rows):
        return rows[(rows["period"] == 1) | (rows["timestamp"] <= 60 * minutes_of_the_second_half)]

    return {"home": {phase: so_far(table) for phase, table in phases["home"].items()}}, {
        key: so_far(rows) for key, rows in seen.items()}


def list_of(phases, seen):
    places = new_places(phases, seen)
    scores = {(team, phase): deviation(phases[team][phase], rows, phase, new_places=places.get(team))
              for (team, phase), rows in seen.items()}
    entries = all_changes(phases, seen, scores, None)
    parts = [(one.kind, one.period, one.minute, sorted(move["player_id"] for move in one.moves),
              [change["metric"] for change in one.metrics], one.lasts) for one in entries]
    return parts, [one.known for one in entries]


def test_a_match_with_three_changes():
    entries, known = list_of(*play())
    assert entries == [("players", 1, 30, ["h3", "h8"], [], False),
                       ("team", 2, 0, sorted(NAMES), [], False),
                       ("team", 2, 20, [], ["mid_att_gap"], True)]
    assert known[0] in range(33, 37) and known[1] == 3 and known[2] in range(23, 27)


@pytest.mark.parametrize("meters, larger", [(0, True), (6, False)])
def test_the_count_says_what_is_larger_than_normal(meters, larger):
    phases, seen = play()
    for phase, table in phases["home"].items():
        late = (table["period"] == 2) & (table["timestamp"] > 1200)
        table.loc[late, "mid_att_gap"] -= meters * MINUTE_NOISE[phase]["mid_att_gap"]
    scores = {("home", phase): deviation(phases["home"][phase], seen["home", phase], phase) for phase in PHASES}
    assert [one["about"] for one in all_changes(phases, seen, scores, None)[-1].counted] == [{"mid_att_gap": larger}]


def test_a_live_match_has_the_same_list_as_soon_as_it_knows():
    everything, known = list_of(*play())
    for minute in (3, 5, int(known[2]) - 1, int(known[2])):
        entries, now = list_of(*play(minute))
        count = 2 + (minute >= known[2])
        assert [entry[1:3] for entry in entries] == [entry[1:3] for entry in everything[:count]]
        assert now == known[:count]
        assert entries[1][0] == ("players" if minute == 3 else "team")   # the team is asked from minute 5 on


def test_a_live_match_also_remembers_the_first_half():
    # A metric that is another one since half-time. The second half alone does not know what it was.
    seen, phases = a_whole_match([(40, SPOTS, NAMES)], [(40, SPOTS, NAMES)])
    for phase, table in phases["home"].items():
        table.loc[table["period"] == 2, "mid_att_gap"] += 3 * MINUTE_NOISE[phase]["mid_att_gap"]
    (entry,), (known,) = list_of(phases, seen)
    assert entry[1:3] == (2, 0) and entry[4] == ["mid_att_gap"] and known in range(3, 8)


def test_a_live_match_knows_a_slow_change_before_it_is_over():
    seen, phases = a_whole_match([(40, SPOTS, NAMES)], [(40, SPOTS, NAMES)])
    for phase, table in phases["home"].items():
        way = np.clip((table["timestamp"] / 60 - 5) / 35, 0, 1).where(table["period"] == 2, 0)
        table["mid_att_gap"] += 9 * MINUTE_NOISE[phase]["mid_att_gap"] * way
    (slow,), (known,) = list_of(phases, seen)
    # At the end everybody sees that it took most of the half, and that its middle was at about 20:00. A live match has
    # found a change of this metric before, with an earlier middle.
    assert slow[1] == 2 and 15 < slow[2] < 24
    assert known == first_seen(phases)


def first_seen(phases):
    """The first minute of the second half in which the rule for the metrics finds something, when no more is played."""
    return next(minute for minute in range(1, 41) if (team_changes({"home": {
        phase: table[(table["period"] == 1) | (table["timestamp"] <= 60 * minute)]
        for phase, table in phases["home"].items()}})["period"] == 2).any())


def test_a_live_match_remembers_what_a_metric_was_since_its_last_change():
    # It becomes larger in the middle of the first half, and at half-time it goes back.
    seen, phases = a_whole_match([(40, SPOTS, NAMES)], [(40, SPOTS, NAMES)])
    for phase, table in phases["home"].items():
        larger = (table["period"] == 1) & (table["timestamp"] > 1200)
        table.loc[larger, "mid_att_gap"] += 2 * MINUTE_NOISE[phase]["mid_att_gap"]
    (there, back), known = list_of(phases, seen)
    assert there[1:3] == (1, 20) and back[1:3] == (2, 0)

    assert known[1] == first_seen(phases)


def test_a_live_match_remembers_a_move_that_needed_an_event():
    # h3 goes 2.5 m ahead after 20 minutes. That only counts because of a substitution. At half-time he goes back.
    ahead = SPOTS + np.where(np.arange(10) == 2, 2.5, 0)[:, None] * [1, 0]
    seen, phases = a_whole_match([(20, SPOTS, NAMES), (20, ahead, NAMES)], [(40, SPOTS, NAMES)])
    scores = {(team, phase): deviation(phases[team][phase], rows, phase) for (team, phase), rows in seen.items()}
    there, back = all_changes(phases, seen, scores, happens(1210), {})
    assert (there.period, there.minute) == (1, 20) and (back.period, back.minute) == (2, 0)
    assert there.known in range(21, 41) and back.known in range(3, 41)


def test_who_needs_the_help_of_the_team_is_known_when_the_team_is():
    seen, phases = h3_goes_ahead(1.8)
    scores = {(team, phase): deviation(phases[team][phase], rows, phase) for (team, phase), rows in seen.items()}
    early, late = (all_changes(phases, seen, scores, None, {"home": minute})[0].moves[0]["known"] for minute in (5, 35))
    assert early in range(28, 35) and late == 35


def test_with_the_table_of_the_places_nobody_is_asked_again():
    phases, seen = play()
    scores = {("home", phase): deviation(phases["home"][phase], seen["home", phase], phase) for phase in PHASES}
    found = [[one.places for one in all_changes(phases, seen, scores, None, places)]
             for places in (None, {}, {"home": 7})]
    assert found == [[None, 5, None], [None, None, None], [None, 7, None]]
