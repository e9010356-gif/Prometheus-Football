"""When would a change be in the list? Small halves whose answers can be worked out on paper.

In every minute a team has the ball for 30 s, and is without it for the other 30 s, as in test_changes.py.
"""
import numpy as np
import pandas as pd
import pytest

from hand_made import a_table, out_of_view, players
from prometheus.changes import PLAYER_NOISE, PLAYER_PRICE, PRICE, TABLE, team_changes
from prometheus.lasting import PHASES
from prometheus.normal_profile import MINUTE_NOISE
from prometheus.schema import TEAMS
from prometheus.sight import DROP, TWICE, WAY, from_when_to_when, how_clear, of_a_player, of_a_team, sight
from prometheus.steps import SHORTEST


def a_match(*minutes, change=0.0):
    """phases and seen for two teams that never change, but for the gap between them: `change` meters more in the last half
    of the first half. minutes: how long each half is"""
    phases, seen = {team: {} for team in TEAMS}, {}
    for phase in PHASES:
        turns = [(30, 0), (30, None)] if phase == "with" else [(30, None), (30, 0)]
        table = a_table(*[turns * length for length in minutes])
        late = (table["period"] == 1) & (table["timestamp"] > 30 * minutes[0])
        table["line_opp_gap"] += change * late
        rows = [players(60 * length, period=half) for half, length in enumerate(minutes, start=1)]
        rows = pd.concat(rows, ignore_index=True)
        second = (rows["timestamp"] - 1) % 60
        rows = rows[second < 30 if phase == "with" else second >= 30].reset_index(drop=True)
        for team in TEAMS:
            phases[team][phase], seen[team, phase] = table, rows
    return phases, seen


def worth(before, after, distances):
    """A step on paper: distance² · before · after / (before + after) for every column. Minutes of play in each phase."""
    return (np.square(distances) * before * after / (before + after)).sum()


GAP = np.array([DROP / MINUTE_NOISE[phase]["line_opp_gap"] for phase in PHASES])


def test_how_clear_a_change_would_be():
    clear = how_clear(np.full((40, 2), 0.5), np.array([3.0, 4.0]), price=50)
    assert len(clear) == 41 and clear[20] == pytest.approx(worth(10, 10, [3, 4]) / 50) == pytest.approx(2.5)
    assert clear[10] == pytest.approx(worth(5, 15, [3, 4]) / 50) == clear[30]       # as much before it as after it
    # What is over sooner than SHORTEST minutes is no change, at both ends.
    assert SHORTEST == 3 and np.flatnonzero(clear).tolist() == [*range(3, 38)]
    # With something remembered of the half before it can be the first minute, too.
    clear = how_clear(np.full((40, 2), 0.5), np.array([3.0, 4.0]), 50, remembered=np.array([4.0, 2.0]))
    assert clear[0] == pytest.approx((9 * 4 * 20 / 24 + 16 * 2 * 20 / 22) / 50) and clear[38:].tolist() == [0, 0, 0]
    assert how_clear(np.zeros((40, 2)), np.ones(2), 50).tolist() == [0] * 41        # nothing in view
    assert how_clear(np.zeros((2, 2)), np.ones(2), 50).tolist() == [0] * 3


def test_from_when_to_when():
    assert TWICE == 2 and from_when_to_when(np.array([0, 1.9, 2, 5, 3, 1])) == (2, 4)
    assert from_when_to_when(np.array([0, 1.9])) is None


def test_a_team_that_drops_back():
    # Nothing moves, so all distances are measured with 40 of 79 (changes.own_strays).
    phases, seen = a_match(40)
    clear, (play, in_view) = of_a_team(phases, 1)
    assert clear[20] == pytest.approx(worth(10, 10, GAP) * (39 + TABLE) / TABLE / PRICE)
    assert (play, in_view) == pytest.approx((40, 40))
    # Both teams see it. When one of them is wilder than the other, the calmer one is enough.
    wild = {phase: table.assign(line_opp_gap=table["line_opp_gap"] + 9 * (table["timestamp"] // 60 % 2))
            for phase, table in phases["away"].items()}
    assert of_a_team({"home": phases["home"], "away": wild}, 1)[0].tolist() == clear.tolist()
    assert of_a_team({"home": wild, "away": wild}, 1)[0][20] < clear[20] / 2
    # It is the same number that a real change gets, in times of its price. Here are 2 m, so that no minute looks wild.
    phases, _ = a_match(40, change=2)
    gap, = team_changes({"home": phases["home"]}).itertuples()
    of_the_change, _ = of_a_team(phases, 1)
    assert gap.minute == 20 and gap.strength / PRICE == pytest.approx(of_the_change[20] * (2 / DROP) ** 2)


def test_the_second_half_remembers_the_first_one():
    phases, seen = a_match(40, 40)
    clear, _ = of_a_team(phases, 2)
    assert clear[0] == pytest.approx(worth(4, 20, GAP) * (39 + TABLE) / TABLE / PRICE)  # it counts for 4 minutes of play
    another = {team: {phase: table.where(table["period"] == 2, out_of_view(table)) for phase, table in split.items()}
               for team, split in phases.items()}
    assert of_a_team(another, 2)[0][0] == 0                                         # but not when it was seen otherwise


def test_a_player_who_goes_somewhere_else():
    phases, seen = a_match(40, 40)
    rows = {phase: seen["home", phase] for phase in PHASES}
    first, second = (of_a_player(rows, phases["home"]["with"], half) for half in (1, 2))
    # He may go into any direction, so it is the average of both sides.
    away = [np.sqrt(np.mean(np.divide(WAY, PLAYER_NOISE[phase]) ** 2)) for phase in PHASES]
    assert first[20] == pytest.approx(worth(10, 10, away) / PLAYER_PRICE)
    assert second[0] == pytest.approx(worth(4, 20, away) / PLAYER_PRICE) and first[0] == 0
    # Without a player nobody knows the places: only the looks count in which all of them are there.
    half = {phase: one[(one["timestamp"] <= 1200) | (one["period"] == 2)] for phase, one in rows.items()}
    assert of_a_player(half, phases["home"]["with"], 1)[20:].max() == 0
    assert of_a_player(half, phases["home"]["with"], 1)[10] == pytest.approx(worth(5, 5, away) / PLAYER_PRICE)


def test_the_whole_answer():
    phases, seen = a_match(40, 40)
    could = sight(phases, seen)
    assert could.index.tolist() == [1, 2] and could.columns.tolist() == ["team", "home", "away", "play", "in_view"]
    (begin, end), (first, last) = could["team"]
    clear, _ = of_a_team(phases, 1)
    assert clear[begin] >= TWICE > clear[begin - 1] and clear[end] >= TWICE > clear[end + 1]
    assert begin + end == 40 and first == 0 and last >= end                         # before and after are alike
    assert could.loc[1, "home"] == could.loc[1, "away"] and could.loc[1, "home"][0] > begin  # a player takes more play
    assert could[["play", "in_view"]].to_numpy().ravel().tolist() == pytest.approx([40] * 4)


def test_when_the_view_gets_worse():
    # From 20:00 on a home player is out of view. What comes after that cannot be compared with the time before it.
    phases, seen = a_match(40)
    usual = sight(phases, seen).loc[1]
    phases["home"] = {phase: out_of_view(table, 20) for phase, table in phases["home"].items()}
    phases["away"] = {phase: out_of_view(table, 20, column="opponents_missing") for phase, table in phases["away"].items()}
    for phase in PHASES:
        seen["home", phase] = seen["home", phase][seen["home", phase]["timestamp"] <= 1200]
    could = sight(phases, seen).loc[1]
    for what in ("team", "home"):
        assert could[what] is None or could[what][1] < 20 < usual[what][1]
    assert could["away"] == usual["away"] and could["in_view"] == pytest.approx(20) and could["play"] == pytest.approx(40)
    # Nobody in view at all: no decision, all the time.
    empty = {team: {phase: table[["period", "timestamp"]].reindex(columns=table.columns) for phase, table in split.items()}
             for team, split in phases.items()}
    nothing = sight(empty, {key: rows.iloc[:0] for key, rows in seen.items()}).loc[1]
    assert nothing.tolist() == [None, None, None, 0, 0]


def test_a_live_match_sees_ever_more():
    phases, seen = a_match(40)
    found = []
    for minutes in (5, 15, 25, 40):
        so_far = {team: {phase: table[table["timestamp"] <= 60 * minutes] for phase, table in split.items()}
                  for team, split in phases.items()}
        found.append(sight(so_far, {key: rows[rows["timestamp"] <= 60 * minutes] for key, rows in seen.items()})["team"][1])
    assert found[0] is None and [end for _, end in found[1:]] == sorted({end for _, end in found[1:]})
