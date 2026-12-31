"""Does a team stand in another way since half-time? Small hand-made matches with 20 minutes of play before it."""
import numpy as np
import pandas as pd
import pytest

from hand_made import NAMES, SPOTS, a_team, out_of_view, swapped
from prometheus import half_time
from prometheus.half_time import FIRST, another_team, last_change, new_places
from prometheus.lasting import PHASES
from prometheus.normal_profile import PLACE_FLOOR, PLACE_LIMIT, PLACE_NOISE, START


def a_match(**after):
    """{phase: metric table}, {phase: rows}. after: what each phase plays in the second half, for a_team()"""
    teams = {phase: a_team([(1200, 40)], after[phase]) for phase in PHASES}
    return tuple({phase: team[part] for phase, team in teams.items()} for part in (0, 1))


def wider(meters):
    """The same places, but every player stands so many meters more to his left."""
    return SPOTS + np.array([0, meters])


def distance(meters, phase, seconds):
    """how_far_places() on paper: all ten places are so many meters away, after 1200 s of play before half-time."""
    noise = np.repeat(PLACE_NOISE[phase], [4, 6]) * np.sqrt(60 / seconds + 60 / 1200)
    return np.sqrt((meters ** 2 / (noise ** 2 + PLACE_FLOOR ** 2)).mean()) / PLACE_LIMIT


def known(meters, **more):
    """When it is known that the team stands `meters` away in both phases, or in a phase of `more` so many."""
    return another_team(*a_match(**{phase: [(1800, 40, wider(more.get(phase, meters)))] for phase in PHASES}))


def test_the_more_play_the_smaller_the_change_that_is_known():
    # With the ball the places stray more, so that phase decides.
    assert (FIRST, START) == (5, 15) and distance(5, "with", 480) < distance(5, "without", 480)
    for meters in (3, 3.78, 3.9, 4, 4.2, 8):
        enough = [minute for minute in range(5, 16) if distance(meters, "with", 60 * minute) > 1]
        assert known(meters) == (enough[0] if enough else None)
    assert [known(meters) for meters in (3, 3.78, 3.9, 4, 8)] == [None, 15, 12, 10, 5]


@pytest.mark.parametrize("phase", PHASES)
def test_one_phase_alone_proves_nothing(phase):
    other, = set(PHASES) - {phase}
    assert known(8) == 5 and known(0, **{phase: 20}) is None
    assert known(20, **{other: 4}) == next(minute for minute in range(5, 16) if distance(4, other, 60 * minute) > 1)


def test_new_names_on_the_same_places_are_no_other_team():
    after = {phase: [(1800, 40, SPOTS, swapped("h3", "h8"))] for phase in PHASES}
    assert another_team(*a_match(**after)) is None


def test_after_fifteen_minutes_nobody_asks_any_more():
    after = {phase: [(900, 40), (900, 40, wider(20))] for phase in PHASES}
    assert another_team(*a_match(**after)) is None
    after = {phase: [(600, 40), (900, 40, wider(20))] for phase in PHASES}
    assert another_team(*a_match(**after)) in range(11, 16)                    # not at half-time, but soon after it


@pytest.mark.parametrize("value", [60, 40])           # the metrics change, too, or only the players go to other places
def test_only_the_last_face_of_the_first_half_counts(value):
    def after_half_time(places):
        """another_team() when the team changes in the middle of the first half, and stands on these places after it."""
        teams = {phase: a_team([(1200, 40), (900, value, wider(12))], [(1800, value, places)]) for phase in PHASES}
        split, seen = ({phase: team[part] for phase, team in teams.items()} for part in (0, 1))
        before = ({phase: part[part["timestamp"] <= 1200] for phase, part in one.items()} for one in (split, seen))
        assert last_change(split, seen) == 20 and last_change(*before) == 0
        return another_team(split, seen)

    # The team goes on as before half-time. On average it was somewhere in between in the first half.
    assert after_half_time(wider(12)) is None
    assert after_half_time(SPOTS) == 5                                         # now it is again as at the kick-off
    assert after_half_time(wider(24)) == 5


@pytest.mark.parametrize("moves, last", [([10, 28, 33, 35], 35), ([10, 28, 33], 25), ([], 25)])
def test_the_last_change_of_the_first_half(moves, last, monkeypatch):
    # A change of the team itself counts, from its end on. Where the game is played, and how far the opponents are, is
    # another matter. And one player alone does not make another team, two at the same time do.
    asked, found = [], pd.DataFrame({"kind": ["team", "team", "both", "game"], "end": [8, 25, 38, 39]})

    def answer(result):
        def rule(*tables):
            asked.append({period for one in tables for table in (one["team"].values() if "team" in one else one.values())
                          for period in table["period"]})
            return result
        return rule

    monkeypatch.setattr(half_time, "team_changes", answer(found))
    monkeypatch.setattr(half_time, "player_moves", answer(pd.DataFrame({"minute": moves})))
    match = a_match(**{phase: [(1800, 40)] for phase in PHASES})
    assert last_change(*match) == last
    monkeypatch.setattr(half_time, "team_changes", answer(found[found["kind"] != "team"]))
    assert last_change(*match) == (35 if 35 in moves else 0)
    assert asked == [{1}] * 4                                                  # the second half does not say anything


def test_a_live_match_says_it_in_the_same_minute():
    split, seen = a_match(**{phase: [(1800, 40, wider(4))] for phase in PHASES})
    for seconds, answer in ((599, None), (600, 10), (601, 10), (1800, 10)):
        live = ({phase: part[(part["period"] == 1) | (part["timestamp"] <= seconds)] for phase, part in one.items()}
                for one in (split, seen))
        assert another_team(*live) == answer


def test_without_a_second_half_or_with_too_little_play_there_is_no_answer():
    split, seen = a_match(**{phase: [(1800, 40, wider(20))] for phase in PHASES})
    first = ({phase: part[part["period"] == 1] for phase, part in one.items()} for one in (split, seen))
    assert another_team(*first) is None
    # 29 s of play are not enough to know the places, 30 are.
    for seconds, answer in ((29, None), (30, 5)):
        after = {phase: [(seconds, 40, wider(40)), (1200, None)] for phase in PHASES}
        assert another_team(*a_match(**after)) == answer


def test_after_a_red_card_there_is_no_answer():
    # Nine places cannot be compared with ten.
    after = {phase: [(1800, 40, wider(20)[1:], NAMES[1:])] for phase in PHASES}
    assert another_team(*a_match(**after)) is None


def test_with_another_view_after_half_time_there_is_no_answer():
    # When all players are only in the picture while they stand close together, their places are nearer to each other.
    split, seen = a_match(**{phase: [(1800, 40, wider(20))] for phase in PHASES})
    assert another_team(split, seen) == 5
    for half in (1, 2):
        less = {phase: table.where(table["period"] != half, out_of_view(table)) for phase, table in split.items()}
        assert another_team(less, seen) is None
    assert another_team({phase: out_of_view(table) for phase, table in split.items()}, seen) == 5


def test_only_the_teams_that_have_changed_are_told():
    matches = {"home": a_match(**{phase: [(1800, 40)] for phase in PHASES}),
               "away": a_match(**{phase: [(1800, 40, wider(8))] for phase in PHASES})}
    phases = {team: split for team, (split, _) in matches.items()}
    seen = {(team, phase): rows for team, (_, looks) in matches.items() for phase, rows in looks.items()}
    assert new_places(phases, seen) == {"away": 5}
