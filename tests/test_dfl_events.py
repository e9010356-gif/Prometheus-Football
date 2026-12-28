"""Bundesliga events become the common event format, at the moment in which they really happen."""
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import pytest

import dfl_files
from dfl_files import FOUL, GOAL, PASS, event
from prometheus.dfl_adapter import FPS, Path, pack, unpack
from prometheus.dfl_events import MOVES, contacts, frames_of, lateness, load_events, nearest, translate
from prometheus.event_metrics import half_totals, score_timeline
from prometheus.schema import BALL, validate_events

LEAVES = 102  # the last frame in which the ball is with the striker: he plays it in frame 101, 1.5 m takes one more


def read(folder, *lines):
    """The events of the small match when these lines are in the file."""
    dfl_files.write(folder, "TEST", dfl_files.events(*lines))
    pack(folder, "TEST", str(folder / "TEST.zip"))
    return load_events(folder / "TEST.zip")


def play(evaluation, child="Pass"):
    return f'<Play Evaluation="{evaluation}" Recipient="H10" Team="CLU-H" Player="H9"><{child}/></Play>'


def shot(child):
    return f'<ShotAtGoal Team="CLU-H" Player="H9"><{child}/></ShotAtGoal>'


def tackle(role, change):
    return (f'<TacklingGame Winner="A4" WinnerTeam="CLU-A" Loser="H9" LoserTeam="CLU-H" WinnerRole="{role}" '
            f'PossessionChange="{change}"/>')


@pytest.mark.parametrize("inside, expected", [
    (play("successfullyCompleted"), [("pass", "complete", "H9", "CLU-H", "H10")]),
    (play("successful", "Cross"), [("pass", "complete", "H9", "CLU-H", "H10")]),
    (play("unsuccessful"), [("pass", "incomplete", "H9", "CLU-H", None)]),  # whoever gets it is no teammate
    (f'<CornerKick Team="CLU-H">{play("unsuccessful", "Cross")}</CornerKick>',
     [("restart", "corner", "H9", "CLU-H", None), ("pass", "incomplete", "H9", "CLU-H", None)]),
    (f'<KickOff TeamLeft="CLU-H">{play("successful")}</KickOff>',
     [("restart", "kick_off", "H9", "CLU-H", None), ("pass", "complete", "H9", "CLU-H", "H10")]),
    (f'<Penalty Team="CLU-H">{shot("SuccessfulShot")}</Penalty>',
     [("restart", "penalty", "H9", "CLU-H", None), ("shot", "goal", "H9", "CLU-H", None)]),
    ('<ThrowIn Team="CLU-H"/>', [("restart", "throw_in", None, "CLU-H", None)]),
    (shot("SavedShot"), [("shot", "saved", "H9", "CLU-H", None)]),
    (shot("BlockedShot"), [("shot", "blocked", "H9", "CLU-H", None)]),
    (shot("ShotWoodWork"), [("shot", "off_target", "H9", "CLU-H", None)]),
    ('<OwnGoal Team="CLU-A" Player="A4"/>', [("own_goal", "goal", "A4", "CLU-A", None)]),
    ('<BallClaiming Type="InterceptedBall" Team="CLU-A" Player="A4"/>',
     [("recovery", "interception", "A4", "CLU-A", None)]),
    ('<BallClaiming Type="BallHeld" Team="CLU-A" Player="A1"/>', [("recovery", "save", "A1", "CLU-A", None)]),
    (tackle("withoutBallControl", "true"),
     [("duel", "won", "A4", "CLU-A", None), ("recovery", "tackle", "A4", "CLU-A", None)]),
    (tackle("withoutBallControl", "false"), [("duel", "won", "A4", "CLU-A", None)]),
    (tackle("withBallControl", "true"), [("duel", "won", "A4", "CLU-A", None)]),
    (FOUL, [("fouled", "free_kick", "A4", "CLU-A", None)]),
    ('<Caution CardColor="yellowRed" Team="CLU-A" Player="A4"/>', [("card", "red", "A4", "CLU-A", None)]),
    ("<Delete/>", []),
    ('<OtherBallAction Team="CLU-A" Player="A4"/>', []),
    ("", []),
])
def test_dfl_words_in_our_words(inside, expected):
    assert translate(ElementTree.fromstring(f"<Event>{inside}</Event>")) == expected


def test_a_word_that_nobody_knows_is_left_out_but_not_in_silence(tmp_path):
    new = '<BallClaiming Type="Telekinesis" Team="CLU-A" Player="A4"/>'
    with pytest.warns(UserWarning, match=r"BallClaiming Telekinesis \(2 times\)"):
        events = read(tmp_path, event(new, seconds=1), event(new, seconds=2), event(FOUL, seconds=3))
    assert events["type"].tolist() == ["fouled"]


def test_a_pass_moves_to_the_moment_in_which_the_ball_leaves_the_player(tmp_path):
    # He plays it 4 s after the kick-off, and somebody writes it down 2 s later.
    events = read(tmp_path, event(PASS, seconds=6, place=(60.4, 39)))
    assert validate_events(events)
    only = events.iloc[0]
    assert only["frame"] == LEAVES and only["timestamp"] == LEAVES / FPS
    assert (only["team"], only["player_id"], only["receiver_id"]) == ("home", "9 B. Müller", "10 C. Winger")
    assert (only["start_x"], only["start_y"]) == pytest.approx((10.4 * 1.05, 5))  # from the corner to the centre spot
    assert np.isnan(only["end_x"])                                                # DFL does not tell where it ends


def test_what_belongs_together_happens_together(tmp_path):
    corner = f'<CornerKick Team="CLU-H">{PASS}</CornerKick>'
    events = read(tmp_path, event(corner, seconds=5.5, place=(100, 68)))
    assert events["type"].tolist() == ["restart", "pass"] and events["frame"].tolist() == [LEAVES, LEAVES]


def test_the_ball_comes_to_whoever_wins_it(tmp_path):
    won = '<BallClaiming Type="InterceptedBall" Team="CLU-H" Player="H10"/>'
    events = read(tmp_path, event(PASS, seconds=6, place=(60, 39)), event(won, seconds=7.4, place=(80, 59)))
    first_touch = events.loc[events["type"] == "recovery", "frame"].item()
    assert 122 <= first_touch <= 126  # the ball arrives in frame 126, and from 1.5 m on it is with him


def test_a_foul_happens_where_the_player_stands(tmp_path):
    # The pass says that this half is written down 49 frames late. That goes for the foul, too.
    events = read(tmp_path, event(PASS, seconds=6, place=(60, 39)), event(FOUL, seconds=8))
    foul = events[events["type"] == "fouled"].iloc[0]
    assert foul["frame"] == 1 + 8 * FPS - (1 + 6 * FPS - LEAVES)
    assert (foul["start_x"], foul["start_y"]) == pytest.approx((35 * 1.05, -3), abs=0.2)


def test_an_event_without_a_player_has_a_team(tmp_path):
    assert read(tmp_path, event('<ThrowIn Team="CLU-A"/>', seconds=2))["team"].tolist() == ["away"]


def test_every_event_finds_its_half(tmp_path):
    card = '<Caution CardColor="yellow" Team="CLU-A" Player="A4"/>'
    events = read(tmp_path, event(card, "secondHalf", 500), event(card, seconds=-20),
                  event(GOAL, seconds=8, place=(90, 34)), event(card, seconds=60), event(card, "secondHalf", -60),
                  event(FOUL, "secondHalf", 2))
    assert validate_events(events)
    assert events["period"].tolist() == [1, 1, 1, 2, 2, 2]
    # Before the kick-off and after the end there is no frame: the nearest one counts.
    assert events["frame"].iloc[[0, 2, 3, 5]].tolist() == [1, 250, 251, 350]
    assert half_totals(events).loc[("home", 1), "goals"] == 1
    assert score_timeline(events)["player_id"].tolist() == ["10 C. Winger"]


def test_contacts_are_when_the_ball_comes_and_when_it_leaves(tmp_path):
    read(tmp_path)
    first_half = [one for one in unpack(tmp_path / "TEST.zip").paths if one.period == 1]
    moments = contacts(first_half)
    (comes,), (leaves,) = moments["9 B. Müller"]
    assert (comes, leaves) == (1, LEAVES)
    (comes,), (leaves,) = moments["10 C. Winger"]
    assert 122 <= comes <= 126 and leaves == 250  # until the data ends
    assert len(moments["4 F. Back"][0]) == 0


def a_path(player, distances):
    """A player who stands on the centre spot, and a ball at these distances from him."""
    frames, nothing = np.arange(1, len(distances) + 1), np.zeros(len(distances))
    return [Path(1, BALL, BALL, False, frames, np.array(distances, dtype=float), nothing),
            Path(1, "home", player, False, frames, nothing, nothing)]


def test_who_runs_with_the_ball_has_not_lost_it():
    # He plays it 2 m ahead and gets it again: one contact, not two. When it is 4 m away, it is gone.
    (comes,), (leaves,) = contacts(a_path("a", [9, 9, 1, 0, 1, 2, 2, 1, 0, 1, 2, 4, 9]))["a"]
    assert (comes, leaves) == (3, 10)


def test_every_pass_of_a_half_finds_its_own_moment():
    # He has the ball four times for 2 s. Every pass is written down 2 s late, give or take half a second.
    paths = a_path("a", ([9] * 150 + [0] * 50) * 4 + [9] * 100)
    leaves, shaking = [200, 400, 600, 800], [-12, 12, 6, -6]
    rows = [(number, kind, 1 + leaves[number] + 50 + shaking[number]) for number in range(4) for kind in ("restart", "pass")]
    rows.append((4, "recovery", 1 + 351 + 50 + 10))  # he wins it back at frame 351
    half = pd.DataFrame(rows, columns=["event", "type", "frame"]).assign(player_id="a")
    begin = pd.Timestamp("2022-08-26 18:30", tz="UTC")
    half["time"] = begin + pd.to_timedelta((half["frame"] - 1) / FPS, unit="s")
    recording = SimpleNamespace(paths=paths, begins={1: 1}, lengths={1: 900}, clock={1: begin})
    assert frames_of(half, 1, recording).tolist() == [200, 200, 400, 400, 600, 600, 800, 800, 351]


def test_the_usual_lateness_is_found_among_many_moments():
    rng = np.random.default_rng(5)
    leaves = {player: np.sort(rng.choice(60_000, 40, replace=False)) for player in "abcdefghij"}
    players = [player for player in leaves for _ in range(25)]
    frames = [rng.choice(leaves[player]) + 1.8 * FPS + rng.normal(0, 1.5 * FPS) for player in players]
    assert lateness(leaves, frames, players) == pytest.approx(1.8 * FPS, abs=0.5 * FPS)
    assert lateness(leaves, [100], ["nobody"]) == 0 == lateness({}, [], [])


def test_an_event_is_not_moved_too_far():
    moments = np.array([100, 200, 1000])
    assert [nearest(moments, frame) for frame in (90, 160, 1000 - MOVES * FPS, 500)] == [100, 200, 1000, 500]
    assert nearest((), 70) == 70
