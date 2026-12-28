"""Metrica event files become the common event format: our words, meters, the clock of the tracking data."""
import pandas as pd
import pytest

from prometheus.metrica_events import load_events
from prometheus.schema import validate_events

HEADER = ("Team,Type,Subtype,Period,Start Frame,Start Time [s],End Frame,End Time [s],"
          "From,To,Start X,Start Y,End X,End Y")
TRACKING = pd.DataFrame({"period": [1, 1, 2, 2], "frame": [1, 100, 101, 200]})  # the second half starts at frame 101


@pytest.fixture
def load(tmp_path):
    """Write the given lines to an event file and load it."""
    def write_and_load(*lines):
        path = tmp_path / "events.csv"
        path.write_text("\n".join([HEADER, *lines]))
        return load_events(path, TRACKING)
    return write_and_load


def words(events):
    return list(zip(events["type"], events["outcome"]))


def test_a_pass_from_start_to_end(load):
    events = load("Home,PASS,,1,25,1.0,50,2.0,Player5,Player8,0.5,0.5,0.6,0.25")
    assert validate_events(events)
    event = events.iloc[0]
    assert (event["team"], event["type"], event["outcome"]) == ("home", "pass", "complete")
    assert (event["player_id"], event["receiver_id"]) == ("Player5", "Player8")
    assert (event["frame"], event["end_frame"]) == (25, 50)
    assert (event["timestamp"], event["end_timestamp"]) == pytest.approx((1.0, 2.0))
    assert (event["start_x"], event["start_y"]) == pytest.approx((0, 0))     # the centre spot
    assert (event["end_x"], event["end_y"]) == pytest.approx((10.5, 17))     # y points up


def test_a_space_in_a_name_does_not_make_another_player(load):
    # In the second sample match he is called "Player 26" in both files.
    event = load("Away,PASS,,1,25,1.0,50,2.0,Player 26,Player 26,0.5,0.5,0.6,0.25").iloc[0]
    assert (event["player_id"], event["receiver_id"]) == ("Player26", "Player26")


def test_the_clock_is_the_clock_of_the_tracking_data(load):
    events = load("Away,PASS,,2,125,5.0,150,6.0,Player20,Player21,0.5,0.5,0.5,0.5")
    assert (events["timestamp"][0], events["end_timestamp"][0]) == pytest.approx((1.0, 2.0))  # restarts at half-time


@pytest.mark.parametrize("kind, subtype, expected", [
    ("PASS", "", ("pass", "complete")),
    ("PASS", "GOAL KICK", ("pass", "complete")),            # a goal kick is not a goal
    ("BALL LOST", "INTERCEPTION", ("pass", "incomplete")),
    ("BALL LOST", "", ("pass", "incomplete")),              # nobody cut it out, it just went to an opponent
    ("BALL LOST", "CROSS-INTERCEPTION", ("pass", "incomplete")),
    ("BALL LOST", "THEFT", ("lost", "tackled")),
    ("BALL LOST", "FORCED", ("lost", "stopped")),
    ("BALL LOST", "CLEARANCE", ("clearance", "incomplete")),
    ("PASS", "HEAD-CLEARANCE", ("clearance", "complete")),
    ("BALL OUT", "", ("pass", "out")),
    ("BALL OUT", "GOAL KICK", ("pass", "out")),
    ("BALL OUT", "WOODWORK-GOAL", ("own_goal", "goal")),
    ("SHOT", "HEAD-ON TARGET-GOAL", ("shot", "goal")),
    ("SHOT", "ON TARGET-SAVED", ("shot", "saved")),
    ("SHOT", "BLOCKED", ("shot", "blocked")),
    ("SHOT", "HEAD-WOODWORK-OUT", ("shot", "off_target")),
    ("RECOVERY", "", ("recovery", "loose_ball")),
    ("RECOVERY", "INTERCEPTION", ("recovery", "interception")),
    ("RECOVERY", "THEFT", ("recovery", "tackle")),
    ("CHALLENGE", "TACKLE-FAULT-LOST", ("duel", "lost")),
    ("CHALLENGE", "GROUND", ("duel", "even")),
    ("FAULT RECEIVED", "", ("fouled", "free_kick")),
    ("SET PIECE", "FREE KICK-RETAKEN", ("restart", "free_kick")),
    ("CARD", "YELLOW", ("card", "yellow")),
])
def test_metrica_words_become_ours(load, kind, subtype, expected):
    events = load(f"Home,{kind},{subtype},1,25,1.0,50,2.0,Player5,,0.5,0.5,0.6,0.5")
    assert words(events) == [expected]
    assert validate_events(events)


def test_a_ball_that_goes_nowhere_is_not_a_pass(load):
    events = load("Home,BALL LOST,INTERCEPTION,1,25,1.0,25,1.0,Player5,,0.5,0.5,NaN,NaN",  # beaten to the ball
                  "Home,BALL LOST,,1,30,1.2,30,1.2,Player5,,0.5,0.5,NaN,NaN")              # his foul, free kick
    assert words(events) == [("lost", "tackled"), ("lost", "stopped")]


def test_the_first_contact_in_a_fight_is_a_touch_not_a_pass(load):
    cut_out = load("Home,RECOVERY,INTERCEPTION,1,25,1.0,25,1.0,Player3,,0.5,0.5,NaN,NaN",
                   "Home,PASS,,1,25,1.0,50,2.0,Player3,Player4,0.5,0.5,0.6,0.5")
    header_duel = load("Away,CHALLENGE,AERIAL-LOST,1,25,1.0,25,1.0,Player20,,0.5,0.5,NaN,NaN",
                       "Home,BALL LOST,HEAD,1,25,1.0,50,2.0,Player3,,0.5,0.5,0.6,0.5",
                       "Home,CHALLENGE,AERIAL-WON,1,25,1.0,25,1.0,Player3,,0.5,0.5,NaN,NaN")  # any order
    assert words(cut_out)[1] == ("touch", "complete")
    assert words(header_duel)[1] == ("touch", "incomplete")


@pytest.mark.parametrize("before", [
    "Home,RECOVERY,,1,25,1.0,25,1.0,Player3,,0.5,0.5,NaN,NaN",              # a loose ball or a goal kick: no fight
    "Home,RECOVERY,INTERCEPTION,1,20,0.8,20,0.8,Player3,,0.5,0.5,NaN,NaN",  # won earlier, now he has it
    "Away,CHALLENGE,GROUND-LOST,1,25,1.0,25,1.0,Player20,,0.5,0.5,NaN,NaN",  # somebody else's fight
])
def test_a_player_with_time_on_the_ball_plays_a_pass(load, before):
    events = load(before, "Home,PASS,,1,25,1.0,50,2.0,Player3,Player4,0.5,0.5,0.6,0.5")
    assert words(events)[1] == ("pass", "complete")


def test_the_opening_kick_off_ends_when_it_starts(load):
    events = load("Away,SET PIECE,KICK OFF,1,1,0.04,0,0,Player19,,NaN,NaN,NaN,NaN")  # end frame 0 in the real file
    assert words(events) == [("restart", "kick_off")]
    assert events["end_frame"][0] == 1
    assert validate_events(events)


@pytest.mark.parametrize("words", ["SET PIECE,DROP BALL", "SUBSTITUTION,"])
def test_an_unknown_word_is_refused_not_ignored(load, words):
    events = load(f"Home,{words},1,25,1.0,25,1.0,Player5,,NaN,NaN,NaN,NaN")
    with pytest.raises(ValueError, match="unknown event"):
        validate_events(events)
