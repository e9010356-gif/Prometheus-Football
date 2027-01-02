"""What a record says, in the words of a football match (the second half of words.py)."""
import pytest

from hand_made_record import a_change, a_record, count, metric, players
from prometheus.normal_profile import METRICS
from prometheus.words import (PLAIN, club_in_short, does, minute_of_match, name_of, plainly, span_of, values_in_short,
                              way_in_short, when_in_short, with_clubs)


@pytest.mark.parametrize("period, minute, said", [
    (1, 0, "0'"), (1, 17, "17'"), (1, 45, "45'"), (1, 47.5, "45+2'"), (2, 0, "45'"), (2, 35.5, "80'"), (2, 45, "90'"),
    (2, 51, "90+6'")])
def test_a_minute_as_everybody_says_it(period, minute, said):
    assert minute_of_match(period, minute) == said


@pytest.mark.parametrize("name, short", [
    ("1. FC Nürnberg", "Nürnberg"), ("F.C. Hansa Rostock", "Hansa Rostock"), ("FC St. Pauli", "St. Pauli"),
    ("Fortuna Düsseldorf", "Fortuna Düsseldorf"), ("VfL Bochum 1848", "Bochum"), ("Bayer 04 Leverkusen", "Bayer Leverkusen"),
    ("FC Bayern München", "Bayern München"), ("Hamburger SV", "Hamburger SV"), ("HSV", "HSV")])
def test_a_club_as_everybody_says_it(name, short):
    assert club_in_short({"clubs": {"home": name, "away": "another one"}}, "home") == short


def test_without_clubs_it_is_the_home_team():
    record = a_record() | {"clubs": None}
    assert club_in_short(record, "home") == "the home team"
    assert with_clubs(record, "2 substitutions, away; goal, home (7)") == (
        "2 substitutions for the away team; goal for the home team (7)")
    assert [plainly(record, change)[0] for change in record["changes"][:2]] == [
        "The away team stands in another way since half-time.",
        "The away team plays narrower: 40 m wide before, 30 m after, without the ball."]
    assert plainly(record, record["changes"][2])[1].startswith("5 checks from 75' to 81' say that the home team does not play")


@pytest.mark.parametrize("player, name", [
    ("8 M. Karbownik", "Karbownik (8)"), ("46 E. Fernandes Neto", "Fernandes Neto (46)"), ("34 Lukas Fröde", "Lukas Fröde (34)"),
    ("5 R. van Drongelen", "van Drongelen (5)"), ("12", "number 12"), ("h7", "h7")])
def test_a_player_as_everybody_says_it(player, name):
    assert name_of(player) == name


@pytest.mark.parametrize("old, new, way", [
    ("back left", "middle", "from the left of the defence into midfield"),
    ("middle", "front right", "from midfield into the right of the attack"),
    ("back right", "back left", "from the right to the left of the defence"),
    ("middle left", "middle", "from the left to the centre of midfield"),
    ("front", "front", "12 m to the left")])
def test_where_a_player_goes(old, new, way):
    assert way_in_short({"from": old, "to": new, "words": "12 m to the left"}) == way


def test_when_a_change_was():
    one = a_change("players", "home", 17, players())
    assert when_in_short(one, 48) == "62'"
    assert when_in_short(one | {"earliest": 16, "latest": 18}, 48) == "61'–63'"       # two players, one after the other
    assert when_in_short(one | {"minute": 0, "earliest": 0, "latest": 0}, 48) == "half-time"
    team = a_change("team", "away", 16, metric())
    assert when_in_short(team | {"earliest": 15.5, "latest": 16.5}, 48) == "61'"
    assert when_in_short(team | {"earliest": 8.5, "latest": 33.5}, 48) == "about 61'"
    slow = a_change("team", "away", 24, metric() | {"pace": "little by little", "begin": 6, "end": 50}, earliest=20, latest=30)
    assert span_of(slow, 47.9) == (6, 47.9) and when_in_short(slow, 47.9) == "51'–90+2'"


@pytest.mark.parametrize("metric, was, now, said", [
    ("width", 39.96, 33.8, ("40 m", "34 m")), ("ball_distance", 5.3, 5.4, ("5.3 m", "5.4 m")),  # 5 m and 5 m would say nothing
    ("hull_area", 1204, 950, ("1204 m²", "950 m²")), ("centroid_y", 1.4, -10.9, ("1.4 m to the left", "10.9 m to the right")),
    ("centroid_x", -12.5, -7.5, ("40 m", "45 m"))])                                            # from its own goal
def test_two_values_as_short_as_they_can_be(metric, was, now, said):
    assert values_in_short(metric, was, now) == said


def test_every_metric_can_be_said():
    assert {*PLAIN} == {*METRICS}
    for name in PLAIN:
        assert does(name, 1, 2) != does(name, 2, 1) and "{}" in does(name, 1, 2)
    assert does("width", 40, 34) == "{} plays narrower"
    assert does("gk_depth", 15, 24) == "{}'s goalkeeper stands farther from his goal"


def test_the_sentences_of_a_record():
    record = a_record()
    half_time, narrower, moves = (plainly(record, change) for change in record["changes"])
    assert half_time == ["Zwei stands in another way since half-time.",
                         "On average its ten places have moved by 5.0 m without the ball and by 5.0 m with the ball."]
    assert narrower == ["Zwei plays narrower: 40 m wide before, 30 m after, without the ball.",
                        "With the ball: 50 m wide before, 45 m after."]
    assert moves == ["Eins: van Berg (5) goes from the defence into the left of the attack, and Tal (31) goes from the defence "
                     "into the left of the attack.",
                     "5 checks from 75' to 81' say that Eins does not play as usual. Then the half is over."]


def test_more_than_two_players():
    fact = players()
    fact["moves"] = [fact["moves"][0] | {"player": name, "from": "back", "to": "front", "meters": meters}
                     for name, meters in (("1 A. Eins", 9), ("2 Zwei", 20), ("3", 12))]
    change = a_change("players", "home", 17, fact)
    assert plainly(a_record(), change) == [
        "Eins: Zwei (2) goes from the defence into the attack, and 2 teammates move, too.", "Zwei (2) goes from the defence into "
        "the attack.", "Number 3 goes from the defence into the attack.", "Eins (1) goes from the defence into the attack."]


def test_a_team_and_its_players():
    # They are not in the headline, so everybody gets a sentence.
    fact = players()
    fact["moves"] = [fact["moves"][0] | {"from": "middle", "to": "back left"}]
    change = a_change("team", "home", 17, metric(), fact)
    assert plainly(a_record(), change) == [
        "Eins plays narrower: 40 m wide before, 30 m after, without the ball.", "With the ball: 50 m wide before, 45 m after.",
        "Van Berg (5) goes from midfield into the left of the defence."]


def test_a_change_of_both_teams():
    fact = metric() | {"metric": "line_opp_gap", "with": None, "without": {"was": 18.2, "now": 23.1}}
    change = a_change("both", "both", 17, fact, fact | {"team": "home"}, farther=True)
    assert plainly(a_record(), change) == [
        "The two teams play farther apart. Zwei's back line: 18 m from the centre of the opponents before, 23 m after, without "
        "the ball.", "Without the ball, Eins: 18 m from the centre of the opponents before, 23 m after."]


@pytest.mark.parametrize("what, now, normal, said", [
    ("width", 32.2, 39.8, "Eins plays narrower: 40 m wide as a rule, 32 m now, without the ball."),
    ("places", 5.1, 0.0, "Eins stands in another way, 5 m from its usual places on average, without the ball.")])
def test_a_change_that_only_the_count_has_seen(what, now, normal, said):
    one = {"what": what, "name": "", "unit": "m", "now": now, "normal": normal}
    change = a_change("team", "home", 25, count() | {"without": one, "lasts": True})
    assert plainly(a_record(), change) == [said, "5 checks from 75' to 81' say that Eins does not play as usual. So it lasts."]
