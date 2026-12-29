"""The words of the printed reports and the figures."""
from types import SimpleNamespace

import pytest

from prometheus.deviation import PARTS
from prometheus.display import NAMES, called, mmss, move_in_words, number, place_in_words, reason


def test_a_time_and_a_shirt_number():
    assert [mmss(0), mmss(59.96), mmss(2850.72)] == ["00:00", "00:59", "47:30"]
    assert [number("Player12"), number("33 F. Kastenmeier")] == ["12", "33"]
    assert [called("Player12"), called("33 F. Kastenmeier")] == ["12", "33 F. Kastenmeier"]


@pytest.mark.parametrize("what, now, normal, words", [
    ("ball_distance", 7.58, 5.17, "Nearest player to the ball: 7.6 m, normally 5.2 m"),
    ("hull_area", 957.7, 762.2, "Hull area: 958 m², normally 762 m²"),
    ("centroid_y", -10.9, 1.43, "Centre of the team: 10.9 m to the right, normally 1.4 m to the left"),
    ("centroid_x", -18.79, 6.21, "Centre of the team from own goal: 33.7 m, normally 58.7 m"),
    ("places", 5.09, 0.0, "The ten places: moved by 5.1 m")])
def test_the_reason_in_words(what, now, normal, words):
    assert reason({"what": what, "now": now, "normal": normal}) == words


@pytest.mark.parametrize("ahead, left, words", [
    (-12, 5, "back"), (-12, 14, "back left"), (0, -14, "middle right"), (3, 0, "middle"), (14, -3, "front"),
    (-4, 8, "middle"), (-4.1, 8.1, "back left"), (8, -8, "middle"), (8.1, -8.1, "front right")])
def test_the_place_of_a_player_in_words(ahead, left, words):
    assert place_in_words(ahead, left) == words


@pytest.mark.parametrize("was, now, words", [
    ((-13, 5), (20, 3), "from back to front, 33 m"),
    ((14, -4), (14, 6), "10 m to the left"),          # still in front: the same words would say nothing
    ((14, 6), (13, -4), "10 m to the right"),
    ((-13, 4), (-5, 1), "9 m up the pitch"),
    ((6, 0), (-3, 2), "9 m back")])
def test_a_move_in_words(was, now, words):
    meters = ((now[0] - was[0]) ** 2 + (now[1] - was[1]) ** 2) ** 0.5
    assert move_in_words(SimpleNamespace(was_ahead=was[0], was_left=was[1], now_ahead=now[0], now_left=now[1],
                                         meters=meters)) == words


def test_every_part_of_the_score_can_be_a_reason():
    assert set(NAMES) == set(PARTS)
    for part in PARTS:  # the figures cut it in two at the colon
        assert len(reason({"what": part, "now": 1.0, "normal": 2.0}).split(": ")) == 2
