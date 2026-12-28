"""The words of the printed reports and the figures."""
import pytest

from prometheus.deviation import PARTS
from prometheus.display import NAMES, called, mmss, number, reason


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


def test_every_part_of_the_score_can_be_a_reason():
    assert set(NAMES) == set(PARTS)
    for part in PARTS:  # the figures cut it in two at the colon
        assert len(reason({"what": part, "now": 1.0, "normal": 2.0}).split(": ")) == 2
