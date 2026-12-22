"""Metrica files become the common data format: meters, period clock, nobody invented."""
import pytest

from prometheus.metrica_adapter import load_match
from prometheus.schema import BALL, validate

# Two lines of titles, then the header, like the real files. Every player and
# the ball have an x column with a name and a y column without one.
HOME = """,,,Home,,Home,,Home,,,
,,,11,,1,,12,,,
Period,Frame,Time [s],Player11,,Player1,,Player12,,Ball,
1,1,0.04,0.0,0.5,0.5,0.5,NaN,NaN,1.0,0.0
1,2,0.08,0.0,0.5,0.6,0.5,NaN,NaN,NaN,NaN
2,3,0.12,1.0,0.5,NaN,NaN,0.25,0.75,0.5,0.5
"""
AWAY = HOME.replace("Home", "Away").replace("Player11", "Player25").replace("Player12", "Player26").replace(
    "Player1,", "Player15,")


@pytest.fixture
def match(tmp_path):
    (tmp_path / "home.csv").write_text(HOME)
    (tmp_path / "away.csv").write_text(AWAY)
    return load_match(tmp_path / "home.csv", tmp_path / "away.csv")


def position(match, frame, player):
    row = match[(match["frame"] == frame) & (match["player_id"] == player)].iloc[0]
    return row["x"], row["y"]


def test_the_result_follows_the_common_format(match):
    assert validate(match)


def test_positions_are_in_meters_from_the_centre_spot(match):
    assert position(match, 1, "Player1") == pytest.approx((0, 0))         # middle of the pitch
    assert position(match, 1, "Player11") == pytest.approx((-52.5, 0))    # on the goal line
    assert position(match, 1, BALL) == pytest.approx((52.5, 34))          # top right corner: y points up
    assert position(match, 3, "Player12") == pytest.approx((-26.25, -17))


def test_the_clock_restarts_in_the_second_half(match):
    assert match.groupby("frame")["timestamp"].first().tolist() == pytest.approx([0.04, 0.08, 0.04])


def test_players_off_the_pitch_have_no_row(match):
    home = match[match["team"] == "home"]
    assert home[home["frame"] == 1]["player_id"].tolist() == ["Player11", "Player1"]
    assert home[home["frame"] == 3]["player_id"].tolist() == ["Player11", "Player12"]


def test_a_missing_ball_keeps_its_row(match):
    ball = match[match["team"] == BALL]
    assert ball["is_visible"].tolist() == [True, False, True]
    assert ball["confidence"].tolist() == [1.0, 0.0, 1.0]
    assert ball["x"].isna().tolist() == [False, True, False]
