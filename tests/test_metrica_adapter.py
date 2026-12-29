"""Metrica files become the common data format: meters, period clock, nobody invented."""
import numpy as np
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


def test_a_position_that_nobody_measured_is_marked(tmp_path):
    # Player 1 runs across the pitch. For the first 6 s and for 2 s later on his path is a line without any shaking.
    drawn = np.isin(np.arange(400), [*range(150), *range(250, 300)])[:, None]
    shaking = np.random.default_rng(1).normal(0, 0.0005, (400, 4))
    path = np.array([0.2, 0.5]) + np.arange(400)[:, None] * [0.001, 0.0002] + np.where(drawn, 0, shaking[:, :2])
    keeper = np.array([0.05, 0.5]) + shaking[:, 2:]
    lines = HOME.split("\n")[:3]                                      # the titles and the header
    lines += [f"1,{i + 1},{(i + 1) / 25:.2f},{keeper[i, 0]:.5f},{keeper[i, 1]:.5f},{path[i, 0]:.5f},{path[i, 1]:.5f},"
              "NaN,NaN,0.5,0.5" for i in range(400)]
    text = "\n".join(lines)
    (tmp_path / "home.csv").write_text(text)
    (tmp_path / "away.csv").write_text(text.replace("Player11", "Player25").replace("Player1,", "Player15,"))
    match = load_match(tmp_path / "home.csv", tmp_path / "away.csv")
    assert validate(match)
    he = match[match["player_id"] == "Player1"].reset_index(drop=True)
    assert not he.loc[:145, "is_visible"].any() and (he.loc[:145, "confidence"] < 0.5).all()      # too long to be used
    assert he.loc[155:, "is_visible"].all()
    assert he.loc[252:297, "confidence"].between(0.9, 0.99).all() and (he.loc[310:, "confidence"] == 1).all()
    assert (match.loc[match["player_id"] == "Player11", "confidence"] == 1).all()


def test_two_files_of_different_matches_are_refused(tmp_path):
    (tmp_path / "home.csv").write_text(HOME)
    (tmp_path / "away.csv").write_text(AWAY.replace("2,3,0.12", "2,4,0.12"))
    with pytest.raises(ValueError, match="not from the same match"):
        load_match(tmp_path / "home.csv", tmp_path / "away.csv")


def test_the_rows_are_in_time_order_and_in_a_frame_home_comes_first(match):
    assert match["frame"].is_monotonic_increasing and match.index.tolist() == list(range(len(match)))
    assert match.loc[match["frame"] == 1, "player_id"].tolist() == ["Player11", "Player1", "Player25", "Player15", BALL]


def test_a_space_in_a_name_does_not_make_another_player(tmp_path):
    # In the second sample match the header says "Player 26".
    (tmp_path / "home.csv").write_text(HOME.replace("Player12", "Player 12"))
    (tmp_path / "away.csv").write_text(AWAY)
    assert "Player12" in set(load_match(tmp_path / "home.csv", tmp_path / "away.csv")["player_id"])


def test_a_missing_ball_keeps_its_row(match):
    ball = match[match["team"] == BALL]
    assert ball["is_visible"].tolist() == [True, False, True]
    assert ball["confidence"].tolist() == [1.0, 0.0, 1.0]
    assert ball["x"].isna().tolist() == [False, True, False]
