"""Bundesliga files become the common data format, by way of one small file."""
import json

import numpy as np
import pytest

import dfl_files
from prometheus.dfl_adapter import FPS, file_names, load_match, pack, read_paths, times, unpack, written_down
from prometheus.schema import BALL, attack_direction, validate


@pytest.fixture(scope="module")
def small_file(tmp_path_factory):
    folder = tmp_path_factory.mktemp("dfl")
    dfl_files.write(folder, "TEST", dfl_files.events())
    pack(folder, "TEST", str(folder / "TEST.zip"))
    return folder / "TEST.zip"


@pytest.fixture(scope="module")
def match(small_file):
    return load_match(small_file)


def rows_of(match, player, period=1, team=None):
    chosen = match[(match["player_id"] == player) & (match["period"] == period)]
    return (chosen if team is None else chosen[chosen["team"] == team]).reset_index(drop=True)


def test_the_result_follows_the_common_format(match):
    assert validate(match)
    assert match["frame"].is_monotonic_increasing  # like a live stream
    assert match.loc[match["frame"] == 1, "team"].tolist() == ["home"] * 3 + ["away"] * 3 + [BALL]


def test_the_second_half_goes_on_counting_and_has_its_own_clock(match):
    ball = match[match["team"] == BALL]
    assert ball["frame"].tolist() == list(range(1, 351))
    assert ball["period"].tolist() == [1] * 250 + [2] * 100
    assert ball["timestamp"].iloc[[0, 249, 250, 349]].tolist() == [1 / FPS, 10.0, 1 / FPS, 4.0]


def test_a_shorter_pitch_is_stretched_to_the_size_that_the_system_knows(match):
    corner = rows_of(match, BALL, period=2).iloc[0]
    assert (corner["x"], corner["y"]) == pytest.approx((52.5, -34))  # 50 m on a pitch of 100 m: still the corner


def test_players_have_their_number_and_name_and_dfl_knows_the_goalkeepers(match):
    names = match.groupby("team", observed=True)["player_id"].unique().map(sorted)
    assert names["home"] == ["1 A. Keeper", "10 C. Winger", "9 B. Müller"]  # not the bench, and no referee
    assert names["away"] == ["1 E. Torwart", "4 F. Back", "5 G. Late", "6 H. Runner"]
    assert set(match.loc[match["is_goalkeeper"], "player_id"]) == {"1 A. Keeper", "1 E. Torwart"}
    assert attack_direction(match, "home") == {1: 1, 2: -1}


def test_the_ball_does_not_count_while_the_game_is_stopped(match):
    ball = rows_of(match, BALL)
    assert ball["is_visible"].tolist() == [True] * 225 + [False] * 25
    assert ball["x"].notna().all()  # but it is known where it is


def test_who_is_missing_for_a_moment_keeps_his_rows(match):
    winger = rows_of(match, "10 C. Winger")
    assert len(winger) == 250
    gone = winger.index.isin(range(20, 30))
    assert (~winger["is_visible"]).tolist() == gone.tolist() and winger["x"].isna().tolist() == gone.tolist()
    assert (winger.loc[gone, "confidence"] == 0).all() and (winger.loc[~gone, "confidence"] == 1).all()


def test_a_substitute_has_no_row_before_he_comes_on(match):
    late = rows_of(match, "5 G. Late", period=2)
    assert late["timestamp"].iloc[0] == pytest.approx(41 / FPS) and len(late) == 60
    assert len(rows_of(match, "5 G. Late")) == 0


def test_a_position_that_nobody_measured_needs_a_longer_line(match):
    # In centimeters whoever runs straight on for 2 s looks as if he was drawn. After 6 s it is no coincidence.
    runner = rows_of(match, "6 H. Runner")
    assert runner.loc[:80, "is_visible"].all() and (runner.loc[:80, "confidence"] == 1).all()
    assert not runner.loc[90:240, "is_visible"].any() and runner.loc[90:240, "x"].notna().all()


def test_what_dfl_tells_about_every_frame(small_file):
    told = written_down(small_file)
    assert told.index.tolist() == list(range(1, 351))
    assert told["owner"].tolist() == ["home"] * 200 + ["away"] * 50 + ["home"] * 100
    assert told["on"].sum() == 325


def test_nothing_is_lost_in_the_small_file(small_file):
    # Written as differences of differences, read back as the same centimeters.
    raw = read_paths(small_file.parent / file_names("TEST")[2])
    recording = unpack(small_file)
    winger = next(one for one in recording.paths if one.player_id == "10 C. Winger")
    numbers = next(numbers for _, _, person, _, numbers in raw if person == "H10")
    assert (winger.frames + 9_999).tolist() == numbers[:, 0].tolist()
    assert np.allclose(winger.x / 1.05 * 100, numbers[:, 1]) and np.allclose(winger.y * 100, numbers[:, 2])
    ball = next(one for one in recording.paths if one.team == BALL)
    assert set(ball.height) == {1.25}
    assert recording.clubs == {"home": "Fortuna Düsseldorf", "away": "Gäste"} and recording.result == "1:0"


def test_a_ball_without_a_word_about_the_game_is_not_in_play(tmp_path):
    dfl_files.write(tmp_path, "TEST", dfl_files.events())
    large = tmp_path / file_names("TEST")[2]
    text = large.read_text(encoding="utf-8").replace(' Z="1.25" BallPossession="1" BallStatus="1"', "", 1)
    large.write_text(text, encoding="utf-8")
    pack(tmp_path, "TEST", str(tmp_path / "TEST.zip"))
    told = written_down(tmp_path / "TEST.zip")
    assert told["owner"].isna()[251] and not told["on"][251]
    assert told.loc[252].tolist() == ["home", True]


def test_an_interrupted_download_is_noticed(tmp_path):
    dfl_files.write(tmp_path, "TEST", dfl_files.events())
    large = tmp_path / file_names("TEST")[2]
    large.write_text(large.read_text(encoding="utf-8")[:20_000], encoding="utf-8")
    with pytest.raises(ValueError, match="not complete"):
        pack(tmp_path, "TEST", str(tmp_path / "TEST.zip"))
    assert not list(tmp_path.glob("*.zip*"))


def test_a_file_of_another_version_is_refused(small_file, tmp_path):
    with np.load(small_file) as packed:
        parts = dict(packed)
    with open(tmp_path / "old.zip", "wb") as file:
        np.savez_compressed(file, **{**parts, "version": 0})
    with pytest.raises(ValueError, match="format 0"):
        unpack(tmp_path / "old.zip")
    assert json.loads(str(parts["about"]))[1][:3] == ["secondHalf", "CLU-H", "H1"]


def test_times_with_and_without_a_zone():
    same = times(["2022-08-26T18:30:02.480+02:00", "2022-08-26T16:30:02.480+00:00", "2022-08-26T18:30:02.480"])
    assert same.nunique() == 1 and len(times([])) == 0
