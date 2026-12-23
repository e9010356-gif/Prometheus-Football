"""Every ball that changes hands in the real match (Metrica Sample_Game_1), and the seconds after it.

Skipped when the files are not in data/raw. The small scenes are in test_phases.py and test_event_windows.py.
"""
import numpy as np
import pandas as pd
import pytest

from prometheus.event_windows import around, average, change
from prometheus.metrica_adapter import GOALKEEPERS
from prometheus.phases import play_state, turnovers
from prometheus.possession import team_in_possession


@pytest.fixture(scope="session")
def real_turnovers(real_match, real_possession, real_state):
    """Every ball that changes hands in open play in the real match."""
    return turnovers(real_match, real_possession, real_state)


def test_what_becomes_of_the_lost_balls(real_turnovers):
    assert len(real_turnovers) == 130
    soon = real_turnovers[real_turnovers["lasts"] <= 5].groupby(["lost_by", "then"]).size()
    assert real_turnovers.groupby("lost_by").size().to_dict() == {"away": 60, "home": 70}
    assert soon.to_dict() == {("away", "stopped"): 8, ("away", "won back"): 10,
                              ("home", "stopped"): 13, ("home", "won back"): 18}


def test_the_events_also_have_the_new_team_on_the_ball(real_turnovers, real_events):
    on_the_ball = real_events[real_events["type"].isin(["recovery", "pass", "touch", "clearance", "shot", "lost"])]
    agree = [((on_the_ball["team"] == ball.won_by)
              & on_the_ball["frame"].between(ball.frame - 25, ball.frame + 25 * ball.lasts)).any()
             for ball in real_turnovers.itertuples()]
    assert sum(agree) == 125  # of 130


def test_a_team_closes_in_five_seconds_and_opens_in_ten(real_tables, real_turnovers):
    found = {}
    for team in GOALKEEPERS:
        for side in ("lost_by", "won_by"):
            balls = real_turnovers[real_turnovers[side] == team]
            follows = average(change(around(real_tables[team], balls, ["width"], 0, 10, balls["lasts"])))["width"]
            found[team, side] = follows.loc[[5.0, 10.0]].tolist()
    assert found["home", "lost_by"] == pytest.approx([-5.8, -3.6], abs=0.05)
    assert found["away", "lost_by"] == pytest.approx([-5.3, -4.4], abs=0.05)
    assert found["home", "won_by"] == pytest.approx([5.9, 11.2], abs=0.05)
    assert found["away", "won_by"] == pytest.approx([7.6, 13.5], abs=0.05)


def test_event_windows_are_plain_pieces_of_the_table(real_tables, real_turnovers):
    table = real_tables["away"]
    windows = around(table, real_turnovers, ["line_height"], 2, 6, real_turnovers["lasts"])["line_height"]
    for number, ball in real_turnovers.iterrows():
        end = min(150, round(ball["lasts"] * 25) - 1)
        piece = table["line_height"].loc[ball["frame"] - 50:ball["frame"] + end]
        assert np.allclose(windows.loc[number].dropna(), piece[table["period"] == ball["period"]], rtol=0, atol=0)


@pytest.mark.parametrize("seconds", [300, 830, 1700])
def test_a_live_match_finds_the_same_turnovers(real_match, real_turnovers, seconds):
    so_far = real_match[(real_match["period"] == 1) & (real_match["timestamp"] <= seconds)]
    live = turnovers(so_far, team_in_possession(so_far), play_state(so_far, GOALKEEPERS))
    whole = real_turnovers[real_turnovers["period"] == 1]
    over = whole["timestamp"] + whole["lasts"] <= seconds - 8  # the labels need 8 s to be sure
    assert over.sum() > 5
    pd.testing.assert_frame_equal(live.iloc[:over.sum()], whole[over])
    # What is not over yet has no length, or it can still change.
    begun = whole["timestamp"] <= seconds - 8
    assert live.iloc[over.sum():begun.sum()]["frame"].tolist() == whole[begun & ~over]["frame"].tolist()
