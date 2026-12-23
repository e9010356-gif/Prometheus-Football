"""Passes, shots, goals and the score, counted by hand on a tiny list of events."""
import numpy as np
import pandas as pd
import pytest

from prometheus.event_metrics import event_counts, half_totals, score_timeline
from prometheus.schema import validate_events
from prometheus.time_windows import frames_in, window_means

HAPPENED = [  # (period, seconds, team, type, outcome)
    (1, 10, "home", "pass", "complete"),
    (1, 12, "home", "pass", "complete"),
    (1, 14, "home", "pass", "incomplete"),
    (1, 14, "away", "touch", "complete"),     # not a pass
    (1, 20, "away", "pass", "complete"),
    (1, 30, "away", "pass", "out"),
    (1, 40, "home", "clearance", "complete"),  # not a pass either
    (1, 50, "home", "shot", "goal"),          # 1-0
    (1, 70, "away", "shot", "saved"),
    (1, 80, "away", "shot", "off_target"),
    (2, 5, "home", "pass", "complete"),
    (2, 15, "home", "own_goal", "goal"),      # 1-1
    (2, 25, "away", "pass", "complete"),
    (2, 35, "away", "shot", "goal"),          # 1-2
    (2, 45, "home", "shot", "blocked"),
]


@pytest.fixture
def events():
    """The list above in the common event format: every event lasts a second and goes 10 m."""
    period, seconds, team, kind, outcome = (np.array(column) for column in zip(*HAPPENED))
    frame = seconds * 25 + (period - 1) * 3000  # two minutes per half
    return pd.DataFrame({
        "period": period, "type": kind, "outcome": outcome, "team": team,
        "player_id": [f"{t}_1" for t in team], "receiver_id": None,
        "frame": frame, "timestamp": seconds.astype(float), "start_x": 0.0, "start_y": 0.0,
        "end_frame": frame + 25, "end_timestamp": seconds + 1.0, "end_x": 10.0, "end_y": 0.0,
    })


def test_the_list_is_in_the_common_format(events):
    assert validate_events(events)


def test_totals_per_half(events):
    totals = half_totals(events)
    columns = ["passes", "passes_complete", "shots", "shots_on_target", "goals"]
    assert totals.loc[("home", 1), columns].tolist() == [3, 2, 1, 1, 1]
    assert totals.loc[("away", 1), columns].tolist() == [2, 1, 2, 1, 0]
    assert totals.loc[("home", 2), columns].tolist() == [1, 1, 1, 0, 0]
    assert totals.loc[("away", 2), columns].tolist() == [1, 1, 1, 1, 2]  # their goal and the own goal
    assert totals["pass_accuracy"].tolist() == pytest.approx([200 / 3, 100, 50, 100])


def test_a_half_without_passes_has_no_accuracy(events):
    quiet = events[~((events["team"] == "away") & (events["period"] == 2) & (events["type"] == "pass"))]
    totals = half_totals(quiet)
    assert totals.loc[("away", 2), "passes"] == 0
    assert np.isnan(totals.loc[("away", 2), "pass_accuracy"])  # no answer instead of 0%


def test_the_score_after_every_goal(events):
    goals = score_timeline(events)
    assert list(zip(goals["home"], goals["away"])) == [(1, 0), (1, 1), (1, 2)]
    assert goals["team"].tolist() == ["home", "away", "away"]
    assert goals["player_id"].tolist() == ["home_1", "home_1", "away_1"]  # the own goal: a home player
    assert goals["own_goal"].tolist() == [False, True, False]
    assert goals["timestamp"].tolist() == [50, 15, 35]


def test_a_match_without_goals_has_an_empty_timeline(events):
    assert len(score_timeline(events[events["outcome"] != "goal"])) == 0


def test_counts_per_frame_work_with_the_windows(events):
    n = 3000  # frames in two minutes
    table = pd.DataFrame({"period": np.repeat([1, 2], n), "timestamp": np.tile(np.arange(1, n + 1) / 25, 2)},
                         index=pd.RangeIndex(1, 2 * n + 1, name="frame"))
    counts = event_counts(events, table, "home")
    assert counts.sum().to_dict() == {"passes": 4, "passes_complete": 3, "shots": 2}
    assert counts.loc[10 * 25, "passes"] == 1  # in the frame where the pass starts
    per_minute = window_means(table.join(counts), ["passes"], 1)["passes"] * frames_in(table, 1)
    assert per_minute.loc[60 * 25] == pytest.approx(3)        # three passes in the first minute
    assert per_minute.loc[74 * 25 - 1] == pytest.approx(1)    # just before 1:14 only the last one is left
    assert per_minute.loc[n] == pytest.approx(0)              # none in the second minute
