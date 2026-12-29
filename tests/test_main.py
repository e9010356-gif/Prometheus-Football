"""main.py only measures and prints."""
import pathlib
import subprocess
import sys

import pandas as pd
import pytest

import main
from hand_made import a_team
from prometheus.normal_profile import match_normals


def test_the_numbers_do_not_need_the_drawing_library():
    # Pictures are made by the scripts in checks/. Whoever only wants the numbers should not wait for matplotlib.
    code = "import sys, main; print('matplotlib' in sys.modules)"
    project = pathlib.Path(__file__).parents[1]
    result = subprocess.run([sys.executable, "-c", code], cwd=project, capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "False"


@pytest.mark.parametrize("level, answer", [(119, "-"), (120, "0.0 (level)")])
def test_too_little_play_at_the_same_score_is_no_answer(level, answer):
    # Level for ten minutes of the first half, but only for two of the second one. No other score is in both halves.
    table, rows = a_team([(600, 40), (600, 40)], [(level, 40), (1200 - level, 40)])
    state = pd.Series(table["period"].map({1: "ahead", 2: "behind"}), index=table.index)
    state[table["timestamp"] <= table["period"].map({1: 600, 2: level})] = "level"
    phases, seen = {"home": {"with": table}}, {("home", "with"): rows}
    found = main.half_time_changes(phases, seen, match_normals(phases, seen)[1], pd.DataFrame({"home_state": state}))
    assert found.loc["home with the ball", "at the same score"] == answer
