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


def test_the_changes_are_printed_in_time_order(capsys):
    when = {"period": 2, "begin": 36, "end": 37, "earliest": 24.5, "latest": 36.5, "strength": 40.0}
    width = {"team": "home", "kind": "team", "minute": 36.5, "pace": "", "metric": "width",
             "also": ["hull_area", "depth"], "was_with": 47.6, "now_with": 39.1, "was_without": 40.6,
             "now_without": 31.9}
    line = {"team": "away", "kind": "game", "minute": 30.0, "pace": "suddenly", "metric": "line_height", "also": [],
            "was_with": float("nan"), "now_with": 50.0, "was_without": 30.0, "now_without": 44.0}
    move = {"team": "home", "player_id": "5 C. Klarer", "minute": 35, "earliest": 35, "latest": 35, "meters": 32.4,
            "was_ahead": -13.0, "was_left": 5.0, "now_ahead": 20.0, "now_left": 3.0}
    context = pd.DataFrame([(1, 600.0, "goal", "away", "goal, away (a9)", 0, 1),
                            (2, 2090.0, "substitution", "home", "substitution, home (h12 for h2)", 0, 1),
                            (2, 2165.0, "goal", "home", "goal, home (h12)", 1, 1)],
                           columns=["period", "timestamp", "kind", "team", "what", "home", "away"])
    main.print_changes(pd.DataFrame([width | when, when | line]),
                       pd.DataFrame([when | move]).drop(columns=["begin", "end"]), {2: 48.3}, context)
    assert capsys.readouterr().out.splitlines() == [
        "  away, period 2, 30:00 (possible from 24:00 to 37:00), suddenly, at 0-1: the game is played in another place",
        "       Back line from own goal: 30.0 m -> 44.0 m without the ball",
        "  home, period 2, 35:00, at 0-1: 5 C. Klarer goes from back to front, 32 m",
        "       at the same time: substitution, home (h12 for h2)",
        "  home, period 2, 36:30 (possible from 24:00 to 37:00), suddenly or little by little, at 1-1: the team plays in "
        "another way",
        "       Width: 47.6 m -> 39.1 m with the ball, 40.6 m -> 31.9 m without the ball; also Hull area, Depth"]
    nothing = pd.DataFrame(columns=["team"])
    main.print_changes(nothing, nothing, {}, context)
    assert capsys.readouterr().out == "  nothing\n"
    # When it is known better when the width changes, it is also told what else happens then.
    main.print_changes(pd.DataFrame([width | when | {"earliest": 35.5}]), nothing, {2: 48.3}, context)
    assert capsys.readouterr().out.splitlines()[-1] == (
        "       at the same time: substitution, home (h12 for h2); goal, home (h12)")


@pytest.mark.parametrize("end, words", [(42, "42:00"), (49, "the end")])
def test_a_slow_change_has_a_beginning_and_an_end(end, words):
    # The half is 48:18 long, so minute 49 is its last one.
    one, = pd.DataFrame([{"begin": 6, "end": end, "minute": 24.0, "earliest": 9.0, "latest": 37.5,
                          "pace": "little by little"}]).itertuples()
    assert main.when_in_words(one, 48.3) == f"little by little from about 6:00 to {words}"


@pytest.mark.parametrize("level, answer", [(119, "-"), (120, "0.0 (level)")])
def test_too_little_play_at_the_same_score_is_no_answer(level, answer):
    # Level for ten minutes of the first half, but only for two of the second one. No other score is in both halves.
    table, rows = a_team([(600, 40), (600, 40)], [(level, 40), (1200 - level, 40)])
    state = pd.Series(table["period"].map({1: "ahead", 2: "behind"}), index=table.index)
    state[table["timestamp"] <= table["period"].map({1: 600, 2: level})] = "level"
    phases, seen = {"home": {"with": table}}, {("home", "with"): rows}
    found = main.half_time_changes(phases, seen, match_normals(phases, seen)[1], pd.DataFrame({"home_state": state}))
    assert found.loc["home with the ball", "at the same score"] == answer
