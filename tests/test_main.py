"""main.py only measures and prints."""
import pathlib
import subprocess
import sys

import pandas as pd
import pytest

import main
from hand_made import a_team
from prometheus.change_list import Entry
from prometheus.normal_profile import match_normals


def test_the_numbers_do_not_need_the_drawing_library():
    # Pictures are made by the scripts in checks/. Whoever only wants the numbers should not wait for matplotlib.
    code = "import sys, main; print('matplotlib' in sys.modules)"
    project = pathlib.Path(__file__).parents[1]
    result = subprocess.run([sys.executable, "-c", code], cwd=project, capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "False"


CONTEXT = pd.DataFrame([(1, 600.0, "goal", "away", "goal, away (a9)", 0, 1),
                        (2, 0.04, "half_time", None, "half-time", 0, 1),
                        (2, 0.04, "substitution", "home", "substitution, home (h13 for h3)", 0, 1),
                        (2, 2090.0, "substitution", "home", "substitution, home (h12 for h2)", 0, 1),
                        (2, 2165.0, "goal", "home", "goal, home (h12)", 1, 1)],
                       columns=["period", "timestamp", "kind", "team", "what", "home", "away"])
APART = {"home": {"with": 8.5, "without": 4.8}, "away": {"with": 1.0, "without": 1.0}}
WIDTH = {"kind": "team", "metric": "width", "also": ["hull_area", "depth"], "begin": 36, "end": 37, "minute": 36.5,
         "earliest": 24.5, "latest": 36.5, "pace": "", "strength": 40.0, "was_with": 47.6, "now_with": 39.1,
         "was_without": 40.6, "now_without": 31.9}
MOVE = {"player_id": "5 C. Klarer", "minute": 35, "earliest": 35, "latest": 35, "meters": 32.4, "strength": 100.0,
        "was_ahead": -13.0, "was_left": 5.0, "now_ahead": 20.0, "now_left": 3.0}


def printed(entries, capsys):
    main.print_list(entries, {1: 47.0, 2: 48.3}, CONTEXT, APART)
    return capsys.readouterr().out.splitlines()


def test_a_change_of_everything_is_one_entry(capsys):
    count = {"kind": "team", "begin": 2220.0, "end": 2760.0, "points": 12, "verdict": "lasting"}
    teammate = MOVE | {"player_id": "Player7", "minute": 36, "was_left": -10.0, "now_left": 12.0, "was_ahead": 0.0,
                       "now_ahead": 0.0, "meters": 22.0}
    assert printed([Entry("home", 2, 35, 35, 36, 40, [MOVE, teammate], [WIDTH], [count])], capsys) == [
        "  1. home, period 2, 35:00 to 36:00, at 0-1: the team plays in another way",
        "       Width: 47.6 m -> 39.1 m with the ball, 40.6 m -> 31.9 m without the ball; also Hull area, Depth",
        "       35:00 5 C. Klarer goes from back to front, 32 m",
        "       36:00 7 goes from middle right to middle left, 22 m",
        "       at the same time: substitution, home (h12 for h2); goal, home (h12)",
        "       not as usual from 37:00 to 46:00, 12 points: it lasts",
        "       confidence high, known at 40:00"]


def test_one_player_or_one_metric(capsys):
    line = WIDTH | {"kind": "game", "metric": "line_height", "also": [], "was_with": float("nan"),
                    "now_with": 50.0, "was_without": 30.0, "now_without": 44.0, "pace": "suddenly", "minute": 30}
    assert printed([Entry("away", 2, 30, 24.5, 36.5, 43, [], [line]), Entry("home", 2, 35, 35, 35, 39, [MOVE]),
                    Entry("home", 2, 36.5, 24.5, 36.5, 44, [], [WIDTH])], capsys) == [
        "  1. away, period 2, 30:00 (possible from 24:00 to 37:00), suddenly, at 0-1: the game is played in another place",
        "       Back line from own goal: 30.0 m -> 44.0 m without the ball",
        "       confidence medium, known at 43:00",
        "  2. home, period 2, 35:00, at 0-1: 5 C. Klarer goes from back to front, 32 m",
        "       at the same time: substitution, home (h12 for h2)",
        "       confidence medium, known at 39:00",
        "  3. home, period 2, 36:30 (possible from 24:00 to 37:00), suddenly or little by little, at 1-1: the team plays "
        "in another way",
        "       Width: 47.6 m -> 39.1 m with the ball, 40.6 m -> 31.9 m without the ball; also Hull area, Depth",
        "       confidence medium, known at 44:00"]


def test_at_half_time(capsys):
    moves = [MOVE | {"player_id": name, "minute": 0} for name in ("34 Lukas Fröde", "Player5")]
    assert printed([Entry("home", 2, 0, 0, 0, 6, moves, places=6), Entry("away", 2, 0, 0, 0, 8, moves)], capsys) == [
        "  1. home, at half-time, at 0-1: the team stands in another way",
        "       The ten places: moved by 8.5 m with the ball, 4.8 m without it",
        "       34 Lukas Fröde goes from back to front, 32 m",
        "       5 goes from back to front, 32 m",
        "       at the same time: substitution, home (h13 for h3)",
        "       confidence high, known at period 2, 6:00",
        "  2. away, at half-time, at 0-1: 2 players go to another place",
        "       34 Lukas Fröde goes from back to front, 32 m",
        "       5 goes from back to front, 32 m",
        "       at the same time: substitution, home (h13 for h3)",
        "       confidence high, known at period 2, 8:00"]
    # A minute later it has a time of its own.
    moves[1]["minute"] = 1
    lines = printed([Entry("home", 2, 0, 0, 1, 6, moves)], capsys)
    assert lines[0] == "  1. home, period 2, 0:00 to 1:00, at 0-1: 2 players go to another place"
    assert lines[-1] == "       confidence high, known at 6:00"


def test_what_only_the_count_has_seen_and_nothing(capsys):
    count = {"kind": "team", "begin": 1200.0, "end": 1500.0, "points": 9, "verdict": "lasting"}
    assert printed([Entry("home", 1, 17.5, 15, 20, 25, counted=[count])], capsys) == [
        "  1. home, period 1, between 15:00 and 20:00, at 0-1: the team plays in another way",
        "       not as usual from 20:00 to 25:00, 9 points: it lasts",
        "       confidence medium, known at 25:00"]
    assert printed([], capsys) == ["  nothing"]
    nearly = count | {"verdict": "open", "points": 6}
    assert printed([Entry("home", 1, 35, 35, 35, 40, [MOVE], counted=[nearly])], capsys)[1] == (
        "       not as usual from 20:00 to 25:00, 6 points: but the half is over")


@pytest.mark.parametrize("end, words", [(42, "42:00"), (49, "the end")])
def test_a_slow_change_has_a_beginning_and_an_end(end, words):
    # The half is 48:18 long, so minute 49 is its last one.
    slowly = WIDTH | {"begin": 6, "end": end, "minute": 24, "earliest": 9, "latest": 37.5, "pace": "little by little"}
    assert main.when_in_words(Entry("home", 2, 24, 9, 37.5, 43, metrics=[slowly]), 48.3) == (
        f"period 2, little by little from about 6:00 to {words}")


@pytest.mark.parametrize("level, answer", [(119, "-"), (120, "0.0 (level)")])
def test_too_little_play_at_the_same_score_is_no_answer(level, answer):
    # Level for ten minutes of the first half, but only for two of the second one. No other score is in both halves.
    table, rows = a_team([(600, 40), (600, 40)], [(level, 40), (1200 - level, 40)])
    state = pd.Series(table["period"].map({1: "ahead", 2: "behind"}), index=table.index)
    state[table["timestamp"] <= table["period"].map({1: 600, 2: level})] = "level"
    phases, seen = {"home": {"with": table}}, {("home", "with"): rows}
    found = main.half_time_changes(phases, seen, match_normals(phases, seen)[1], pd.DataFrame({"home_state": state}))
    assert found.loc["home with the ball", "at the same score"] == answer
