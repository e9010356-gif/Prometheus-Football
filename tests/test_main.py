"""main.py only measures and prints."""
import pathlib
import re
import subprocess
import sys

import pandas as pd
import pytest

import main
from hand_made import a_team
from prometheus.camera import hide
from prometheus.change_list import Entry
from prometheus.normal_profile import match_normals
from prometheus.schema import BALL
from small_match import NAME, small_match


def test_the_whole_program(capsys, monkeypatch, tmp_path):
    # From the positions to the list, for a match that is made up (small_match.py). Everybody knows what happens in it.
    monkeypatch.setattr(main, "load", lambda name: small_match())
    monkeypatch.chdir(tmp_path)
    main.main(NAME)
    lines = capsys.readouterr().out.splitlines()

    def after(words):
        return lines.index(next(line for line in lines if line.startswith(words))) + 1

    begin = after("  1. ") - 1
    assert lines[begin:lines.index("", begin)] == [
        # Without the substitution in the same minute this would not be clear enough.
        "  1. home, period 1, 25:00 (possible from 24:00 to 25:00), at 0-0: h7 goes 3 m up the pitch",
        "       at the same time: substitution, home (h13 for h3)",
        "       confidence medium, known at 38:00",
        "  2. away, at half-time, at 0-0: the team stands in another way",
        "       The ten places: moved by 4.3 m with the ball, 3.7 m without it",
        "       a2 goes from back to back right, 11 m",
        "       a5 goes from middle to back, 15 m",
        "       a1 goes from back to middle left, 14 m",
        "       a8 goes from middle right to middle, 14 m",
        "       confidence high, known at period 2, 3:00",
        # It is the home team that creeps back, but both of them see it.
        "  3. both teams, period 2, little by little from about 12:00 to the end, at 0-1: the teams play farther apart",
        "       Back line to opponents, home: 26.9 m -> 32.5 m with the ball, 27.1 m -> 32.6 m without the ball",
        "       Back line to opponents, away: 26.4 m -> 31.3 m with the ball, 26.1 m -> 31.7 m without the ball",
        "       away is not as usual from 26:00 to 40:00, 29 points: it lasts",
        "       home is not as usual from 27:00 to 40:00, 26 points: it lasts",
        "       confidence high, known at 28:00"]
    # The new places of the away team are its normal from then on. So it is as usual until the teams play farther apart.
    outside = [line.split() for line in lines if line.startswith(("away with the ball, P2", "away without the ball, P2"))]
    assert [int(words[words.index("of") - 1]) for words in outside] == [15, 14]
    # And nothing of the old ones is remembered, so its normal is less sure than that of the home team.
    home, away = ([float(one) for one in re.findall(r"\+/- (\S+)", lines[after(team) + 5])] for team in (
        "home                                         with P1", "away                                         with P1"))
    assert away[1] > home[1] and away[3] > home[3]
    assert (tmp_path / "profiles" / f"{NAME}.json").exists()
    assert "  0-1 at period 2, 10:00: goal, away (a5)" in lines
    assert table_after("What could it see?", lines, 5) == [
        ["period 1", "period 2"], ["a team drops back by 5 m", "3:00 to 37:00", "half-time to 37:00"],
        ["a home player goes 15 m somewhere else", "5:00 to 35:00", "half-time to 35:00"],
        ["an away player goes 15 m somewhere else", "5:00 to 35:00", "half-time to 35:00"],
        ["everybody in view", "40 of 40 min of play", "40 of 40 min of play"]]


def table_after(words, lines, rows):
    """A printed table as lists of words: the columns are separated by two spaces or more."""
    begin = next(number for number, line in enumerate(lines) if line.startswith(words)) + 2
    return [re.split(r"\s{2,}", line.strip()) for line in lines[begin:begin + rows]]


NOTHING = [[what, "no decision", "no decision"] for what in (
    "a team drops back by 5 m", "a home player goes 15 m somewhere else", "an away player goes 15 m somewhere else")]


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("gone", [
    pytest.param(lambda match: match["team"] == BALL, id="the ball is never in view"),
    pytest.param(lambda match: (match["team"] != BALL) & ~match["is_goalkeeper"], id="only the goalkeepers and the ball are"),
    pytest.param(lambda match: match["frame"] > 0, id="nothing is")])
def test_when_it_cannot_see_it_says_so(gone, capsys, monkeypatch, tmp_path):
    # Three things have changed in this match (above). Nobody can see them, so the answer is not "nothing has changed".
    match = small_match()
    monkeypatch.setattr(main, "load", lambda name: match._replace(positions=hide(match.positions, gone(match.positions))))
    monkeypatch.chdir(tmp_path)
    main.main(NAME)
    lines = capsys.readouterr().out.splitlines()
    begin = next(number for number, line in enumerate(lines) if line.startswith("What changes?"))
    assert lines[begin + 2:begin + 4] == ["  nothing", ""]
    assert table_after("What could it see?", lines, 5)[1:4] == NOTHING
    assert lines[-1].startswith("Done in")


def test_a_change_that_nobody_could_see_in_the_first_half(capsys, monkeypatch, tmp_path):
    # Player h7 goes up the pitch at 25:00 of the first half, more than in the usual small match. But the camera is off
    # from 12:00 on. After half-time he stands somewhere else, and nobody can say since when.
    match = small_match()
    positions = match.positions
    late = (positions["period"] == 1) & (positions["timestamp"] > 1500) | (positions["period"] == 2)
    side = positions["period"].map({1: 1, 2: -1})
    positions = positions.assign(x=positions["x"] + 12 * side.where(late & (positions["player_id"] == "h7"), 0))
    positions = hide(positions, (positions["period"] == 1) & (positions["timestamp"] > 720))
    monkeypatch.setattr(main, "load", lambda name: match._replace(positions=positions))
    monkeypatch.chdir(tmp_path)
    main.main(NAME)
    lines = capsys.readouterr().out.splitlines()
    home = next(number for number, line in enumerate(lines) if ". home, at half-time" in line)
    assert lines[home + 2:home + 5] == ["       h7 goes from middle left to front left, 14 m",
                                        "       or before that: in the first half nobody could have seen it",
                                        "       confidence high, known at period 2, 5:00"]
    assert table_after("What could it see?", lines, 5)[2:] == [
        ["a home player goes 15 m somewhere else", "no decision", "half-time to 35:00"],
        ["an away player goes 15 m somewhere else", "no decision", "half-time to 35:00"],
        ["everybody in view", "12 of 12 min of play", "40 of 40 min of play"]]


def test_from_when_on_a_change_of_the_first_half_could_not_be_seen(capsys):
    # The first half is 47 minutes long. Until 38:00 is as good as it gets, until 30:00 is not.
    moves = [Entry("home", 2, 0, 0, 0, 6, [MOVE | {"minute": 0, "earliest": 0, "latest": 0}])]
    for last, text in ((38, None), (30, "in the first half nobody could have seen it after 30:00"), (None, "seen it")):
        could = pd.DataFrame({"home": [(8, last) if last else None, (0, 40)]}, index=[1, 2])
        main.print_list(moves, {1: 47.0, 2: 48.3}, CONTEXT, APART, could)
        more = [line for line in capsys.readouterr().out.splitlines() if "or before that" in line]
        assert len(more) == bool(text) and all(line.endswith(text) for line in more)


@pytest.mark.parametrize("broken, problem", [
    ({"positions": lambda rows: rows.assign(confidence=2.0)}, "confidence must be between"),
    ({"events": lambda events: events.iloc[::-1]}, "events must be in time order")])
def test_it_refuses_data_in_another_format(broken, problem, monkeypatch):
    match = small_match()
    match = match._replace(**{part: change(getattr(match, part)) for part, change in broken.items()})
    monkeypatch.setattr(main, "load", lambda name: match)
    with pytest.raises(ValueError, match=problem):
        main.main(NAME)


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


def test_both_teams(capsys):
    closer = {"kind": "both", "metric": "line_opp_gap", "also": [], "minute": 35, "earliest": 34.5, "latest": 36,
              "pace": "suddenly", "strength": 80.0, "was_with": 20.0, "now_with": 16.0, "was_without": 19.0,
              "now_without": 15.0}
    count = {"kind": "team", "team": "away", "begin": 2400.0, "end": 2760.0, "points": 9, "verdict": "lasting",
             "about": {"line_opp_gap": False}}
    assert printed([Entry("both", 2, 35, 34.5, 36, 40, metrics=[closer | {"team": "away"}, closer | {"team": "home"}],
                          counted=[count])], capsys) == [
        "  1. both teams, period 2, 35:00 (possible from 34:00 to 36:00), suddenly, at 0-1: the teams play closer together",
        "       Back line to opponents, away: 20.0 m -> 16.0 m with the ball, 19.0 m -> 15.0 m without the ball",
        "       Back line to opponents, home: 20.0 m -> 16.0 m with the ball, 19.0 m -> 15.0 m without the ball",
        "       at the same time: substitution, home (h12 for h2); goal, home (h12)",
        "       away is not as usual from 40:00 to 46:00, 9 points: it lasts",
        "       confidence high, known at 40:00"]
    only = printed([Entry("both", 2, 37.5, 35, 40, 46, counted=[count | {"about": {"line_opp_gap": True}}])], capsys)
    assert only[0] == "  1. both teams, period 2, between 35:00 and 40:00, at 1-1: the teams play farther apart"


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
