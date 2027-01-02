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
from prometheus.normal_profile import match_normals
from prometheus.record import load_record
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
    assert f"Saved for the report, every change with the evidence for it: reports/{NAME}.json" in lines
    record = load_record(tmp_path / "reports" / f"{NAME}.json")
    main.print_list(record["changes"], {1: 40.0, 2: 40.0})
    assert capsys.readouterr().out.splitlines() == lines[begin:lines.index("", begin)]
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
    assert f"This command makes one page of it, with pictures: python report.py {NAME}" in lines  # it says what nobody could see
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


def test_a_whole_team_that_drops_back_at_half_time(capsys, monkeypatch, tmp_path):
    # Both teams see that, so it is a change of both. Until Day 38 the program stopped here: it asked since when nobody
    # could have seen "both" go somewhere else.
    match = small_match()
    positions = match.positions
    home = (positions["team"] == "home") & ~positions["is_goalkeeper"] & (positions["period"] == 2)
    positions = positions.assign(x=positions["x"] + 12 * home)       # the home team attacks to the left now
    monkeypatch.setattr(main, "load", lambda name: match._replace(positions=positions))
    monkeypatch.chdir(tmp_path)
    main.main(NAME)
    lines = capsys.readouterr().out.splitlines()
    assert any(line.endswith("both teams, at half-time, at 0-0: the teams play farther apart") for line in lines)
    assert lines[-1].startswith("Done in")


def test_at_half_time_the_first_half_is_enough(capsys, monkeypatch, tmp_path):
    # A coach has fifteen minutes then. Until Day 39 the program found the change, and then it stopped with an error,
    # because there was no second half to compare with.
    match = small_match()
    first = match._replace(positions=match.positions[match.positions["period"] == 1],
                           events=match.events[(match.events["period"] == 1) & (match.events["team"] == "home")])
    monkeypatch.setattr(main, "load", lambda name: first)
    monkeypatch.chdir(tmp_path)
    main.main(NAME)
    lines = capsys.readouterr().out.splitlines()
    assert [line for line in lines if line.startswith("  1. ") or line.startswith("  2. ")] == [
        "  1. home, period 1, 25:00 (possible from 24:00 to 25:00), at 0-0: h7 goes 3 m up the pitch"]
    begin = next(number for number, line in enumerate(lines) if line.startswith("What is different after half-time"))
    assert [line.split()[-1] for line in lines[begin + 3:begin + 7]] == ["-"] * 4
    assert ["Passes completed (%)", "100", "-"] in [re.split(r"\s{2,}", line.strip()) for line in lines]
    assert lines[-1].startswith("Done in")
    assert f"This command makes one page of it, with pictures: python report.py {NAME}" in lines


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


# ---------------------------------------------------------------- the list, from the changes of a record (record.py)

MINUTES = {1: 47.0, 2: 48.3}
WIDTH = {"about": "metric", "team": "home", "metric": "width", "name": "Width", "also": ["hull_area", "depth"], "begin": 36,
         "end": 37, "minute": 36.5, "earliest": 24.5, "latest": 36.5, "pace": "", "with": {"was": 47.6, "now": 39.1},
         "without": {"was": 40.6, "now": 31.9}}
KLARER = {"player": "5 C. Klarer", "minute": 35, "earliest": 35, "latest": 35, "words": "from back to front, 32 m"}


def count(begin, end, points, lasts=True, team="home"):
    return {"about": "count", "team": team, "begin": begin, "end": end, "points": points, "lasts": lasts}


def moves(*players):
    return {"about": "players", "moves": [*players]}


def a_change(kind, team, when, known, *facts, period=2, score=(0, 1), confidence="medium", **more):
    """One of the changes of a record, as far as the words need it. when: one minute, or (minute, earliest, latest)"""
    minute, earliest, latest = when if isinstance(when, tuple) else (when, when, when)
    return {"kind": kind, "team": team, "farther": None, "period": period, "minute": minute, "earliest": earliest,
            "latest": latest, "known": known, "unseen_since": None, "score": dict(zip(("home", "away"), score)),
            "same_time": [], "confidence": confidence, "facts": [*facts]} | more


def printed(changes, capsys):
    main.print_list(changes, MINUTES)
    return capsys.readouterr().out.splitlines()


def test_a_change_of_everything_is_one_entry(capsys):
    teammate = {"player": "7", "minute": 36, "earliest": 36, "latest": 36, "words": "from middle right to middle left, 22 m"}
    assert printed([a_change("team", "home", (35, 35, 36), 40, WIDTH, moves(KLARER, teammate), count(37, 46, 12),
                             confidence="high", same_time=["substitution, home (h12 for h2)", "goal, home (h12)"])],
                   capsys) == [
        "  1. home, period 2, 35:00 to 36:00, at 0-1: the team plays in another way",
        "       Width: 47.6 m -> 39.1 m with the ball, 40.6 m -> 31.9 m without the ball; also Hull area, Depth",
        "       5 C. Klarer goes from back to front, 32 m (35:00)",
        "       7 goes from middle right to middle left, 22 m (36:00)",
        "       at the same time: substitution, home (h12 for h2); goal, home (h12)",
        "       not as usual from 37:00 to 46:00, 12 points: it lasts",
        "       confidence high, known at 40:00"]


def test_one_player_or_one_metric(capsys):
    line = WIDTH | {"metric": "line_height", "name": "Back line from own goal", "also": [], "with": None,
                    "without": {"was": 30.0, "now": 44.0}, "pace": "suddenly", "minute": 30}
    assert printed([a_change("game", "away", (30, 24.5, 36.5), 43, line), a_change("players", "home", 35, 39, moves(KLARER)),
                    a_change("team", "home", (36.5, 24.5, 36.5), 44, WIDTH, score=(1, 1))], capsys) == [
        "  1. away, period 2, 30:00 (possible from 24:00 to 37:00), suddenly, at 0-1: the game is played in another place",
        "       Back line from own goal: 30.0 m -> 44.0 m without the ball",
        "       confidence medium, known at 43:00",
        "  2. home, period 2, 35:00, at 0-1: 5 C. Klarer goes from back to front, 32 m",
        "       confidence medium, known at 39:00",
        "  3. home, period 2, 36:30 (possible from 24:00 to 37:00), suddenly or little by little, at 1-1: the team plays "
        "in another way",
        "       Width: 47.6 m -> 39.1 m with the ball, 40.6 m -> 31.9 m without the ball; also Hull area, Depth",
        "       confidence medium, known at 44:00"]


def test_at_half_time(capsys):
    both = [KLARER | {"player": name, "minute": 0} for name in ("34 Lukas Fröde", "5")]
    places = {"about": "places", "with": {"moved": 8.5}, "without": {"moved": 4.8}}
    assert printed([a_change("team", "home", 0, 6, places, moves(*both), confidence="high"),
                    a_change("players", "away", 0, 8, moves(*both), confidence="high"),
                    a_change("team", "away", 0, 9, places | {"with": None})], capsys) == [
        "  1. home, at half-time, at 0-1: the team stands in another way",
        "       The ten places: moved by 8.5 m with the ball, 4.8 m without it",
        "       34 Lukas Fröde goes from back to front, 32 m",
        "       5 goes from back to front, 32 m",
        "       confidence high, known at period 2, 6:00",
        "  2. away, at half-time, at 0-1: 2 players go to another place",
        "       34 Lukas Fröde goes from back to front, 32 m",
        "       5 goes from back to front, 32 m",
        "       confidence high, known at period 2, 8:00",
        "  3. away, at half-time, at 0-1: the team stands in another way",
        "       The ten places: moved by 4.8 m without it",
        "       confidence medium, known at period 2, 9:00"]
    # A minute later it has a time of its own.
    both[1]["minute"] = 1
    lines = printed([a_change("players", "home", (0, 0, 1), 6, moves(*both))], capsys)
    assert lines[0] == "  1. home, period 2, 0:00 to 1:00, at 0-1: 2 players go to another place"
    assert lines[-1] == "       confidence medium, known at 6:00"


def test_it_may_have_been_earlier_when_nobody_could_see_it(capsys):
    for since, words in ((30, "       or before that: in the first half nobody could have seen it after 30:00"),
                         (0, "       or before that: in the first half nobody could have seen it")):
        lines = printed([a_change("players", "home", 0, 6, moves(KLARER | {"minute": 0}), unseen_since=since,
                                  same_time=["substitution, home (h13 for h3)"])], capsys)
        assert lines[1:3] == [words, "       at the same time: substitution, home (h13 for h3)"]


def test_both_teams(capsys):
    gap = {"about": "metric", "metric": "line_opp_gap", "name": "Back line to opponents", "also": [], "minute": 35,
           "earliest": 34.5, "latest": 36, "pace": "suddenly", "with": {"was": 20.0, "now": 16.0},
           "without": {"was": 19.0, "now": 15.0}}
    assert printed([a_change("both", "both", (35, 34.5, 36), 40, gap | {"team": "away"}, gap | {"team": "home"},
                             count(40, 46, 9, team="away"), farther=False, confidence="high")], capsys) == [
        "  1. both teams, period 2, 35:00 (possible from 34:00 to 36:00), suddenly, at 0-1: the teams play closer together",
        "       Back line to opponents, away: 20.0 m -> 16.0 m with the ball, 19.0 m -> 15.0 m without the ball",
        "       Back line to opponents, home: 20.0 m -> 16.0 m with the ball, 19.0 m -> 15.0 m without the ball",
        "       away is not as usual from 40:00 to 46:00, 9 points: it lasts",
        "       confidence high, known at 40:00"]
    only = printed([a_change("both", "both", (37.5, 35, 40), 46, count(40, 46, 9), farther=True, score=(1, 1))], capsys)
    assert only[0] == "  1. both teams, period 2, between 35:00 and 40:00, at 1-1: the teams play farther apart"


def test_what_only_the_count_has_seen_and_nothing(capsys):
    assert printed([a_change("team", "home", (17.5, 15, 20), 25, count(20, 25, 9), period=1)], capsys) == [
        "  1. home, period 1, between 15:00 and 20:00, at 0-1: the team plays in another way",
        "       not as usual from 20:00 to 25:00, 9 points: it lasts",
        "       confidence medium, known at 25:00"]
    assert printed([], capsys) == ["  nothing"]
    nearly = a_change("players", "home", 35, 40, moves(KLARER), count(9, 25, 6, lasts=False), period=1)
    assert printed([nearly], capsys)[1] == "       not as usual from 09:00 to 25:00, 6 points: but the half is over"


@pytest.mark.parametrize("end, words", [(42, "42:00"), (49, "the end")])
def test_a_slow_change_has_a_beginning_and_an_end(end, words):
    # The half is 48:18 long, so minute 49 is its last one.
    slowly = WIDTH | {"begin": 6, "end": end, "minute": 24, "earliest": 9, "latest": 37.5, "pace": "little by little"}
    assert main.when_in_words(a_change("team", "home", (24, 9, 37.5), 43, slowly), MINUTES[2]) == (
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
