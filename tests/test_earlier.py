"""Does a team stand as in its earlier matches? On files that main.py would have saved."""
import numpy as np
import pandas as pd
import pytest

import main
from hand_made import NAMES, SPOTS, a_normal, a_table, players
from prometheus.earlier import earlier_matches, whole_match
from prometheus.normal_profile import learn, save_normals
from prometheus.places import ENOUGH

CLUB, FIRST, SECOND, THIRD = "Fortuna Düsseldorf", "J03WOH", "J03WOY", "J03WPY"
DEEPER = SPOTS + np.array([(0, 0)] * 4 + [(-8, 0)] * 4 + [(0, 0)] * 2)  # the midfield 8 m nearer to the back line


def a_match(home, away=SPOTS, seconds=(600, 600)):
    """The normals of both halves, for places that stay the same. home: the spots, or one of them for each half."""
    halves = {"home": home if isinstance(home, tuple) else (home, home), "away": (away, away)}
    elsewhere = {"with": np.array([(0, 6), (0, -6)] * 5), "without": 0}  # with the ball the team stands in another way
    return {(team, phase, period): a_normal(length, 40, spots[period - 1] + elsewhere[phase])
            for team, spots in halves.items() for phase in elsewhere for period, length in enumerate(seconds, start=1)}


def saved(folder, match, normals, home=CLUB, away="somebody"):
    save_normals(folder / f"{match}.json", match, normals, {"home": home, "away": away})


def test_both_halves_count_for_as_long_as_they_are():
    places = whole_match(a_match((SPOTS, DEEPER), seconds=(300, 900)), "home")
    assert (places["ahead"] - SPOTS[:, 0]).tolist() == pytest.approx([0] * 4 + [-6] * 4 + [0] * 2)
    assert places["left"].tolist() == pytest.approx(SPOTS[:, 1].tolist())


def test_a_half_that_does_not_know_its_places_does_not_count():
    normals = a_match((SPOTS, DEEPER), seconds=(600, 900))
    hardly_seen = learn(a_table([(900, 40)]), players(ENOUGH - 1, DEEPER))  # all ten were in view for 29 seconds
    places = whole_match(normals | {("home", "without", 2): hardly_seen}, "home")
    assert places["ahead"].tolist() == pytest.approx(SPOTS[:, 0].tolist())
    never = {key: hardly_seen for key in normals}
    assert whole_match(never, "home").empty


def test_the_matches_before_this_one_in_time_order(tmp_path):
    saved(tmp_path, SECOND, a_match(DEEPER), away="Rostock")
    saved(tmp_path, FIRST, a_match(SPOTS), away="Regensburg")
    today = whole_match(a_match(SPOTS), "home")
    found = earlier_matches(THIRD, CLUB, today, tmp_path)
    assert found["match"].tolist() == [FIRST, SECOND] and found["against"].tolist() == ["Regensburg", "Rostock"]
    assert found["apart"].tolist() == pytest.approx([0, 4 * 8 / 10])
    assert earlier_matches(SECOND, CLUB, today, tmp_path)["match"].tolist() == [FIRST]   # not itself, and nothing later
    for name in (FIRST, "Sample_Game_1"):                            # the first one, and one without a date
        assert earlier_matches(name, CLUB, today, tmp_path).empty


def test_the_club_may_have_been_the_guest(tmp_path):
    saved(tmp_path, FIRST, a_match(DEEPER, away=SPOTS), home="Bochum", away=CLUB)
    found = earlier_matches(SECOND, CLUB, whole_match(a_match(SPOTS), "home"), tmp_path)
    assert found[["match", "against", "apart"]].iloc[0].tolist() == [FIRST, "Bochum", 0]
    assert earlier_matches(SECOND, "Köln", whole_match(a_match(SPOTS), "home"), tmp_path).empty


def test_a_match_that_is_not_measured_yet_is_named(tmp_path):
    (tmp_path / f"{SECOND}.json").write_text('{"version": 2, "normals": []}', encoding="utf-8")  # from an older program
    found = earlier_matches(THIRD, CLUB, whole_match(a_match(SPOTS), "home"), tmp_path)
    assert found["match"].tolist() == [FIRST, SECOND] and found["apart"].isna().all()


def test_no_answer_after_a_red_card(tmp_path):
    nine = learn(a_table([(600, 40)]), players(600, SPOTS[1:], NAMES[1:]))
    saved(tmp_path, FIRST, {("home", "without", 1): nine})
    found = earlier_matches(SECOND, CLUB, whole_match(a_match(SPOTS), "home"), tmp_path)
    assert found["match"].tolist() == [FIRST] and pd.isna(found["apart"].iloc[0])


def test_what_main_prints(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    clubs = {"home": CLUB, "away": "Nürnberg"}
    main.print_earlier_matches(FIRST, clubs, a_match(SPOTS))
    main.print_earlier_matches("Sample_Game_1", {}, a_match(SPOTS))
    assert capsys.readouterr().out == ""                             # nothing to compare with: not a word
    saved(tmp_path / "profiles", FIRST, a_match(DEEPER), away="Regensburg")
    main.print_earlier_matches(THIRD, clubs, a_match(SPOTS))
    printed = capsys.readouterr().out.splitlines()
    assert printed[-3:] == [f"  home, {CLUB}", "    J03WOH: 3.2 m, against Regensburg",
                            "    J03WOY: not measured yet, this does it: python main.py J03WOY"]
