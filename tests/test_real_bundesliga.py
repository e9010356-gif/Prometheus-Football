"""Two real Bundesliga matches of Fortuna Düsseldorf: against Hansa Rostock (10 September 2022, Day 27) and against
1. FC Nürnberg (15 October 2022, Day 30 and 31).

Skipped when they are not in data/raw (python get_data.py bundesliga). Somebody else knows the answers here: DFL has
written down who has the ball, and a local newspaper what the coaches have changed.
"""
import pytest

from prometheus import matches
from prometheus.camera import through_camera
from prometheus.changes import halves_of, player_moves, team_changes
from prometheus.dfl_adapter import load_match, written_down
from prometheus.evidence import metric_fact
from prometheus.half_time import new_places
from prometheus.normal_profile import learn, match_normals, places_apart
from prometheus.phases import phase_tables, play_state
from prometheus.places import changed_places, find_places, looks
from prometheus.possession import team_in_possession
from prometheus.schema import TEAMS, attack_direction, turn
from prometheus.team_metrics import match_metrics

NAME = "J03WOY"


@pytest.fixture(scope="module")
def rostock():
    """The match, who has the ball, the tables of Rostock, and what is normal for it in each half."""
    if not matches.is_here(NAME):
        pytest.skip("The Bundesliga matches are not in data/raw (python get_data.py bundesliga)")
    path, = matches.paths(NAME)
    match = load_match(path)
    owner = team_in_possession(match)
    phases = {"away": phase_tables(match_metrics(match), owner, play_state(match))["away"]}
    view = turn(match, attack_direction(match, "away"))
    seen = {("away", phase): looks(view, table, "away") for phase, table in phases["away"].items()}
    return path, owner, phases, seen, *match_normals(phases, seen)


def test_the_rule_and_dfl_agree_who_has_the_ball(rostock):
    path, owner, *_ = rostock
    dfl = written_down(path)
    asked = dfl["on"] & owner.notna()
    assert (owner[asked] == dfl.loc[asked, "owner"]).mean() == pytest.approx(0.910, abs=0.001)
    # How often the ball changes hands while the game goes on: the rule still misses the shortest touches.
    changes = [((one != one.shift()) & one.notna() & one.shift().notna()).sum()
               for one in (owner.where(dfl["on"]), dfl["owner"].where(dfl["on"]))]
    assert changes == [291, 344]


def test_rostock_has_another_formation_after_half_time(rostock):
    # "One of three defenders moved into midfield at half-time" (ddorf-aktuell.de, 10 September 2022). It is number 34.
    _, _, _, seen, normals, remembered = rostock
    apart = {phase: places_apart(remembered["away", phase, 2], remembered["away", phase, 1]).mean()
             for phase in ("with", "without")}
    assert apart == pytest.approx({"with": 8.5, "without": 4.8}, abs=0.05)
    assert all("places" in normals["away", phase, 2].changed for phase in ("with", "without"))
    rows = seen["away", "without"]
    moved = changed_places(find_places(rows, rows["period"]), "period", 1, 2)
    was, now = moved.loc["34 Lukas Fröde"]
    assert was <= 3 < now                                            # out of the back line


def test_a_live_match_knows_after_six_minutes_that_rostock_has_changed(rostock):
    # And it names the defender. He scores in this half, after 15:02. Until Day 33 it took 15 minutes to know anything.
    _, _, phases, seen, *_ = rostock

    def after(minutes):
        def so_far(rows):
            return rows[(rows["period"] == 1) | (rows["timestamp"] <= 60 * minutes)]

        split = {"away": {phase: so_far(table) for phase, table in phases["away"].items()}}
        looks_so_far = {key: so_far(rows) for key, rows in seen.items()}
        known = new_places(split, looks_so_far)
        moves = player_moves(looks_so_far, split, new_places=known)
        return known, moves.loc[(moves["period"] == 2) & (moves["minute"] == 0), "player_id"].tolist()

    assert after(5) == ({}, [])
    assert after(6) == ({"away": 6}, ["34 Lukas Fröde", "5 R. van Drongelen"])
    assert after(50) == ({"away": 6}, ["21 Anderson Lucoqui", "27 Frederic Ananou", "34 Lukas Fröde",
                                       "5 R. van Drongelen"])


@pytest.fixture(scope="module")
def nuernberg():
    """The match and its metric tables."""
    if not matches.is_here("J03WPY"):
        pytest.skip("The Bundesliga matches are not in data/raw (python get_data.py bundesliga)")
    match = load_match(*matches.paths("J03WPY"))
    return match, phase_tables(match_metrics(match), team_in_possession(match), play_state(match))


def test_the_players_who_go_to_another_place_against_nuernberg(nuernberg):
    # "... moving Karbownik into the centre" (ddorf-aktuell.de, 15 October 2022, about the Düsseldorf substitutions).
    # They come at 17:32. And at the end, 0-1 down, a centre-back goes up front, and a midfielder drops into his place.
    match, phases = nuernberg
    seen = {(team, phase): looks(turn(match, attack_direction(match, team)), table, team)
            for team in TEAMS for phase, table in phases[team].items()}
    found = player_moves(seen, phases)
    assert found[["team", "player_id", "period", "earliest", "latest"]].to_numpy().tolist() == [
        ["home", "8 M. Karbownik", 2, 17, 18], ["away", "36 L. Schleimer", 2, 33, 33],
        ["home", "31 M. Sobottka", 2, 44, 44], ["home", "5 C. Klarer", 2, 44, 44]]
    sobottka, klarer = found.iloc[2], found.iloc[3]
    assert klarer["was_ahead"] < -10 and klarer["now_ahead"] > 15
    assert sobottka["was_ahead"] > -5 and sobottka["now_ahead"] == pytest.approx(klarer["was_ahead"], abs=3)


def test_nuernberg_closes_up_in_the_second_half(nuernberg):
    # 40 m wide without the ball in the whole first half, and 34 m later on. The second half alone does not show that
    # clearly enough: it has to remember the first one. Nobody can tell whether it came suddenly.
    _, phases = nuernberg
    found = team_changes(phases)
    assert found[["team", "period", "minute", "metric", "pace"]].to_numpy().tolist() == [
        ["away", 2, 16, "width", ""], ["home", 2, 35.5, "gk_depth", ""]]
    assert [found["was_without"].iloc[0], found["now_without"].iloc[0]] == pytest.approx([40.0, 33.8], abs=0.05)
    alone = {team: {phase: table[table["period"] == 2] for phase, table in split.items()}
             for team, split in phases.items()}
    assert "width" not in team_changes(alone)["metric"].tolist()


def test_nuernberg_is_not_narrower_because_the_ball_is_nearer_to_its_goal(nuernberg):
    # After that the ball is 12 m nearer to its goal. But that explains one of the six meters.
    _, phases = nuernberg
    split = phases["away"]
    change, (*_, half) = team_changes({"away": split}).iloc[0].to_dict(), halves_of(split)
    fact = metric_fact(change, half, {phase: learn(table[table["period"] == 2]) for phase, table in split.items()}, split)
    assert fact["without"] == {"was": 40.0, "now": 33.8, "usual": 2.4, "expected": 39.0, "ball": [60.3, 48.1]}
    assert fact["with"]["expected"] > fact["with"]["was"] > fact["with"]["now"]      # with the ball it would be wider there


@pytest.mark.parametrize("width, found", [(70, [["away", "width"]]), (50, [])])
def test_when_somebody_zooms_in_no_team_has_changed(nuernberg, width, found):
    # From 24:00 of the second half on the camera only shows 70 m of the pitch, or 50. Then the goalkeeper is only in the
    # picture while the ball is near him, and with 50 m the whole team only while it stands close together. So every
    # average is another one. Until Day 37 these were changes: one with 70 m, and four with 50.
    match, phases = nuernberg
    owner, state = team_in_possession(match), play_state(match)
    direction = {team: attack_direction(match, team) for team in TEAMS}
    zoomed = phase_tables(match_metrics(through_camera(match, width), direction), owner, state)
    seen = {team: {phase: table.where((table["period"] == 1) | (table["timestamp"] <= 24 * 60), zoomed[team][phase])
                   for phase, table in split.items()} for team, split in phases.items()}
    keeper, there = (one["away"]["without"].query("period == 2 and timestamp > 1440")["gk_depth"] for one in (seen, phases))
    assert keeper.mean() < 0.7 * there.mean()                        # he has not moved, but it looks like that
    assert team_changes(seen)[["team", "metric"]].to_numpy().tolist() == found
