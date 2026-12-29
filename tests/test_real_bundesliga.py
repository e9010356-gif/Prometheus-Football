"""A real Bundesliga match: Fortuna Düsseldorf - Hansa Rostock, 10 September 2022 (Day 27).

Skipped when it is not in data/raw (python get_data.py bundesliga). Somebody else knows the answers here: DFL has
written down who has the ball, and a local newspaper what the Rostock coach has changed at half-time.
"""
import pytest

from prometheus import matches
from prometheus.dfl_adapter import load_match, written_down
from prometheus.normal_profile import match_normals, places_apart
from prometheus.phases import phase_tables, play_state
from prometheus.places import changed_places, find_places, looks
from prometheus.possession import team_in_possession
from prometheus.schema import attack_direction, turn
from prometheus.team_metrics import match_metrics

NAME = "J03WOY"


@pytest.fixture(scope="module")
def rostock():
    """The match, who has the ball, and what is normal for Rostock in each half."""
    if not matches.is_here(NAME):
        pytest.skip("The Bundesliga matches are not in data/raw (python get_data.py bundesliga)")
    path, = matches.paths(NAME)
    match = load_match(path)
    owner = team_in_possession(match)
    phases = {"away": phase_tables(match_metrics(match), owner, play_state(match))["away"]}
    view = turn(match, attack_direction(match, "away"))
    seen = {("away", phase): looks(view, table, "away") for phase, table in phases["away"].items()}
    return path, owner, seen, *match_normals(phases, seen)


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
    # The system knows it after 15 minutes of the second half. Two seconds later number 34 scores.
    _, _, seen, normals, remembered = rostock
    apart = {phase: places_apart(remembered["away", phase, 2], remembered["away", phase, 1]).mean()
             for phase in ("with", "without")}
    assert apart == pytest.approx({"with": 8.5, "without": 4.8}, abs=0.05)
    assert all("places" in normals["away", phase, 2].changed for phase in ("with", "without"))
    rows = seen["away", "without"]
    moved = changed_places(find_places(rows, rows["period"]), "period", 1, 2)
    was, now = moved.loc["34 Lukas Fröde"]
    assert was <= 3 < now                                            # out of the back line
