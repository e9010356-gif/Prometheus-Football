"""Test data shared by all tests: a tiny hand-made match and the real one.

The tiny match has one frame per half. All positions are round numbers, so
every expected value in the tests can be checked with pencil and paper:

    own goal                                              x (m), y (m)
    home   goalkeeper -50   back line -30   midfield -15   attack   0
    away   goalkeeper  50   back line  20   midfield   5   attack -10

Home attacks to the right in period 1. In period 2 the teams change sides:
the same picture, turned by 180 degrees.
"""
import os

import pandas as pd
import pytest

from prometheus.deviation import deviation
from prometheus.match_context import context_events
from prometheus.metrica_adapter import AWAY_PATH, HOME_PATH, load_match
from prometheus.metrica_events import EVENTS_PATH, load_events
from prometheus.normal_profile import match_normals
from prometheus.phases import phase_tables, play_state
from prometheus.places import looks
from prometheus.possession import team_in_possession
from prometheus.schema import BALL, COLUMNS, normalize_direction
from prometheus.team_metrics import match_metrics

ACROSS = {"back": (-15, -5, 5, 15), "mid": (-15, -5, 5, 15), "front": (-5, 5)}  # y of the players in a line


def team_rows(team, gk_x, back_x, mid_x, front_x):
    """(team, player_id, is_goalkeeper, x, y) of one team: a goalkeeper and a 4-4-2."""
    rows = [(team, f"{team}_keeper", True, float(gk_x), 0.0)]
    for line, x in (("back", back_x), ("mid", mid_x), ("front", front_x)):
        for y in ACROSS[line]:
            rows.append((team, f"{team}_{line}_{y}", False, float(x), float(y)))
    return rows


@pytest.fixture
def tiny_match():
    """Two frames in the common data format, one per half, with the ball at (10, 3)."""
    picture = (team_rows("home", -50, -30, -15, 0)
               + team_rows("away", 50, 20, 5, -10)
               + [(BALL, BALL, False, 10.0, 3.0)])
    rows = []
    for period, frame, side in ((1, 1, 1), (2, 2, -1)):  # side -1: the picture turned by 180 degrees
        for *who, x, y in picture:
            rows.append((period, frame, 0.04, *who, side * x, side * y, 1.0, True))
    return pd.DataFrame(rows, columns=COLUMNS)


@pytest.fixture(scope="session")
def real_match():
    """Metrica Sample_Game_1; tests that need it are skipped when the files are not there."""
    if not (os.path.exists(HOME_PATH) and os.path.exists(AWAY_PATH)):
        pytest.skip("Metrica files not in data/raw (see README, Quick start)")
    return load_match(HOME_PATH, AWAY_PATH)


@pytest.fixture(scope="session")
def real_tables(real_match):
    """Every metric of the real match, one table per team."""
    return match_metrics(real_match)


@pytest.fixture(scope="session")
def real_possession(real_match):
    """Which team has the ball in every frame of the real match, from the positions."""
    return team_in_possession(real_match)


@pytest.fixture(scope="session")
def real_state(real_match):
    """Open play, set piece or stopped, in every frame of the real match."""
    return play_state(real_match)


@pytest.fixture(scope="session")
def real_phases(real_tables, real_possession, real_state):
    """The metrics of the real match with and without the ball, open play only."""
    return phase_tables(real_tables, real_possession, real_state)


@pytest.fixture(scope="session")
def real_looks(real_match, real_phases):
    """The outfield players of both teams once per second, with and without the ball."""
    return {(team, phase): looks(normalize_direction(real_match, team), table, team)
            for team, split in real_phases.items() for phase, table in split.items()}


@pytest.fixture(scope="session")
def real_normals(real_phases, real_looks):
    """What is normal in each half of the real match, and what is remembered of it."""
    return match_normals(real_phases, real_looks)


@pytest.fixture(scope="session")
def real_scores(real_phases, real_looks):
    """How far both teams are from their normal, once per minute of the real match."""
    return {(team, phase): deviation(real_phases[team][phase], rows, phase)
            for (team, phase), rows in real_looks.items()}


@pytest.fixture(scope="session")
def real_events(real_match):
    """The events of the real match."""
    if not os.path.exists(EVENTS_PATH):
        pytest.skip("Metrica event file not in data/raw (see README, Quick start)")
    return load_events(EVENTS_PATH, real_match)


@pytest.fixture(scope="session")
def real_context(real_match, real_events, real_state):
    """What happens around the real match: goals, cards, substitutions, long stoppages, half-time."""
    return context_events(real_match, real_events, real_state)
