"""A whole match that is made up: 22 players and a ball, two halves of 40 minutes, 5 pictures per second.

The teams have the ball by turns, for 20 to 40 seconds. With the ball a team is wider. In every turn the game is somewhere
else on the pitch, and every player strays a little from his place. So it has everything that main.py asks for. And
unlike in a real match everybody knows what changes in it:

  first half, 25:00    h13 comes on for h3. In the same minute h7 goes a few meters ahead: so little that it only counts
                       because of the substitution
  at half-time         four away players go to another place: another formation
  second half, 10:00   from now on the whole home team creeps back, by 0.2 m per minute
"""
import numpy as np
import pandas as pd

from hand_made import SPOTS
from prometheus.matches import Match
from prometheus.schema import BALL, COLUMNS, EVENT_COLUMNS, TEAMS

NAME = "small_match"
FPS, MINUTES, PASS = 5, 40, 2                   # a pass every two seconds
WIDER = 1.25                                    # with the ball
STRAYS = np.array([1.2, 1.4])                   # how far a player usually is from his place: ahead, and to the left
AHEAD = 3.55                                    # meters that h7 goes
CREEPS = 0.2                                    # meters per minute that the home team drops back
ELSEWHERE = {0: (14, 4), 1: (8, -8), 4: (-13, -6), 7: (0, 14)}  # the new formation: away player -> (ahead, left)


def places(period, minute, turn, rng):
    """Where the outfield players of both teams are, each team in its own view: {team: frame x player x 2}.

    turn: a number for every frame that grows whenever the other team has the ball. Even numbers: the home team
    """
    game, found = rng.normal(scale=6, size=turn[-1] + 1)[turn], {}   # so far in front of the home goal the game is played
    for number, team in enumerate(TEAMS):
        spots = np.repeat(SPOTS[None], len(turn), axis=0)
        if team == "home" and period == 1:
            spots[minute > 25, 6, 0] += AHEAD
        elif team == "home":
            spots[:, 6, 0] += AHEAD
            spots[:, :, 0] -= CREEPS * np.clip(minute - 10, 0, None)[:, None]
        elif period == 2:
            for player, way in ELSEWHERE.items():
                spots[:, player] += way
        spots[turn % 2 == number, :, 1] *= WIDER
        spots += (STRAYS * rng.normal(size=(turn[-1] + 1, 10, 2)))[turn]
        spots[:, :, 0] += (game if team == "home" else -game)[:, None] - 8
        found[team] = spots
    return found


def a_half(period, rng):
    """The rows of one half in the common format, without the names of the players: only their numbers."""
    clock = np.arange(1, 60 * MINUTES * FPS + 1) / FPS
    turn = np.repeat(np.arange(200), rng.integers(20, 41, size=200) * FPS)[:len(clock)]
    teams, side = places(period, clock / 60, turn, rng), 1 if period == 1 else -1
    # On the pitch: the home team attacks to the right in the first half. The goalkeepers stay near their goals.
    keeper = np.tile([-48.0, 0.0], (len(clock), 1, 1))
    home, away = (np.concatenate([keeper, teams[team]], axis=1) * way for team, way in (("home", side), ("away", -side)))
    # Every PASS seconds the ball is at the feet of another player of the team that has it, and in between it is on its way.
    kicks = np.arange(0, len(clock), PASS * FPS)
    who = 1 + np.cumsum(rng.integers(1, 10, size=len(kicks))) % 10
    feet = np.where((turn[kicks] % 2 == 0)[:, None], home[kicks, who], away[kicks, who])
    ball = np.column_stack([np.interp(np.arange(len(clock)), kicks, feet[:, axis]) for axis in (0, 1)])
    return clock, np.concatenate([home, away, ball[:, None]], axis=1)


def the_positions(rng):
    names = ["home_keeper", *(f"h{number}" for number in range(1, 11)), "away_keeper",
             *(f"a{number}" for number in range(1, 11)), BALL, "h13"]
    halves = []
    for period in (1, 2):
        clock, spots = a_half(period, rng)
        frames, objects = spots.shape[:2]
        player = np.tile(np.arange(objects), frames)
        late = np.repeat((period == 2) | (clock > 25 * 60), objects)
        player[late & (player == names.index("h3"))] = names.index("h13")
        halves.append(pd.DataFrame({
            "period": period, "frame": np.repeat(np.arange(1, frames + 1) + (period - 1) * frames, objects),
            "timestamp": np.repeat(clock, objects),
            "team": pd.Categorical.from_codes(np.tile([0] * 11 + [1] * 11 + [2], frames), [*TEAMS, BALL]),
            "player_id": pd.Categorical.from_codes(player, names),
            "is_goalkeeper": np.isin(player, [0, 11]), "x": spots[:, :, 0].ravel(), "y": spots[:, :, 1].ravel(),
            "confidence": 1.0, "is_visible": True}))
    return pd.concat(halves, ignore_index=True)[COLUMNS]


def the_events():
    """Ten passes per half and team, and one goal: 0-1 after ten minutes of the second half."""
    happens = [(period, 60 * minute, team, "pass", "complete") for period in (1, 2) for minute in range(1, 11)
               for team in TEAMS] + [(2, 600, "away", "shot", "goal")]
    period, seconds, team, kind, outcome = (list(column) for column in zip(*happens))
    clock, frame = np.array(seconds, dtype=float), (np.array(period) - 1) * 60 * MINUTES * FPS + np.array(seconds) * FPS
    return pd.DataFrame({"period": period, "type": kind, "outcome": outcome, "team": team,
                         "player_id": [f"{one[0]}5" for one in team], "receiver_id": None, "frame": frame,
                         "timestamp": clock, "start_x": 0.0, "start_y": 0.0, "end_frame": frame + FPS,
                         "end_timestamp": clock + 1, "end_x": 10.0, "end_y": 0.0})[EVENT_COLUMNS]


def small_match(seed=36):
    """What matches.load() returns."""
    return Match(NAME, the_positions(np.random.default_rng(seed)), the_events(), {}, exact=True)
