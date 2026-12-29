"""Day 27: from match to match. Is Fortuna Düsseldorf like itself in five matches, and what does the system find there?

    python checks/plot_matches.py      about a minute; it needs the Bundesliga matches (get_data.py)

Printed checks:

  1. The averages. How much do they change from one match of Düsseldorf to the next, and how much do they differ
     between its five opponents? What is only the noise of a single match is taken out of both. If a team had numbers
     of its own, the first one would be much smaller.
  2. The ten places without the ball: how far is every match of Düsseldorf from every other one? Next to it the
     centre-backs on the team sheet of DFL, which the system does not read.
  3. Half-time: for every team, how far are the ten places of the second half from those of the first one?

Figure 1 (day27_matches.png): the ten places of Düsseldorf in the five matches. Yellow = a defender on the team sheet.
Figure 2 (day27_half_time.png): the team whose places change most at half-time, before and after.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prometheus.deviation import whole_halves
from prometheus.dfl_adapter import unpack
from prometheus.display import NAMES
from prometheus.drawing import draw_change, draw_places, save, show
from prometheus.earlier import ANOTHER
from prometheus.matches import BUNDESLIGA, is_here, load, paths
from prometheus.normal_profile import METRICS, compare, learn, places_apart, usual_distance
from prometheus.phases import phase_tables, play_state
from prometheus.places import average_places, find_places, looks, maps_apart
from prometheus.possession import team_in_possession
from prometheus.schema import TEAMS, attack_direction, turn
from prometheus.team_metrics import match_metrics

CLUB = "Fortuna Düsseldorf"
PHASES = ("with", "without")
DEFENDERS = ("IV", "LV", "RV")  # on DFL's team sheet: Innenverteidiger, linker and rechter Verteidiger


class Team:
    """One team in one match: its normal in the whole match, and in each half."""

    def __init__(self, phases, match, team, sheet):
        view = turn(match, attack_direction(match, team))
        self.seen = {phase: looks(view, table, team) for phase, table in phases[team].items()}
        self.whole = {phase: learn(table) for phase, table in phases[team].items()}
        self.halves = {phase: whole_halves(table, self.seen[phase]) for phase, table in phases[team].items()}
        self.places = {phase: average_places(find_places(rows)) for phase, rows in self.seen.items()}
        begin = self.seen["without"].iloc[:10]["player_id"]  # the ten who are there first
        self.defenders = [player for player in begin if sheet[player].startswith(DEFENDERS)]
        self.centre_backs = sum(sheet[player].startswith("IV") for player in begin)


def measure(name):
    """Both teams of a match: {club: Team}."""
    _, match, _, clubs, _ = load(name)
    phases = phase_tables(match_metrics(match), team_in_possession(match), play_state(match))
    sheet = {player: position or "" for _, player, position in unpack(paths(name)[0]).players.values()}
    return {clubs[team]: Team(phases, match, team, sheet) for team in TEAMS}


def spread(teams, phase):
    """How much every metric differs between these teams, beyond the noise that a single match has anyway."""
    averages = pd.DataFrame([team.whole[phase].average for team in teams])
    noise = pd.DataFrame([usual_distance(phase, team.whole[phase].seconds, np.inf) for team in teams])
    return np.sqrt((averages.var() - (noise ** 2).mean()).clip(lower=0))


def print_averages(own, others):
    """Check 1."""
    print("\n1. How much an average differs, beyond the noise of a single match: between the matches of Düsseldorf, and "
          "between its opponents")
    table = pd.DataFrame({f"{phase}: {who}": spread(teams, phase) for phase in PHASES
                          for who, teams in (("Düsseldorf", own), ("opponents", others))})
    print(table.rename(index=NAMES).round(2).to_string())
    for phase in PHASES:
        ratio = table[f"{phase}: Düsseldorf"] / table[f"{phase}: opponents"]
        print(f"  {phase} the ball: larger between the matches of Düsseldorf for {(ratio > 1).sum()} of "
              f"{len(METRICS)} metrics")


def print_places(own):
    """Check 2. own: {match: Team}"""
    maps = {name: team.places["without"] for name, team in own.items()}
    table = pd.DataFrame({name: {other: maps_apart(maps[name], maps[other]) for other in maps} for name in maps})
    print("\n2. The ten places of Düsseldorf without the ball: how far apart on average (m)? "
          f"{ANOTHER} and more is mostly another formation")
    print(table.round(1).assign(**{"centre-backs on DFL's sheet": [team.centre_backs for team in own.values()]})
          .to_string())


def print_half_time(measured):
    """Check 3. Returns (match, club) with the largest distance in both phases together."""
    print("\n3. After half-time: how far are the ten places from those of the first half? (1 = the edge)")
    rows = {}
    for name, teams in measured.items():
        for club, team in teams.items():
            halves = {phase: team.halves[phase] for phase in PHASES}
            rows[name, club] = {
                **{f"{phase} (m)": places_apart(both[2], both[1]).mean() for phase, both in halves.items()},
                **{f"{phase}, distance": compare(both[2], both[1], phase)["places"] for phase, both in halves.items()}}
    table = pd.DataFrame.from_dict(rows, orient="index")
    print(table.round(1).to_string())
    return table[[f"{phase}, distance" for phase in PHASES]].min(axis=1).idxmax()


def draw_matches(own):
    """Figure 1. own: {match: Team}"""
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.4), layout="constrained")
    maps = {name: team.places["without"] for name, team in own.items()}
    for ax, (name, team) in zip(axes.flat, own.items()):
        others = [maps_apart(maps[name], maps[other]) for other in maps if other != name]
        draw_places(ax, maps[name].set_index("player_id"), "home", yellow=team.defenders)
        against = BUNDESLIGA[name].removeprefix(f"{CLUB} - ")
        ax.set_title(f"{against}\n{min(others):.1f} to {max(others):.1f} m from the other matches", fontsize=13,
                     fontweight="bold" if min(others) >= ANOTHER else "normal")
    axes.flat[5].axis("off")
    axes.flat[5].text(0, 0.95, "The ten places of Fortuna Düsseldorf\nwithout the ball, from the positions alone.\n\n"
                      "The number is the player who stands there\nmost of the time; two places can have\nthe same one.\n\n"
                      "Yellow: a defender on the official team sheet.\nThe system does not read it.", fontsize=14,
                      va="top", transform=axes.flat[5].transAxes)
    fig.suptitle("Five home matches of Fortuna Düsseldorf: once, against St. Pauli, it plays with three centre-backs",
                 fontsize=16)
    return fig


def draw_half_time(name, club, team):
    """Figure 2: the team in the first half, and what is different in the second one."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.9), layout="constrained")
    rows = team.seen["without"]
    stands = find_places(rows, rows["period"])
    moved, _ = draw_change(axes[1], stands, "period", 1, 2, "away")
    first = average_places(stands, ["period"]).loc[1]
    draw_places(axes[0], first.set_index("player_id"), "away", yellow=moved.index)
    for ax, title in zip(axes, ("First half", "Second half")):
        ax.set_title(title, fontsize=14)
    apart = {phase: places_apart(halves[2], halves[1]).mean() for phase, halves in team.halves.items()}
    fig.suptitle(f"{club} after half-time: number 34 has left the defence for midfield\nwithout the ball, "
                 f"{BUNDESLIGA[name]}. On average the ten places have moved by {apart['without']:.1f} m, "
                 f"with the ball by {apart['with']:.1f} m", fontsize=14)
    return fig


if __name__ == "__main__":
    here = [name for name in BUNDESLIGA if is_here(name)]
    if len(here) < len(BUNDESLIGA):
        raise SystemExit("This needs all five Bundesliga matches. This command gets them: "
                         "python get_data.py bundesliga")
    measured = {}
    for name in here:
        print(f"{name}: {BUNDESLIGA[name]}", flush=True)
        measured[name] = measure(name)
    own = {name: teams[CLUB] for name, teams in measured.items()}
    print_averages(own.values(), [team for teams in measured.values() for club, team in teams.items() if club != CLUB])
    print_places(own)
    name, club = print_half_time(measured)
    save(draw_matches(own), "day27_matches.png")
    save(draw_half_time(name, club, measured[name][club]), "day27_half_time.png")
    show()
