"""Day 38: does a team close up only because the game is played nearer to its goal?

    python checks/plot_ball.py            every open match that is in data/raw
    python checks/plot_ball.py J03WPY     one of them, or several (matches.py)

Where the ball is changes how a team stands. So whenever a metric of a team has changed (changes.py), somebody will ask:
was that only the ball? Printed: what the metric was before the change, what it is after it, and what it would be if only
the ball had gone somewhere else. That is asked in two ways:

  line    evidence.py, for the record: how does the metric follow the ball in all moments of the match, on a straight line?
  fields  only here: the pitch is cut into fields, 15 m long, and each lane of it is one of its own. What would change if the
          team did in every field what it did there before, and only the ball was in other fields now?

Figure (day38_ball.png): every change of a team, for each place of the ball. If it was only the ball, both lines would be
the same one.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from plot_lasting import what_to_do

from prometheus.changes import halves_of, team_changes
from prometheus.display import NAMES, unit
from prometheus.drawing import save, show
from prometheus.evidence import metric_fact
from prometheus.lasting import PHASES
from prometheus.matches import BUNDESLIGA, METRICA, is_here, load
from prometheus.metrica_adapter import FPS
from prometheus.normal_profile import learn
from prometheus.phases import phase_tables, play_state
from prometheus.pitch import GOAL_AREA_HALF_WIDTH, HALF_WIDTH, PENALTY_AREA_HALF_WIDTH
from prometheus.possession import team_in_possession
from prometheus.schema import BALL
from prometheus.team_metrics import match_metrics

LONG = np.arange(0, 120, 15)                                                      # meters from the own goal line
LANES = [-1, GOAL_AREA_HALF_WIDTH, PENALTY_AREA_HALF_WIDTH, HALF_WIDTH + 10]      # and from the middle of the pitch
ENOUGH = 10 * FPS                                                                 # 10 s of play: with less no number
BEFORE, AFTER = "#08306b", "#d95f02"


def two_parts(table, change, across):
    """The moments before a change, and those after it: how far the ball is up the pitch, its field, and the metric.

    table: the metric table of one phase, change: a row of team_changes(), across: y of the ball in every frame
    """
    known = table[["period", "timestamp", "ball_depth", change.metric]].dropna()
    clock, here = known["timestamp"] / 60, known["period"] == change.period
    along = pd.cut(known["ball_depth"], LONG, labels=False)
    lane = pd.cut(across.reindex(known.index).abs(), LANES, labels=False)
    places = pd.DataFrame({"value": known[change.metric], "ball": known["ball_depth"], "along": along,
                           "field": 10 * along + lane})
    return places[(known["period"] < change.period) | (here & (clock <= change.begin))], places[here & (clock > change.end)]


def averages(part, place):
    """The average of the metric in every place of the ball ("along" or "field") with ENOUGH play."""
    places = part.groupby(place)["value"].agg(["mean", "size"])
    return places[places["size"] >= ENOUGH]


def because_of_the_fields(before, after):
    """By how much would a metric change if the team did in every field what it did there before?"""
    usual = averages(before, "field")["mean"]
    return after["field"].map(usual).mean() - before["field"].map(usual).mean()


def the_changes(name):
    """Every change of a metric in a match: (title, change, its fact in the record, {phase: two_parts()})."""
    _, match, _, clubs, _ = load(name)
    phases = phase_tables(match_metrics(match), team_in_possession(match), play_state(match))
    across, found = match[match["team"] == BALL].set_index("frame")["y"], []
    for change in team_changes(phases).itertuples():
        split = phases[change.team]
        if change.metric == "ball_depth":
            continue
        half = next(half for half in halves_of(split) if half[0] == change.period)
        normals = {phase: learn(table[table["period"] == change.period]) for phase, table in split.items()}
        found.append((f"{clubs.get(change.team, name.replace('_', ' ') + ', ' + change.team)}, period {change.period}",
                      change, metric_fact(change._asdict(), half, normals, split),
                      {phase: two_parts(table, change, across) for phase, table in split.items()}))
    return found


def draw(found):
    """The figure. found: from the_changes(), only those of a team"""
    fig, axes = plt.subplots(len(PHASES), len(found), figsize=(4.6 * len(found), 8), layout="constrained", sharex=True,
                             squeeze=False)
    closer = True
    for column, (title, change, _, parts) in zip(axes.T, found):
        for ax, phase in zip(column, PHASES):
            lines = [averages(part, "along") for part in parts[phase]]
            closer &= (lines[1]["mean"] - lines[0]["mean"]).dropna().lt(0).all()
            for part, places, color, label in zip(parts[phase], lines, (BEFORE, AFTER), ("before the change", "after it")):
                middle = LONG[places.index.astype(int)] + 7.5
                ax.plot(middle, places["mean"], color=color, linewidth=2.5, zorder=2, label=label)
                ax.scatter(middle, places["mean"], s=places["size"] / FPS * 1.6, color=color, zorder=3, linewidths=0)
                ax.axvline(part["ball"].mean(), color=color, linestyle=(0, (2, 2)), linewidth=1.6, zorder=1)
            ax.margins(y=0.12)
            ax.grid(alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set(xlim=(0, 105), xticks=range(0, 106, 15))
            ax.set_ylabel(f"{NAMES[change.metric]} {phase} the ball ({unit(change.metric)})")
        column[0].set_title(title, loc="left", fontsize=13)
        column[-1].set_xlabel("the ball, meters from the own goal line")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles += [plt.Line2D([], [], color="gray", linestyle=(0, (2, 2)), linewidth=1.6)]
    fig.legend(handles, [*labels, "where the ball is on average"], loc="outside lower center", ncols=3, fontsize=12)
    fig.suptitle("Do they close up only because they are pushed back?" + (
        " No: wherever the ball is, they stand closer together than before" if closer else ""), fontsize=15)
    return fig


if __name__ == "__main__":
    names = what_to_do(sys.argv[1:])[0] if sys.argv[1:] else [name for name in [*METRICA, *BUNDESLIGA] if is_here(name)]
    shown = []
    print("Every change of a metric: what it was and what it is, and what it would be if only the ball had gone there")
    for name in names:
        for one in the_changes(name):
            title, change, fact, parts = one
            print(f"{title}, {fact['name']}")
            for phase in PHASES:
                if (said := fact[phase]) is None:
                    continue
                fields = said["was"] + because_of_the_fields(*parts[phase])
                print(f"  {phase:8}{said['was']:6} -> {said['now']:5}   line {said['expected'] or '-':5}   "
                      f"fields {fields:5.1f}   (the ball: {said['ball'][0]} -> {said['ball'][1]} m from its goal line)")
            if change.kind == "team":
                shown.append(one)
    if shown:
        save(draw(shown), "day38_ball.png")
        show()
