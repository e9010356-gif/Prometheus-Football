"""Everything the figures share: colours, the pitch, maps of the places, whole-match panels, saving.

The scripts in checks/ draw with it. The engine and main.py never need it: they only measure.
"""
import math
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, Rectangle

from prometheus.display import number
from prometheus.pitch import (CIRCLE_RADIUS, GOAL_AREA_DEPTH, GOAL_AREA_HALF_WIDTH, GOAL_HALF_WIDTH, GOAL_NET_DEPTH,
                              HALF_LENGTH, HALF_WIDTH, PENALTY_AREA_DEPTH, PENALTY_AREA_HALF_WIDTH,
                              PENALTY_SPOT_DISTANCE, PITCH_LENGTH, PITCH_WIDTH)
from prometheus.places import FROM_CENTRE, average_places, changed_places
from prometheus.time_windows import frames_in

HOME_COLOR = "red"
AWAY_COLOR = "deepskyblue"
COLORS = {"home": HOME_COLOR, "away": AWAY_COLOR}
FIG_DIR = "figures"


def save(fig, name, dpi=110):
    """Save a figure in FIG_DIR and print where it is."""
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=dpi)
    print("Saved:", path)


def show():
    """Open a window for every figure. A script only ends when all of them are closed, so say that."""
    print("The figures are open now. Close their windows to finish.", flush=True)
    plt.show()


def _draw_box(ax, side, depth, half_width, color, lw):
    """Rectangle starting at the goal line of `side` (-1 left, +1 right).
    Positive depth goes into the pitch, negative depth goes behind the goal line."""
    goal_line_x = side * HALF_LENGTH
    other_x = goal_line_x - side * depth
    left_x = min(goal_line_x, other_x)
    ax.add_patch(Rectangle((left_x, -half_width), abs(depth), 2 * half_width,
                           fill=False, edgecolor=color, linewidth=lw))


def draw_pitch(ax=None, line_color="white", pitch_color="#3a7d44"):
    """Draw a 105 x 68 m pitch, origin at the centre spot. Returns the axes."""
    if ax is None:
        _, ax = plt.subplots(figsize=(10.5, 6.8))

    lw = 1.5
    ax.set_facecolor(pitch_color)

    # Outline and halfway line
    ax.add_patch(Rectangle((-HALF_LENGTH, -HALF_WIDTH), PITCH_LENGTH, PITCH_WIDTH,
                           fill=False, edgecolor=line_color, linewidth=lw))
    ax.plot([0, 0], [-HALF_WIDTH, HALF_WIDTH], color=line_color, linewidth=lw)

    # Centre circle and centre spot
    ax.add_patch(Circle((0, 0), CIRCLE_RADIUS, fill=False,
                        edgecolor=line_color, linewidth=lw))
    ax.plot(0, 0, "o", color=line_color, markersize=3)

    # Angle where the penalty arc meets the penalty area line
    arc_angle = math.degrees(math.acos(
        (PENALTY_AREA_DEPTH - PENALTY_SPOT_DISTANCE) / CIRCLE_RADIUS))

    for side in (-1, 1):  # -1 = left goal, +1 = right goal
        _draw_box(ax, side, PENALTY_AREA_DEPTH, PENALTY_AREA_HALF_WIDTH, line_color, lw)
        _draw_box(ax, side, GOAL_AREA_DEPTH, GOAL_AREA_HALF_WIDTH, line_color, lw)
        _draw_box(ax, side, -GOAL_NET_DEPTH, GOAL_HALF_WIDTH, line_color, lw)

        spot_x = side * (HALF_LENGTH - PENALTY_SPOT_DISTANCE)
        ax.plot(spot_x, 0, "o", color=line_color, markersize=3)

        if side == -1:
            theta1, theta2 = -arc_angle, arc_angle
        else:
            theta1, theta2 = 180 - arc_angle, 180 + arc_angle
        ax.add_patch(Arc((spot_x, 0), 2 * CIRCLE_RADIUS, 2 * CIRCLE_RADIUS,
                         theta1=theta1, theta2=theta2,
                         edgecolor=line_color, linewidth=lw))

    margin = 4
    ax.set_xlim(-HALF_LENGTH - margin, HALF_LENGTH + margin)
    ax.set_ylim(-HALF_WIDTH - margin, HALF_WIDTH + margin)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    return ax


def draw_arrow(ax, x1, x2, y, text, color, fontsize=10):
    """Double arrow along the pitch, from x1 to x2 at height y, with its length written above it."""
    ax.annotate("", xy=(x2, y), xytext=(x1, y),
                arrowprops=dict(arrowstyle="<->", color=color, linewidth=2), zorder=6)
    ax.text((x1 + x2) / 2, y + 1.2, text, color=color, ha="center", fontsize=fontsize,
            fontweight="bold", zorder=7)


def draw_places(ax, spots, team, yellow=(), arrows=(), ghosts=()):
    """The players of a team at their average places, with their numbers.

    spots:  a table with x and y, one row per player (index = his name)
    yellow: the players to look at, arrows: (from, to) for players who have moved
    ghosts: players who are hardly ever at their average (dashed)
    """
    draw_pitch(ax)
    for player, (x, y) in spots[["x", "y"]].iterrows():
        same = spots.index[np.hypot(spots["x"] - x, spots["y"] - y) < 2]  # nearly the same point: one label for both
        if player in ghosts:
            ax.scatter(x, y, s=430, facecolors="none", edgecolors="white", linewidths=2, linestyle="--", zorder=5)
        else:
            ax.scatter(x, y, s=430, color="gold" if player in yellow else COLORS[team], edgecolors="black", zorder=5)
        if len(same) == 1:
            ax.text(x, y, number(player), ha="center", va="center_baseline", fontsize=14, fontweight="bold",
                    color="white" if player in ghosts else "black", zorder=6)
        elif player == same[0]:
            ax.text(x + 2.2, y, " and ".join(map(number, same)), va="center", fontsize=14, color="white", zorder=6)
    for start, end in arrows:
        ax.scatter(*start, s=35, color="white", zorder=3)
        ax.annotate("", xy=end, xytext=start, zorder=4,
                    arrowprops=dict(arrowstyle="-|>", color="white", linewidth=2, shrinkA=0, shrinkB=12))
    ax.set_xlim(-41, 21)
    ax.set_ylim(-26, 26)
    ax.set(xticks=[], yticks=[], xlabel="", ylabel="")


def draw_change(ax, stands, part, before, after, team, yellow=None):
    """The ten places of a team in one part of a match, with arrows for the players who stood on another place before.

    stands: from find_places(), with a column `part` that has the values before and after
    yellow: the players to look at; None = those with an arrow
    Returns those players (changed_places), and where the old places are in this picture.
    """
    average, moved = average_places(stands, [part]), changed_places(stands, part, before, after)
    now = average.loc[after]
    centre = (now[["x", "y"]].to_numpy() - now[FROM_CENTRE].to_numpy()).mean(axis=0)
    old = average.loc[before, FROM_CENTRE].astype(float) + centre
    arrows = [(old.loc[was].to_numpy(), tuple(now.loc[place, ["x", "y"]])) for was, place in moved.to_numpy()]
    draw_places(ax, now.set_index("player_id"), team, moved.index if yellow is None else yellow, arrows)
    return moved, old


def mark_goals(axes, goals, period, color="black", zorder=3):
    """A line at every goal of a half through all axes (a column of panels), with the score above the first one.

    goals: from score_timeline()
    """
    for goal in goals[goals["period"] == period].itertuples():
        minute = goal.timestamp / 60
        for ax in axes:
            ax.axvline(minute, color=color, linewidth=1, zorder=zorder)
        axes[0].annotate(f"{goal.home}-{goal.away}", (minute, 1), xycoords=("data", "axes fraction"),
                         xytext=(0, 3 + 12 * (goal.Index % 2)), textcoords="offset points",  # goals can be close
                         ha="center", color="dimgray", fontsize=11)


def draw_whole_match(tables, panels, title, zero=()):
    """Metrics of both teams over the whole match: one row of panels per metric, one column per half.

    tables: {"home": table, "away": table} with one row per frame
    panels: one (column of the tables, axis label) per row
    zero:   the metrics that get a line at 0
    Solid lines are 1-minute moving averages, dashed lines the average of the half. Returns the figure and
    its axes, so that a script can add what only its own metrics need.
    """
    clock = tables["home"]
    minute, second = frames_in(clock, 1), frames_in(clock, 1 / 60)
    fig, axes = plt.subplots(len(panels), 2, figsize=(16, 1 + 3 * len(panels)), sharex="col", sharey="row",
                             layout="constrained")
    for col, period in enumerate((1, 2)):
        halves = {team: table[table["period"] == period] for team, table in tables.items()}
        for row, (metric, label) in enumerate(panels):
            ax = axes[row, col]
            for team, half in halves.items():
                # Centered: only for the picture. The windows of time_windows.py look back only.
                smooth = half[metric].rolling(minute, center=True, min_periods=minute // 2).mean()
                # One point per second is enough for the picture (and 25x lighter).
                ax.plot(half["timestamp"].iloc[::second] / 60, smooth.iloc[::second], color=COLORS[team],
                        linewidth=1.4, label=f"{team}, 1-minute moving average")
                ax.axhline(half[metric].mean(), color=COLORS[team], linestyle="--", linewidth=1,
                           label=f"{team}, average of the half")
            if metric in zero:
                ax.axhline(0, color="gray", linewidth=0.8)
            ax.set_title("half average: " + ", ".join(f"{team} {half[metric].mean():.1f}"
                                                      for team, half in halves.items()), loc="left", fontsize=9)
            ax.grid(alpha=0.3)
            if col == 0:
                ax.set_ylabel(label)
        axes[0, col].set_title(f"Period {period}", fontsize=13)
        axes[-1, col].set_xlabel("Period clock (min)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    fig.suptitle(title, fontsize=13)
    return fig, axes
