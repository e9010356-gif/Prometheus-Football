"""Everything the figures share: colours, the pitch, maps of the places, whole-match panels, the score, saving.

The scripts in checks/ draw with it, and charts.py takes its colours and its pitch. The engine and main.py never need it:
they only measure.
"""
import math
import os
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, Patch, Rectangle

from prometheus.deviation import EVERY, WHERE, by_kind, runs_outside, typical
from prometheus.display import number, reason
from prometheus.lasting import LASTS, count_points, episodes, reasons_for
from prometheus.pitch import (CIRCLE_RADIUS, GOAL_AREA_DEPTH, GOAL_AREA_HALF_WIDTH, GOAL_HALF_WIDTH, GOAL_NET_DEPTH,
                              HALF_LENGTH, HALF_WIDTH, PENALTY_AREA_DEPTH, PENALTY_AREA_HALF_WIDTH,
                              PENALTY_SPOT_DISTANCE, PITCH_LENGTH, PITCH_WIDTH)
from prometheus.places import FROM_CENTRE, average_places, changed_places
from prometheus.time_windows import frames_in

HOME_COLOR = "red"
AWAY_COLOR = "deepskyblue"
COLORS = {"home": HOME_COLOR, "away": AWAY_COLOR}
LANES = {"home": 1, "away": 0}  # draw_lanes(): the height of each team
AS_USUAL = "#808080"            # draw_score(): the colour of a moment that is as usual
WHITE = {"high": 0, "medium": 0.55, "low": 1}  # how much white is mixed into a colour: the less sure, the paler
MORE_OR_LESS = LinearSegmentedColormap.from_list(  # draw_reasons(), from -1.5 to 1.5: purple = less than normal,
    "more or less", [(0, "#3f1470"), (0.17, "#7d50ab"), (0.3, "#dcd3e6"), (0.5, "#f2f2f2"),  # orange = more. Pale
                     (0.7, "#f9dfc9"), (0.83, "#ee8f3c"), (1, "#a84300")])  # up to 0.6, strong from the edge (1) on
NO_DECISION = dict(facecolor="white", edgecolor="#d0d0d0", hatch="///", linewidth=0)  # hatched
LONG = 3                        # moments in a row beyond the edge: such a run gets its reason written next to it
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


def draw_lanes(ax, table, context, state, period, score=None):
    """What happens to each team in one half: goals, substitutions, cards, and long stoppages.

    table:   one row per frame, for its clock
    context: from context_events(), state: from play_state()
    score:   from score_state(). With it, the colour behind shows who is ahead
    """
    half = table["period"] == period
    minutes = table.loc[half, "timestamp"] / 60
    if score is not None:
        for word, color, label in (("ahead", HOME_COLOR, "home is ahead"), ("level", "gray", "level"),
                                   ("behind", AWAY_COLOR, "away is ahead")):
            here = score.loc[half, "home_state"] == word
            if here.any():
                ax.fill_between(minutes, -0.6, 1.6, where=here, color=color, alpha=0.15, linewidth=0, step="mid",
                                label=label)
    ax.axhline(0.5, color="white" if score is not None else "#e0e0e0", linewidth=2, zorder=1)

    styles = {"goal": ("o", 13, None, "goal"), "substitution": ("^", 12, None, "substitution"),
              "yellow_card": ("s", 11, "gold", "yellow card"), "red_card": ("s", 11, "darkred", "red card")}
    for event in context[context["period"] == period].itertuples():
        minute = event.timestamp / 60
        if event.kind in styles:
            marker, size, color, _ = styles[event.kind]
            ax.plot(minute, LANES[event.team], marker, color=color or COLORS[event.team], markeredgecolor="black",
                    markersize=size, zorder=4)
        if event.kind == "goal":
            ax.annotate(f"{event.home}-{event.away}", (minute, 1), xycoords=("data", "axes fraction"), ha="center",
                        xytext=(0, 3 + 13 * ((event.home + event.away) % 2)), textcoords="offset points", fontsize=12)
        if event.kind == "long_stoppage":
            on = state.loc[:event.frame - 1] != "stopped"
            begin = table.loc[on.index[on][-1], "timestamp"] / 60
            ax.axvspan(begin, minute, color="dimgray", alpha=0.45, linewidth=0, zorder=3)
    for kind, (marker, size, color, label) in styles.items():  # the legend: only what happens in this match
        if (context["kind"] == kind).any():
            ax.plot([], [], marker, color=color or "lightgray", markeredgecolor="black", markersize=size - 2,
                    label=label)
    ax.fill_between([], [], [], color="dimgray", alpha=0.45, linewidth=0, label="game stopped for more than 2 minutes")
    ax.set_yticks(list(LANES.values()), list(LANES), fontsize=12)
    ax.set_ylim(-0.6, 1.6)
    ax.set_title(f"Period {period}", loc="right", fontsize=13)


def draw_no_decision(ax, moments, every=EVERY):
    """Hatch the time of a half for which there is no decision, and write the reason there when there is room.

    moments: the rows of deviation() for one half. What a live match has not played yet stays white.
    """
    if moments.empty:
        return
    minute, reasons = moments["timestamp"] / 60, moments["no_decision"]
    first = minute.iloc[0] - every / 2
    spans = [] if pd.notna(reasons.iloc[0]) else [(0, first, None)]  # nothing can be judged before the first moment
    for _, span in reasons.groupby(reasons.isna().cumsum()[reasons.notna()]):
        begin, end = minute[span.index[0]] - every / 2, minute[span.index[-1]] + every / 2
        spans.append((0 if begin == first else begin, end, span.mode()[0]))
    for begin, end, why in spans:
        ax.axvspan(begin, end, zorder=4, **NO_DECISION)
        if why and end - begin >= 3:
            ax.text((begin + end) / 2, 0.5, why, transform=ax.get_xaxis_transform(), ha="center", va="center",
                    rotation=0 if end - begin >= 12 else 90, fontsize=11, color="#666666", zorder=6,
                    bbox=dict(facecolor="white", linewidth=0, pad=2))


def in_short_lines(why):
    """A reason() in two to four short lines, so that several of them fit next to each other."""
    name, change = why.split(": ")
    lines = [name] if len(name) <= 20 else textwrap.wrap(name, len(name) // 2 + 2)
    return "\n".join(lines + (change.split(", ") if len(change) > 26 else [change]))


def draw_score(ax, moments, team, until=50, every=EVERY):
    """The deviation score of a team through one half: one column per moment, as high as the score (Day 25).

    moments: the rows of deviation() for one half, with or without the ball
    until:   the last minute on the axis

    Grey = as usual, the colour of the team = beyond the edge. The less sure the answer, the paler; with low
    confidence only an outline is left. Hatched = no decision. A run of LONG moments beyond the edge or more also
    says why. In a live match there is simply one more column every minute.
    """
    ax.axhspan(0, 1, color="#f2f2f2", linewidth=0, zorder=0)
    ax.axhline(1, color="#666666", linewidth=1.5, linestyle=(0, (6, 4)), zorder=3)
    draw_no_decision(ax, moments, every)
    minute, score = moments["timestamp"] / 60, moments["score"]
    for level, white in WHITE.items():
        for outside, color in ((False, AS_USUAL), (True, COLORS[team])):
            here = (moments["confidence"] == level) & ((score > 1) == outside)
            face = [white + (1 - white) * part for part in to_rgb(color)]
            ax.bar(minute[here], score[here], width=0.8 * every, facecolor=face, edgecolor=color,
                   linewidth=1.2 if level == "low" else 0, zorder=2)

    for run in runs_outside(moments, LONG):
        middle = minute[run.index].mean()
        side, at = ("center", middle) if middle + 7 < until else ("right", until - 0.3)
        above = score[(minute - middle).abs() <= 7].max()  # the text is about 14 minutes wide
        ax.annotate(in_short_lines(reason(typical(run))), (at, above), xytext=(0, 5), textcoords="offset points",
                    ha=side, va="bottom", fontsize=11, zorder=7,
                    bbox=dict(facecolor="white", alpha=0.8, linewidth=0, pad=1))
    ax.set_xlim(0, until)
    ax.set_yticks([0, 1])
    ax.spines[["top", "right"]].set_visible(False)


def score_legend():
    """What the colours of draw_score() mean, for fig.legend(handles=...)."""
    return [Patch(facecolor=AS_USUAL, label="as usual"),
            *(Patch(facecolor=color, label=f"{team}: not as usual") for team, color in COLORS.items()),
            Patch(facecolor="#c6c6c6", label="paler: medium confidence"),
            Patch(facecolor="white", edgecolor=AS_USUAL, linewidth=1.2, label="only an outline: low confidence"),
            Patch(label="no decision", **NO_DECISION)]


def draw_reasons(ax, moments, until=50, every=EVERY):
    """What is behind the score of a team through one half: the largest distance of every kind (deviation.KINDS).

    moments, until: as in draw_score()

    Orange = more than normal, purple = less, the darker the farther; a dot = beyond the edge. Above the wide gap:
    where the game is played. Below it: how the team plays. Returns the image, for a colour bar.
    """
    kinds = by_kind(moments)
    minute = moments["timestamp"] / 60
    first, last = (minute.iloc[0] - every / 2, minute.iloc[-1] + every / 2) if len(minute) else (0, every)
    ax.axvspan(first, last, zorder=0, **NO_DECISION)  # what is not known shows through
    image = ax.imshow(kinds.T.to_numpy(), cmap=MORE_OR_LESS, vmin=-1.5, vmax=1.5, aspect="auto", zorder=1,
                      interpolation="none", extent=(first, last, len(kinds.columns) - 0.5, -0.5))
    moment, kind = np.nonzero(kinds.abs().to_numpy() > 1)
    ax.scatter(minute.iloc[moment], kind, s=26, color="black", zorder=3)
    for row in range(1, len(kinds.columns)):
        ax.axhline(row - 0.5, color="white", linewidth=9 if row == len(WHERE) else 2, zorder=2)
    draw_no_decision(ax, moments, every)
    ax.set_yticks(range(len(kinds.columns)), kinds.columns, fontsize=12)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, until)
    ax.set_ylim(len(kinds.columns) - 0.5, -0.5)
    ax.spines[:].set_visible(False)
    return image


def draw_count(ax, scores, team, period, until=50, every=EVERY):
    """Does it last? The count of a team through one half, built of bricks (Day 26, lasting.count_points).

    scores: {(team, phase): table} from deviation()
    until:  the last minute on the axis

    One brick is one answer "not as usual". Those of this minute are dark, those from before pale; a usual minute takes
    them all away. From the dashed line on the change is lasting. Grey bricks: not the team, but the game has moved.
    Whatever gets half of LASTS or more also says why. In a live match there is simply one more column every minute.
    """
    for kind, color in (("game", AS_USUAL), ("team", COLORS[team])):
        count = count_points(scores, team, kind)
        before = count["points"].groupby(count["episode"]).shift(fill_value=0)[count["period"] == period]
        count = count[count["period"] == period]
        pale = [0.6 + 0.4 * part for part in to_rgb(color)]
        for brick in range(count["points"].max() if len(count) else 0):
            for here, shade in ((before > brick, pale), ((count["points"] > brick) & (before <= brick), color)):
                ax.bar(count.loc[here, "timestamp"] / 60, 1, 0.8 * every, bottom=brick, color=shade, edgecolor="white",
                       linewidth=1.2, zorder=2)
    draw_no_decision(ax, count, every)
    ax.axhline(LASTS, color="#404040", linewidth=1.5, linestyle=(0, (6, 4)), zorder=4)

    found = episodes({key: table for key, table in scores.items() if key[0] == team})
    for _, one in found[(found["period"] == period) & (found["points"] >= LASTS / 2)].iterrows():
        words = []
        for phase, text in reasons_for(one, scores).items():
            name, change = text.split(": ")
            line = f"{phase} the ball: {name[0].lower()}{name[1:]}"
            words += [f"{line} {change}"] if len(line + change) < 48 else [line, change]
        begin = one["begin"] / 60 - 5  # the five minutes before the first moment are a part of it
        side, at = ("left", begin) if begin + max(map(len, words)) / 2 < until else ("right", until - 0.3)
        ax.annotate("\n".join(words), (at, one["points"]), xytext=(0, 4), textcoords="offset points", ha=side,
                    va="bottom", fontsize=11, zorder=7, bbox=dict(facecolor="white", alpha=0.85, linewidth=0, pad=1))
    ax.set_xlim(0, until)
    ax.set_ylim(0, LASTS + 5)
    ax.set_yticks([0, LASTS])
    ax.spines[["top", "right"]].set_visible(False)


def count_legend():
    """What draw_count() shows, for fig.legend(handles=...)."""
    return [*(Patch(facecolor=color, label=f"{team}: one answer \"not as usual\"") for team, color in COLORS.items()),
            Patch(facecolor="#ff9999", label="paler: from the minutes before"),
            Patch(facecolor=AS_USUAL, label="grey: the game has moved, not the team"),
            Line2D([], [], color="#404040", linewidth=1.5, linestyle=(0, (6, 4)), label=f"{LASTS} bricks: it lasts"),
            Patch(label="no decision", **NO_DECISION)]
