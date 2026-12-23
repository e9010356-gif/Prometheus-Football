"""Day 18: what do both teams do in the seconds after the ball changes hands?

Printed checks, for both sample matches when the second one is in data/raw:
turnovers() finds the lost balls from the positions alone. Does the event data
have the new team on the ball at the same moment? What would come out without
the touch in the possession rule? And how sure are the averages?

Figure 1 (day18_on_the_pitch.png): a typical lost ball and a typical won ball
of the home team, with the way every player goes, and the places where each
team loses the ball, with what happens in the next 5 s.

Figure 2 (day18_seconds_after.png): all turnovers of the match laid on top of
each other. How the width and the back line follow, and what becomes of the lost
balls second by second.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prometheus.display import AWAY_COLOR, FIG_DIR, HOME_COLOR, mmss
from prometheus.event_windows import around, average, change
from prometheus.metrica_adapter import AWAY_PATH, FPS, GOALKEEPERS, HOME_PATH, load_match
from prometheus.metrica_events import EVENTS_PATH, load_events
from prometheus.phases import play_state, turnovers
from prometheus.pitch import HALF_LENGTH, draw_pitch
from prometheus.possession import team_in_possession
from prometheus.schema import BALL, attack_direction, turn
from prometheus.team_metrics import OPPONENT, match_metrics

COLORS = {"home": HOME_COLOR, "away": AWAY_COLOR}  # of what comes next, too: the team that has the ball then
STOPPED_COLOR = "lightgray"
SIDES = {"wins": "won_by", "loses": "lost_by"}     # what a team does -> the column of turnovers() with its name
SOON = 5                                           # seconds
ON_THE_BALL = ("pass", "touch", "clearance", "shot", "lost", "recovery")


# ---------------------------------------------------------------- the checks

def in_the_events(changes, events):
    """True for every turnover at which the event data has the new team on the ball too.

    From 1 s before the turnover until the ball changes hands again: does somebody of that team win it or play it?
    """
    found = []
    for row in changes.itertuples():
        same_time = events["frame"].between(row.frame - FPS, row.frame + np.nan_to_num(row.lasts, nan=0) * FPS)
        found.append((same_time & (events["team"] == row.won_by) & events["type"].isin(ON_THE_BALL)).any())
    return np.array(found)


def print_checks(name, match, events, state, tables):
    """The turnovers against the event data, with and without the touch rule, and the averages with their errors."""
    print(f"\n{name}:")
    for how, rule in (("with the touch rule", {}), ("without it", {"touch": 0})):
        changes = turnovers(match, team_in_possession(match, **rule), state)
        real, back = in_the_events(changes, events), (changes["then"] == "won back") & (changes["lasts"] <= SOON)
        print(f"  {how}: {len(changes)} turnovers, {real.mean():.0%} of them are in the event data too; "
              f"{back.sum()} balls are won back within {SOON} s, of these {real[back].mean():.0%}")

    changes = turnovers(match, team_in_possession(match), state)
    rows = {}
    for team in COLORS:
        for what, side in SIDES.items():
            events_of = changes[changes[side] == team]
            follows = change(around(tables[team], events_of, ["width", "line_height"], 0, 10, events_of["lasts"]))
            moments = follows.groupby(level="seconds")
            mean, error = moments.mean(), moments.sem()  # standard error: how far the average may be off
            rows[f"{team} {what} the ball"] = {
                f"{metric}, {second} s": f"{mean.loc[second, metric]:+.1f} (+/- {error.loc[second, metric]:.1f})"
                for metric in follows for second in (SOON, 10)}
    print("  change since the turnover in meters, average (+/- standard error):")
    print(pd.DataFrame(rows).T.to_string())


# ---------------------------------------------------------------- figure 1

def most_typical(table, events, moment):
    """The turnover whose width and back line, at the start and `moment` seconds later, are nearest to the average."""
    windows = around(table, events, ["width", "line_height"], 0, moment, events["lasts"])
    start, end = windows.xs(0, level="seconds"), windows.xs(moment, level="seconds")
    story = pd.concat([start, end - start], axis=1).dropna().to_numpy()
    far = (((story - story.mean(axis=0)) / story.std(axis=0)) ** 2).sum(axis=1)
    return events.loc[end.dropna().index[far.argmin()]]


def draw_typical(ax, match, tables, events, team, what, moment):
    """One turnover: where everybody of the team stands at that moment and `moment` seconds later."""
    event = most_typical(tables[team], events, moment)
    frames = [event["frame"], event["frame"] + moment * FPS]
    rows = match[match["frame"].between(*frames) & match["is_visible"]]
    rows = turn(rows, attack_direction(match, GOALKEEPERS[team]))
    before, after = (rows[rows["frame"] == frame].set_index("player_id") for frame in frames)

    draw_pitch(ax)
    ball = rows[rows["team"] == BALL]
    ax.plot(ball["x"], ball["y"], ".", color="white", markersize=3, zorder=3)
    ax.scatter(*ball[["x", "y"]].iloc[0], s=70, color="white", edgecolors="black", zorder=6)
    others = after[(after["team"] != team) & (after["team"] != BALL)]
    ax.scatter(others["x"], others["y"], s=55, color=COLORS[OPPONENT[team]], alpha=0.45, zorder=3)
    for player, now in after[after["team"] == team].iterrows():
        then = before.loc[player]
        ax.annotate("", xy=(now["x"], now["y"]), xytext=(then["x"], then["y"]), zorder=4,
                    arrowprops=dict(arrowstyle="-", color=COLORS[team], linewidth=1.5, alpha=0.8, shrinkA=4, shrinkB=0))
        ax.scatter(then["x"], then["y"], s=55, facecolors="none", edgecolors=COLORS[team], linewidths=1.8, zorder=5)
        ax.scatter(now["x"], now["y"], s=85, color=COLORS[team], edgecolors="black", zorder=5)

    # The width at both moments, next to the pitch, measured again from the positions.
    ax.set_xlim(-HALF_LENGTH - 13, HALF_LENGTH + 4)
    for x, moment_rows, label in ((-56.5, before, "0 s"), (-61, after, f"{moment} s")):
        across = moment_rows.loc[(moment_rows["team"] == team) & (moment_rows.index != GOALKEEPERS[team]), "y"]
        width = across.max() - across.min()
        frame = frames[0] if label == "0 s" else frames[1]
        assert np.isclose(width, tables[team].loc[frame, "width"])
        ax.annotate("", xy=(x, across.max()), xytext=(x, across.min()), annotation_clip=False,
                    arrowprops=dict(arrowstyle="<->", color="white", linewidth=1.8, shrinkA=0, shrinkB=0), zorder=6)
        ax.text(x - 0.5, across.mean(), f"{label}: {width:.0f} m", color="white", fontsize=10, fontweight="bold",
                rotation=90, ha="right", va="center", zorder=7)
    ax.set_title(f"A typical ball that the {team} team {what}: period {event['period']}, {mmss(event['timestamp'])}\n"
                 f"open circles = that moment, filled = {moment} s later; white dots = the ball", fontsize=11)


def draw_lost_balls(ax, match, changes, team):
    """Where the team loses the ball, attacking to the right, and what comes next."""
    draw_pitch(ax)
    lost = turn(changes, attack_direction(match, GOALKEEPERS[team]))
    lost = lost[lost["lost_by"] == team]
    soon, stopped = lost["lasts"] <= SOON, lost["then"] == "stopped"
    kinds = [(f"{OPPONENT[team]} keeps it", ~soon, dict(marker="o", s=60, color=COLORS[OPPONENT[team]])),
             ("the game is stopped", soon & stopped, dict(marker="s", s=45, color=STOPPED_COLOR)),
             (f"{team} wins it back", soon & ~stopped, dict(marker="*", s=260, color=COLORS[team]))]
    for label, chosen, style in kinds:
        ax.scatter(lost.loc[chosen, "x"], lost.loc[chosen, "y"], edgecolors="black", linewidths=0.8, zorder=4,
                   label=f"{label} ({chosen.sum()})", **style)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=3, fontsize=10, frameon=False)
    ax.set_title(f"Where the {team} team loses the ball in open play ({len(lost)} times, attacks to the right)\n"
                 f"and what happens in the next {SOON} s", fontsize=11)


# ---------------------------------------------------------------- figure 2

def draw_changes(ax, tables, changes, metric, title):
    """How a metric changes around the turnover: one point per second, the average of all turnovers that still last."""
    for team, color in COLORS.items():
        for (what, side), style in zip(SIDES.items(), ("-", (0, (4, 2)))):
            events = changes[changes[side] == team]
            windows = around(tables[team], events, [metric], 3, 12, events["lasts"])
            follows = change(windows)
            mean = average(follows)[metric].iloc[::FPS]
            error = follows.groupby(level="seconds")[metric].sem().iloc[::FPS]
            start = windows.xs(0, level="seconds")[metric].mean()
            ax.fill_between(mean.index, mean - error, mean + error, color=color, alpha=0.1, linewidth=0)
            ax.plot(mean.index, mean, color=color, linestyle=style, linewidth=2,
                    label=f"{team} {what} the ball (from {start:.0f} m)")
    ax.axhline(0, color="dimgray", linewidth=1)
    ax.axvline(0, color="dimgray", linewidth=1)
    ax.set_xlim(-3, 12)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=10)
    ax.set_xlabel("Seconds after the ball changes hands")
    ax.set_ylabel("Change since that moment (m)")
    ax.set_title(title, fontsize=12)


def draw_what_comes_next(ax, changes, team):
    """What has become of the lost balls after so many seconds."""
    lost = changes[changes["lost_by"] == team]
    seconds = np.arange(0, 12 * FPS + 1) / FPS
    back, stopped = (100 * np.array([((lost["then"] == then) & (lost["lasts"] <= second)).mean() for second in seconds])
                     for then in ("won back", "stopped"))
    both = back + stopped
    for low, high, color in ((0, back, COLORS[team]), (back, both, "dimgray"), (both, 100, COLORS[OPPONENT[team]])):
        ax.fill_between(seconds, low, high, color=color, alpha=0.3, linewidth=0)
    for edge in (back, both):
        ax.plot(seconds, edge, color="white", linewidth=2)
    here = 9 * FPS  # the names stand where there is room for them
    for middle, text in ((back[here] / 2, f"{team} has won it back"), ((back[here] + both[here]) / 2, "game stopped"),
                         ((both[here] + 100) / 2, f"{OPPONENT[team]} still has it")):
        ax.text(9, middle, text, ha="center", va="center", fontsize=11)
    ax.axvline(SOON, color="dimgray", linewidth=1.5, linestyle=(0, (4, 3)))
    ax.text(SOON + 0.15, 97, f"after {SOON} s: {back[SOON * FPS]:.0f}% won back, {stopped[SOON * FPS]:.0f}% stopped",
            ha="left", va="top", fontsize=11)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Seconds after losing the ball")
    ax.set_ylabel("Share of the lost balls (%)")
    ax.set_title(f"What becomes of the {len(lost)} balls that the {team} team loses?", fontsize=12)


def save(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=110)
    print("Saved:", path)


if __name__ == "__main__":
    print("Loading the match and its events, computing every metric for both teams...", flush=True)
    match = load_match(HOME_PATH, AWAY_PATH)
    tables, state = match_metrics(match, GOALKEEPERS), play_state(match, GOALKEEPERS)
    changes = turnovers(match, team_in_possession(match), state)
    os.makedirs(FIG_DIR, exist_ok=True)

    print_checks("Sample_Game_1", match, load_events(EVENTS_PATH, match), state, tables)
    paths = [path.replace("Game_1", "Game_2") for path in (HOME_PATH, AWAY_PATH, EVENTS_PATH)]
    if all(os.path.exists(path) for path in paths):
        second = load_match(*paths[:2])
        print_checks("Sample_Game_2", second, load_events(paths[2], second), play_state(second, GOALKEEPERS),
                     match_metrics(second, GOALKEEPERS))
    print()

    fig, axes = plt.subplots(2, 2, figsize=(16, 12.1), layout="constrained")
    draw_typical(axes[0, 0], match, tables, changes[changes["lost_by"] == "home"], "home", "loses", moment=5)
    draw_typical(axes[0, 1], match, tables, changes[changes["won_by"] == "home"], "home", "wins", moment=10)
    draw_lost_balls(axes[1, 0], match, changes, "home")
    draw_lost_balls(axes[1, 1], match, changes, "away")
    save(fig, "day18_on_the_pitch.png")

    fig, axes = plt.subplots(2, 2, figsize=(16, 11), layout="constrained")
    draw_changes(axes[0, 0], tables, changes, "width", "Width: closed after about 5 s, open after about 10 s")
    draw_changes(axes[0, 1], tables, changes, "line_height",
                 "Back line, distance from its own goal line: goes on for 2 s, then turns")
    draw_what_comes_next(axes[1, 0], changes, "home")
    draw_what_comes_next(axes[1, 1], changes, "away")
    fig.suptitle(f"All {len(changes)} turnovers in open play, laid on top of each other. A turnover counts until the "
                 "ball changes hands again or the game is stopped\nband = standard error of the average", fontsize=13)
    save(fig, "day18_seconds_after.png")
    plt.show()
