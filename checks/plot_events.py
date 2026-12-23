"""Day 15 figures: the events on the pitch and over the match, next to the tracking data.

Printed check: did a player really have the ball before a "pass", and not
before a "touch"? The tracking data answers that without looking at the
event words.

Figure 1 (day15_events_on_pitch.png): the move before the last goal, arrows
from the event data over the ball from the tracking data (they must lie on top
of each other), and every shot of the match.

Figure 2 (day15_passes_and_line.png): completed passes per minute and the back
line, both as an average of the last 5 minutes. The first comes from events,
the second from positions.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prometheus.display import AWAY_COLOR, FIG_DIR, HOME_COLOR, mmss
from prometheus.event_metrics import event_counts, half_totals, score_timeline
from prometheus.metrica_adapter import AWAY_PATH, FPS, GOALKEEPERS, HOME_GK, HOME_PATH, load_match
from prometheus.metrica_events import EVENTS_PATH, load_events
from prometheus.pitch import draw_pitch
from prometheus.schema import BALL, attack_direction, turn
from prometheus.team_metrics import match_metrics
from prometheus.time_windows import frames_in, window_means

COLORS = {"home": HOME_COLOR, "away": AWAY_COLOR}
SHOT_MARKERS = {  # outcome -> (marker, size, filled, label)
    "goal": ("*", 420, True, "goal"),
    "saved": ("o", 90, True, "saved"),
    "blocked": ("X", 90, True, "blocked"),
    "off_target": ("o", 90, False, "off target"),
}


def distance_to_ball(match, events, seconds_before):
    """How far the ball is from the player of each event, a moment before the event (NaN: ball not seen)."""
    frames = events["frame"] - round(seconds_before * FPS)
    rows = match[match["frame"].isin(frames)].set_index(["frame", "player_id"])[["x", "y"]]
    player = rows.reindex(pd.MultiIndex.from_arrays([frames, events["player_id"]])).to_numpy()
    ball = rows.reindex(pd.MultiIndex.from_arrays([frames, [BALL] * len(frames)])).to_numpy()
    return pd.Series(np.hypot(*(player - ball).T), index=events.index)


def draw_move(ax, move, ball):
    """The events of one move as arrows, with the shirt number of the player at the start of each."""
    draw_pitch(ax)
    ax.plot(ball["x"], ball["y"], ".", color="white", markersize=4, zorder=3)
    for event in move[move["end_x"].notna()].itertuples():
        good = event.outcome in ("complete", "goal")
        ax.annotate("", xy=(event.end_x, event.end_y), xytext=(event.start_x, event.start_y), zorder=4,
                    arrowprops=dict(arrowstyle="-|>", color=COLORS[event.team], linewidth=2.2,
                                    linestyle="-" if good else "--", shrinkA=0, shrinkB=0))
        ax.scatter(event.start_x, event.start_y, s=170, color=COLORS[event.team], edgecolors="black", zorder=5)
        ax.text(event.start_x, event.start_y, event.player_id.replace("Player", ""), color="white", fontsize=8,
                fontweight="bold", ha="center", va="center", zorder=6)


def draw_shots(ax, events):
    """Every shot where it was taken: home attacks to the right, away to the left."""
    draw_pitch(ax)
    for outcome, (marker, size, filled, label) in SHOT_MARKERS.items():
        shots = events[events["type"].isin(["shot", "own_goal"]) & (events["outcome"] == outcome)]
        colors = shots["team"].map(COLORS)
        ax.scatter(shots["start_x"], shots["start_y"], s=size, marker=marker, linewidths=1.5, zorder=4,
                   facecolors=colors if filled else "none", edgecolors="black" if filled else colors)
        ax.scatter([], [], s=min(size, 200), marker=marker, linewidths=1.5, label=label,  # gray legend entry
                   facecolors="dimgray" if filled else "none", edgecolors="black")
    for own in events[events["type"] == "own_goal"].itertuples():
        ax.annotate("own goal", xy=(own.start_x, own.start_y), xytext=(own.start_x, own.start_y + 16),
                    color="white", fontsize=10, arrowprops=dict(arrowstyle="-", color="white"), zorder=5)
    ax.legend(loc="lower center", ncols=len(SHOT_MARKERS), fontsize=9)


if __name__ == "__main__":
    print("Loading the match and its events, computing every metric for both teams...", flush=True)
    match = load_match(HOME_PATH, AWAY_PATH)
    events = load_events(EVENTS_PATH, match)
    tables = match_metrics(match, GOALKEEPERS)
    goals = score_timeline(events)
    os.makedirs(FIG_DIR, exist_ok=True)

    # Is a pass really a pass? 0.4 seconds earlier the ball should already be with the player.
    print("\nBall 0.4 s before the event, distance to the player (tracking data, median):")
    for kind in ("pass", "touch"):
        rows = events[(events["type"] == kind) & (events["timestamp"] > 1)]
        reached = (rows["outcome"] == "complete").mean()
        print(f"  {kind:5s} {distance_to_ball(match, rows, 0.4).median():4.1f} m    "
              f"({reached:.0%} of {len(rows)} reach a teammate)")

    # Figure 1: everything in the home team's view, so both halves go the same way.
    home_direction = attack_direction(match, HOME_GK)
    view = turn(events, home_direction)
    last = goals.iloc[-1]
    before = view[view["frame"] <= last["frame"]]
    first_frame = before.loc[before["type"] == "restart", "frame"].iloc[-1]  # the free kick it started with
    move = before[before["frame"] >= first_frame]
    ball = match[(match["team"] == BALL) & match["frame"].between(first_frame, move["end_frame"].max())]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.6), layout="constrained")
    draw_move(axes[0], move, turn(ball, home_direction))
    axes[0].set_title(f"The move before the {last['home']}-{last['away']}: period {last['period']}, "
                      f"{mmss(move['timestamp'].iloc[0])} to {mmss(last['timestamp'])}\n"
                      "arrows = event data (dashed: did not arrive), white dots = tracked ball", fontsize=11)
    draw_shots(axes[1], view)
    shots = half_totals(events)[["shots", "shots_on_target"]].groupby("team").sum()
    axes[1].set_title(f"All shots: home {shots.loc['home', 'shots']} ({shots.loc['home', 'shots_on_target']} on "
                      f"target), away {shots.loc['away', 'shots']} ({shots.loc['away', 'shots_on_target']} on "
                      f"target)\nhome (red) attacks to the right, away (blue) to the left", fontsize=11)
    out_path = os.path.join(FIG_DIR, "day15_events_on_pitch.png")
    fig.savefig(out_path, dpi=110)
    print("\nSaved:", out_path)

    # Figure 2: events and positions on the same clock.
    per_minute, line = {}, {}
    for team, table in tables.items():
        table = table.join(event_counts(events, table, team))
        means = window_means(table, ["passes_complete", "line_height"], 5)
        per_minute[team] = means["passes_complete"] * frames_in(table, 1)
        line[team] = means["line_height"]

    fig, axes = plt.subplots(2, 2, figsize=(16, 9), sharex=True, sharey="row", layout="constrained")
    clock = tables["home"]
    print("\nMost one-sided 5 minutes of passing in each half, and the back lines at that moment:")
    for col, period in enumerate((1, 2)):
        rows = (clock["period"] == period) & (clock["timestamp"] >= 5 * 60)  # from the first full window on
        minutes = clock.loc[rows, "timestamp"] / 60
        for ax, series in zip(axes[:, col], (per_minute, line)):
            for team in COLORS:
                ax.plot(minutes.iloc[::25], series[team][rows].iloc[::25], color=COLORS[team], linewidth=2, label=team)
            ax.grid(alpha=0.3)
        for goal in goals[goals["period"] == period].itertuples():
            for ax in axes[:, col]:
                ax.axvline(goal.timestamp / 60, color="gray", linewidth=1, zorder=1)
            axes[0, col].annotate(f"{goal.home}-{goal.away}", (goal.timestamp / 60, 1),
                                  xycoords=("data", "axes fraction"), textcoords="offset points",
                                  xytext=(0, 3 + 12 * (goal.Index % 2)),  # two heights: goals can be close
                                  ha="center", color="dimgray", fontsize=11)

        # Where one team passed most compared with the other.
        frame = (per_minute["home"] - per_minute["away"])[rows].abs().idxmax()
        at, passes = clock.loc[frame, "timestamp"], {team: 5 * per_minute[team][frame] for team in COLORS}
        print(f"  period {period}, {mmss(at)}: completed passes home {passes['home']:.0f} - away {passes['away']:.0f}, "
              f"back line home {line['home'][frame]:.1f} m, away {line['away'][frame]:.1f} m")
        axes[0, col].annotate(f"{passes['home']:.0f}-{passes['away']:.0f} in 5 min",
                              (at / 60, per_minute["home"][frame]),
                              xytext=(0, 8), textcoords="offset points", ha="center", fontsize=11)
        axes[1, col].annotate(f"{line['home'][frame]:.1f} m", (at / 60, line["home"][frame]),
                              xytext=(8, 5), textcoords="offset points", fontsize=11)
        axes[0, col].plot(at / 60, per_minute["home"][frame], "o", color=HOME_COLOR, markeredgecolor="black")
        axes[1, col].plot(at / 60, line["home"][frame], "o", color=HOME_COLOR, markeredgecolor="black")

        axes[0, col].set_title(f"Period {period}", loc="right", fontsize=13)
        axes[1, col].set_xlabel("Period clock (min)")
    axes[0, 0].set_xlim(0, 50)
    axes[0, 0].set_ylim(0, 12.5)
    axes[1, 0].set_ylim(0, 70)
    axes[0, 0].set_ylabel("Completed passes\nper minute")
    axes[1, 0].set_ylabel("Back line from\nown goal line (m)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2)
    fig.suptitle("Average of the last 5 minutes: passes from the event data (top), back line from the positions "
                 "(bottom)\ngray lines = goals, phases mixed, dead balls included", fontsize=13)
    out_path = os.path.join(FIG_DIR, "day15_passes_and_line.png")
    fig.savefig(out_path, dpi=110)
    print("\nSaved:", out_path)
    plt.show()
