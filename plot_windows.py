"""Day 13 figures: what a time window does, and the new gap on the pitch.

Figure 1 (day13_line_opp_gap.png): two moments with an average gap between
the home back line and the opponents' centre. In the second one the back
line is 40 m deeper, but the gap is the same. Lines and arrows are drawn
from the positions, the numbers come from match_metrics(): they must agree.

Figure 2 (day13_windows.png): the home back line as an average of the last
1, 3 and 5 minutes, measured from its own goal line (top) and up to the
opponents' centre (bottom). A meter is equally tall in both rows, so the
rows can be compared by eye. Phases are still mixed and dead balls are
still in (Day 17).
"""
import os

import matplotlib.pyplot as plt

from main import mmss
from metrica_adapter import AWAY_GK, AWAY_PATH, HOME_GK, HOME_PATH, load_match
from pitch import HALF_LENGTH, draw_pitch
from plot_two_halves import AWAY_COLOR, HOME_COLOR
from schema import BALL, normalize_direction
from shape import BACK_LINE, outfield_rows
from team_metrics import match_metrics
from time_windows import WINDOWS, noise_floor, window_means

FIG_DIR = "figures"
LINE_HEIGHTS = (60, 20)  # figure 1: one moment with a high back line, one with a deep back line (m)
WINDOW_STYLE = {1: ("#ee9a9a", 1.2), 3: ("#d93a3a", 1.6), 5: ("#7d1416", 2.4)}  # minutes: (color, line width)
PANELS = [  # (column, axis label, y range in meters)
    ("line_height", "Back line from\nown goal line (m)", (0, 80)),
    ("line_opp_gap", "Back line to\nopponents' centre (m)", (0, 30)),
]


def pick_frames(home, ball_visible):
    """Frames with an average gap and a visible ball, one per wanted back line height."""
    average = home["line_opp_gap"].mean()
    usual = home[((home["line_opp_gap"] - average).abs() < 0.1) & ball_visible]
    return [(usual["line_height"] - height).abs().idxmin() for height in LINE_HEIGHTS]


def arrow(ax, x1, x2, y, text, color):
    """Double arrow along the pitch with its length written above it."""
    ax.annotate("", xy=(x2, y), xytext=(x1, y),
                arrowprops=dict(arrowstyle="<->", color=color, linewidth=2), zorder=6)
    ax.text((x1 + x2) / 2, y + 1.2, text, color=color, ha="center", fontsize=11,
            fontweight="bold", zorder=7)


def draw_moment(ax, rows, metrics):
    """One frame on the pitch: both teams, the home back line and the opponents' centre."""
    draw_pitch(ax)
    home = outfield_rows(rows, "home", HOME_GK).sort_values("x")
    away = outfield_rows(rows, "away", AWAY_GK)
    back, rest = home.iloc[:BACK_LINE], home.iloc[BACK_LINE:]
    keepers = rows[rows["player_id"].isin([HOME_GK, AWAY_GK])]
    ball = rows[rows["team"] == BALL]

    ax.scatter(rest["x"], rest["y"], s=130, color=HOME_COLOR, edgecolors="black", zorder=4)
    ax.scatter(back["x"], back["y"], s=130, color="gold", edgecolors="black", zorder=5)
    ax.scatter(away["x"], away["y"], s=130, color=AWAY_COLOR, edgecolors="black", zorder=4)
    colors = [HOME_COLOR if team == "home" else AWAY_COLOR for team in keepers["team"]]
    ax.scatter(keepers["x"], keepers["y"], s=130, color=colors, marker="s", edgecolors="black", zorder=4)
    ax.scatter(ball["x"], ball["y"], s=60, color="white", edgecolors="black", zorder=8)

    back_x, centre_x = back["x"].mean(), away["x"].mean()
    ax.axvline(back_x, color="gold", linestyle="--", linewidth=1.5, zorder=2)
    ax.axvline(centre_x, color=AWAY_COLOR, linestyle="--", linewidth=1.5, zorder=2)
    ax.plot(centre_x, away["y"].mean(), "X", color=AWAY_COLOR, markeredgecolor="black", markersize=15, zorder=6)
    arrow(ax, -HALF_LENGTH, back_x, 30, f"{metrics['line_height']:.1f} m", "white")
    arrow(ax, back_x, centre_x, -31, f"{metrics['line_opp_gap']:.1f} m", "white")


if __name__ == "__main__":
    print("Loading the match and computing every metric for both teams...", flush=True)
    match = load_match(HOME_PATH, AWAY_PATH)
    home = match_metrics(match, {"home": HOME_GK, "away": AWAY_GK})["home"]
    os.makedirs(FIG_DIR, exist_ok=True)

    # Figure 1: the same gap at two very different back line heights.
    view = normalize_direction(match, HOME_GK)  # home attacks to the right
    ball_visible = view[view["team"] == BALL].set_index("frame")["is_visible"]
    fig, axes = plt.subplots(1, len(LINE_HEIGHTS), figsize=(16, 6.4), layout="constrained")
    for ax, frame in zip(axes, pick_frames(home, ball_visible)):
        m = home.loc[frame]
        draw_moment(ax, view[view["frame"] == frame], m)
        title = f"Period {int(m['period'])}, {mmss(m['timestamp'])} (frame {frame})"
        print(f"{title}: back line {m['line_height']:.1f} m from own goal line, "
              f"{m['line_opp_gap']:.1f} m behind the opponents' centre")
        ax.set_title(title)
    fig.suptitle("Two moments: the back line is 40 m deeper, the gap to the opponents' centre is the same\n"
                 "home red, its back line gold; away blue, X = centre of its outfield players", fontsize=13)
    out_path = os.path.join(FIG_DIR, "day13_line_opp_gap.png")
    fig.savefig(out_path, dpi=110)
    print("Saved:", out_path)

    # Figure 2: 1-, 3- and 5-minute windows over the whole match.
    columns = [column for column, _, _ in PANELS]
    means = {minutes: window_means(home, columns, minutes) for minutes in WINDOWS}
    floor = noise_floor(home, columns, 5)
    ranges = [high - low for _, _, (low, high) in PANELS]
    fig, axes = plt.subplots(len(PANELS), 2, figsize=(16, 9), sharex="col", sharey="row",
                             height_ratios=ranges, layout="constrained")
    for col_i, period in enumerate((1, 2)):
        rows = home["period"] == period
        clock = home.loc[rows, "timestamp"] / 60
        for row_i, (column, label, y_range) in enumerate(PANELS):
            ax = axes[row_i, col_i]
            for minutes in WINDOWS:
                color, width = WINDOW_STYLE[minutes]
                line = means[minutes].loc[rows, column]
                # One point per second is enough for the picture.
                ax.plot(clock.iloc[::25], line.iloc[::25], color=color, linewidth=width,
                        label=f"average of the last {minutes} min")
            ax.set_ylim(*y_range)
            ax.grid(alpha=0.3)
            if col_i == 0:
                ax.set_ylabel(label)
                ax.set_title(f"5-minute average: changes of up to {floor[column]:.1f} m "
                             "from one window to the next are normal", loc="left", fontsize=10)
        axes[0, col_i].set_title(f"Period {period}", loc="right", fontsize=13)
        axes[-1, col_i].set_xlabel("Period clock (min)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(WINDOWS))
    fig.suptitle("Home back line: from its own goal line it swings with the play, "
                 "from the opponents' centre it hardly moves\n"
                 "same scale in both rows - phases mixed, dead balls included", fontsize=13)
    out_path = os.path.join(FIG_DIR, "day13_windows.png")
    fig.savefig(out_path, dpi=110)
    print("Saved:", out_path)
    plt.show()