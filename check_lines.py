"""Day 11 check: the back line and the gaps between the lines, drawn on the pitch.

The same three random frames as check_shape.py (seed 10). Home players are
coloured by line, by where they stand in that frame: the 4 deepest = back
line, the 2 most advanced = attack, everybody in between = midfield.
Dashed lines mark each line's average x. The numbers in the titles come
from shape_series(); in the terminal they are computed again with plain
Python (sort the players, take the averages) and compared.
"""
import os

import matplotlib.pyplot as plt
import numpy as np

from metrica_adapter import AWAY_GK, AWAY_PATH, HOME_GK, HOME_PATH, load_match
from pitch import HALF_LENGTH, draw_pitch
from schema import BALL, normalize_direction
from shape import BACK_LINE, FRONT_LINE, outfield_rows, shape_series

SEED = 10      # the same frames as check_shape.py
N_FRAMES = 3
FIG_DIR = "figures"
LINE_COLORS = {"back": "gold", "mid": "orange", "front": "red"}


def mmss(seconds):
    """Seconds -> 'mm:ss' (same as in main.py)."""
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"


def split_lines(players):
    """Home outfield players of one frame, deepest first, cut into the three lines."""
    players = players.sort_values("x")
    n = len(players)
    return {"back": players.iloc[:BACK_LINE],
            "mid": players.iloc[BACK_LINE:n - FRONT_LINE],
            "front": players.iloc[n - FRONT_LINE:]}


def arrow(ax, x1, x2, y, text, color):
    """Double arrow along the pitch length with its length written above it."""
    ax.annotate("", xy=(x2, y), xytext=(x1, y),
                arrowprops=dict(arrowstyle="<->", color=color, linewidth=2), zorder=6)
    ax.text((x1 + x2) / 2, y + 1.2, text, color=color, ha="center", fontsize=10,
            fontweight="bold", zorder=7)


if __name__ == "__main__":
    print("Loading the match and computing shape metrics...", flush=True)
    match = load_match(HOME_PATH, AWAY_PATH)
    view = normalize_direction(match, HOME_GK)  # home attacks to the right
    home_shape = shape_series(view, "home", HOME_GK)

    rng = np.random.default_rng(SEED)
    frames = np.sort(rng.choice(home_shape.index.to_numpy(), size=N_FRAMES, replace=False))
    print("Random frames:", frames.tolist())

    fig, axes = plt.subplots(1, N_FRAMES, figsize=(19, 5.6), layout="constrained")
    for ax, frame in zip(axes, frames):
        rows = view[view["frame"] == frame]
        s = home_shape.loc[frame]
        period, t = int(s["period"]), s["timestamp"]
        lines = split_lines(outfield_rows(rows, "home", HOME_GK))
        line_x = {name: group["x"].mean() for name, group in lines.items()}

        # Plain Python check: the same three numbers without shape_series.
        mine = [line_x["back"] + HALF_LENGTH, line_x["mid"] - line_x["back"], line_x["front"] - line_x["mid"]]
        theirs = [s["line_height"], s["def_mid_gap"], s["mid_att_gap"]]
        print(f"\nFrame {frame} (period {period}, {mmss(t)}), home: lines of "
              f"{len(lines['back'])}-{len(lines['mid'])}-{len(lines['front'])} players")
        print(f"  back line from own goal line: shape_series {theirs[0]:.2f} | plain {mine[0]:.2f} m")
        print(f"  back line -> midfield       : shape_series {theirs[1]:.2f} | plain {mine[1]:.2f} m")
        print(f"  midfield -> attack          : shape_series {theirs[2]:.2f} | plain {mine[2]:.2f} m")
        print("  all equal:", bool(np.allclose(mine, theirs)))

        draw_pitch(ax)
        away = rows[rows["team"] == "away"]
        ax.scatter(away["x"], away["y"], s=90, color="lightgray", edgecolors="black", zorder=3)
        gk = rows[rows["player_id"] == HOME_GK]
        ax.scatter(gk["x"], gk["y"], s=130, color="red", marker="s", edgecolors="black", zorder=4)
        for name, group in lines.items():
            color = LINE_COLORS[name]
            ax.scatter(group["x"], group["y"], s=150, color=color, edgecolors="black", zorder=5)
            ax.axvline(line_x[name], color=color, linestyle="--", linewidth=1.5, zorder=2)
        ball = rows[(rows["team"] == BALL) & rows["is_visible"]]
        ax.scatter(ball["x"], ball["y"], s=60, color="white", edgecolors="black", zorder=7)

        arrow(ax, -HALF_LENGTH, line_x["back"], 30, f"{s['line_height']:.1f} m", "white")
        arrow(ax, line_x["back"], line_x["mid"], -30, f"{s['def_mid_gap']:.1f} m", "gold")
        arrow(ax, line_x["mid"], line_x["front"], -30, f"{s['mid_att_gap']:.1f} m", "orange")
        ax.set_title(f"Period {period}, {mmss(t)} (frame {frame})\n"
                     f"back line {s['line_height']:.1f} m from own goal, gaps "
                     f"{s['def_mid_gap']:.1f} m and {s['mid_att_gap']:.1f} m", fontsize=10)

    fig.suptitle("Home team lines in 3 random frames (seed 10), home attacks to the right\n"
                 "gold = back line (4 deepest), orange = midfield, red = attack (2 most advanced); "
                 "away team grey", fontsize=13)
    os.makedirs(FIG_DIR, exist_ok=True)
    out_path = os.path.join(FIG_DIR, "day11_lines_check.png")
    fig.savefig(out_path, dpi=110)
    print("\nSaved:", out_path)
    plt.show()