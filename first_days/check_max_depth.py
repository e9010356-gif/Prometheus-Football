import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from prometheus.metrica_adapter import load_tracking, filter_time
from metrics import DATA_PATH, get_outfield_players, team_shape
from prometheus.drawing import draw_pitch

GOALKEEPER = "Player11"
FPS = 25
FIG_DIR = "figures"


def plot_frame(ax, row, players, goalkeeper, title):
    """Draw one frame on the pitch: players, goalkeeper, ball, depth/width box."""
    draw_pitch(ax)

    xs, ys = [], []
    for p in players:
        x, y = row[f"{p}_x"], row[f"{p}_y"]
        if pd.isna(x) or pd.isna(y):
            continue
        xs.append(x)
        ys.append(y)
        ax.plot(x, y, "o", color="red", markeredgecolor="black", markersize=9, zorder=3)
        ax.text(x, y + 1.8, p.replace("Player", ""), color="white",
                fontsize=7, ha="center", zorder=4)

    # Goalkeeper (not part of team shape)
    gx, gy = row[f"{goalkeeper}_x"], row[f"{goalkeeper}_y"]
    if not (pd.isna(gx) or pd.isna(gy)):
        ax.plot(gx, gy, "s", color="yellow", markeredgecolor="black", markersize=9, zorder=3)

    # Ball
    bx, by = row["Ball_x"], row["Ball_y"]
    if not (pd.isna(bx) or pd.isna(by)):
        ax.plot(bx, by, "o", color="white", markeredgecolor="black", markersize=6, zorder=5)

    # Depth/width box drawn from raw positions
    ax.add_patch(Rectangle((min(xs), min(ys)), max(xs) - min(xs), max(ys) - min(ys),
                           fill=False, edgecolor="yellow", linestyle="--",
                           linewidth=1.5, zorder=2))

    # Numbers from the metric function (should match the box)
    depth, width = team_shape(row, players)
    ax.set_title(f"{title}\nframe {int(row['Frame'])}, t = {row['Time [s]']:.2f} s | "
                 f"depth {depth:.2f} m, width {width:.2f} m")


if __name__ == "__main__":
    df = load_tracking(DATA_PATH)
    first_minute = filter_time(df, 1, 0, 60)
    players = get_outfield_players(df, GOALKEEPER)

    # --- Find the frame with maximum depth ---
    indices, depths = [], []
    for idx, row in first_minute.iterrows():
        depth, _ = team_shape(row, players)
        if depth is None:
            continue
        indices.append(idx)
        depths.append(depth)

    i_max = depths.index(max(depths))
    max_idx = indices[i_max]
    max_row = first_minute.loc[max_idx]
    first_row = first_minute.iloc[0]

    # --- Who are the two extreme players in that frame? ---
    valid_x = {}
    for p in players:
        x = max_row[f"{p}_x"]
        if not pd.isna(x):
            valid_x[p] = x
    front_player = max(valid_x, key=valid_x.get)   # largest x = most advanced
    back_player = min(valid_x, key=valid_x.get)    # smallest x = deepest
    print(f"Max depth frame {int(max_row['Frame'])}, t = {max_row['Time [s]']:.2f} s")
    print(f"Most advanced: {front_player} (x = {valid_x[front_player]:.2f} m)")
    print(f"Deepest:       {back_player} (x = {valid_x[back_player]:.2f} m)")

    # --- Real or noise? Speed of those two players, ~1 s before and after ---
    pos = first_minute.index.get_loc(max_idx)
    window = first_minute.iloc[max(pos - FPS, 0): pos + FPS + 1]
    for p in (front_player, back_player):
        step = np.sqrt(window[f"{p}_x"].diff() ** 2 + window[f"{p}_y"].diff() ** 2)
        speed = step * FPS
        print(f"{p}: max speed in +-1 s = {speed.max():.1f} m/s")

    # --- Plot first frame and max-depth frame side by side ---
    fig, axes = plt.subplots(1, 2, figsize=(18, 6.5))
    plot_frame(axes[0], first_row, players, GOALKEEPER, "First frame")
    plot_frame(axes[1], max_row, players, GOALKEEPER, "Max depth frame")
    fig.tight_layout()

    os.makedirs(FIG_DIR, exist_ok=True)
    out_path = os.path.join(FIG_DIR, "day5_max_depth_check.png")
    fig.savefig(out_path, dpi=150)
    print("Saved:", out_path)
    plt.show()
