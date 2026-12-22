import os
import matplotlib.pyplot as plt

from prometheus.metrica_adapter import load_tracking, filter_time
from metrics import (DATA_PATH, get_outfield_players, team_shape,
                     own_goal_x, goalkeeper_distance)
from prometheus.pitch import GOAL_AREA_DEPTH, PENALTY_SPOT_DISTANCE, PENALTY_AREA_DEPTH

GOALKEEPER = "Player11"
FIG_DIR = "figures"


if __name__ == "__main__":
    df = load_tracking(DATA_PATH)
    first_minute = filter_time(df, 1, 0, 60)
    players = get_outfield_players(df, GOALKEEPER)

    # --- Collect depth/width per frame, with time ---
    times, depths, widths = [], [], []
    for _, row in first_minute.iterrows():
        depth, width = team_shape(row, players)
        if depth is None:
            continue
        times.append(row["Time [s]"])
        depths.append(depth)
        widths.append(width)

    i_max = depths.index(max(depths))

    # --- Goalkeeper distance ---
    goal_x = own_goal_x(df, GOALKEEPER, 1)
    gk_dist = goalkeeper_distance(first_minute, GOALKEEPER, goal_x)

    # --- Plot: 3 panels sharing the time axis ---
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

    axes[0].plot(times, depths, color="tab:blue")
    axes[0].axvline(times[i_max], color="red", linestyle="--", linewidth=1)
    axes[0].set_ylabel("Depth (m)")

    axes[1].plot(times, widths, color="tab:green")
    axes[1].set_ylabel("Width (m)")

    axes[2].plot(first_minute["Time [s]"], gk_dist, color="tab:orange")
    for dist, label in [(GOAL_AREA_DEPTH, "goal area"),
                        (PENALTY_SPOT_DISTANCE, "penalty spot"),
                        (PENALTY_AREA_DEPTH, "penalty area edge")]:
        axes[2].axhline(dist, color="gray", linestyle=":", linewidth=1)
        axes[2].text(times[0], dist, label, va="bottom", fontsize=8, color="gray")
    axes[2].set_ylabel("GK to goal (m)")
    axes[2].set_xlabel("Time (s)")

    fig.suptitle("Home team shape - first 60 s of period 1")
    fig.tight_layout()

    os.makedirs(FIG_DIR, exist_ok=True)
    out_path = os.path.join(FIG_DIR, "day5_shape_timeseries.png")
    fig.savefig(out_path, dpi=150)
    print("Saved:", out_path)
    plt.show()
