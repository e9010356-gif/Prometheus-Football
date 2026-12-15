import numpy as np
import pandas as pd

from metrica_adapter import load_tracking, filter_time

GOAL_X = 52.5  # half pitch length in meters (105 / 2)
DATA_PATH = "data/raw/Sample_Game_1_RawTrackingData_Home_Team.csv"


def get_outfield_players(df, goalkeeper):
    """Return player names (e.g. 'Player1') except the goalkeeper."""
    players = []
    for col in df.columns:
        if col.startswith("Player") and col.endswith("_x"):
            name = col[:-2]
            if name != goalkeeper:
                players.append(name)
    return players


def team_shape(row, players):
    """Return (depth, width) in meters for one frame. (None, None) if no data."""
    xs = []
    ys = []
    for p in players:
        x = row[f"{p}_x"]
        y = row[f"{p}_y"]
        if pd.isna(x) or pd.isna(y):
            continue
        xs.append(x)
        ys.append(y)
    if len(xs) == 0:
        return None, None
    depth = max(xs) - min(xs)
    width = max(ys) - min(ys)
    return depth, width


def own_goal_x(df, goalkeeper, period):
    """Return x of the goal this goalkeeper defends in the given period."""
    period_rows = df[df["Period"] == period]
    mean_x = period_rows[f"{goalkeeper}_x"].mean()
    if mean_x < 0:
        return -GOAL_X
    return GOAL_X


def goalkeeper_distance(df, goalkeeper, goal_x):
    """Distance (m) from goalkeeper to his own goal center, per frame."""
    dx = df[f"{goalkeeper}_x"] - goal_x
    dy = df[f"{goalkeeper}_y"] - 0.0
    return np.sqrt(dx ** 2 + dy ** 2)


if __name__ == "__main__":
    df = load_tracking(DATA_PATH)
    first_minute = filter_time(df, 1, 0, 60)

    # --- Team shape (Day 4) ---
    players = get_outfield_players(df, "Player11")
    print("Outfield players:", len(players))

    depths = []
    widths = []
    for _, row in first_minute.iterrows():
        depth, width = team_shape(row, players)
        if depth is None:
            continue
        depths.append(depth)
        widths.append(width)

    print(f"First frame | depth {depths[0]:.2f} m, width {widths[0]:.2f} m")
    print(f"Depth (m) | mean {np.mean(depths):.2f}, min {min(depths):.2f}, max {max(depths):.2f}")
    print(f"Width (m) | mean {np.mean(widths):.2f}, min {min(widths):.2f}, max {max(widths):.2f}")

    # --- Goalkeeper metric (Day 5) ---
    goal_x_p1 = own_goal_x(df, "Player11", 1)
    goal_x_p2 = own_goal_x(df, "Player11", 2)
    print("Own goal x | period 1:", goal_x_p1, "| period 2:", goal_x_p2)

    gk_dist = goalkeeper_distance(first_minute, "Player11", goal_x_p1)
    print(f"GK distance to own goal (m) | "
          f"mean {gk_dist.mean():.2f}, min {gk_dist.min():.2f}, max {gk_dist.max():.2f}")