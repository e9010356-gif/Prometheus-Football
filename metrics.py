import pandas as pd
from metrica_adapter import load_tracking, filter_time

GOALKEEPER = "Player11"


def get_outfield_players(df, goalkeeper):
    """Return player names (e.g. 'Player1') excluding the goalkeeper."""
    players = []
    for col in df.columns:
        if col.startswith("Player") and col.endswith("_x"):
            name = col[:-2]  # "Player7_x" -> "Player7"
            if name != goalkeeper:
                players.append(name)
    return players


def team_shape(row, players):
    """Return (depth, width) in meters for one frame. Skips players with missing data."""
    xs = []
    ys = []
    for p in players:
        x = row[p + "_x"]
        y = row[p + "_y"]
        if pd.isna(x) or pd.isna(y):
            continue
        xs.append(x)
        ys.append(y)

    if len(xs) == 0:
        return None, None

    depth = max(xs) - min(xs)   # along the pitch length (x)
    width = max(ys) - min(ys)   # across the pitch (y)
    return depth, width


if __name__ == "__main__":
    path = "data/raw/Sample_Game_1_RawTrackingData_Home_Team.csv"

    df = load_tracking(path)
    first_min = filter_time(df, 1, 0, 60)
    players = get_outfield_players(first_min, GOALKEEPER)
    print("Outfield players:", players)

    times = []
    depths = []
    widths = []
    for _, row in first_min.iterrows():
        depth, width = team_shape(row, players)
        if depth is None:
            continue
        times.append(row["Time [s]"])
        depths.append(depth)
        widths.append(width)

    print("Frames computed:", len(depths))
    print(f"First frame -> depth: {depths[0]:.2f} m, width: {widths[0]:.2f} m")
    print(f"Depth  avg/min/max: {sum(depths)/len(depths):.2f} / {min(depths):.2f} / {max(depths):.2f}")
    print(f"Width  avg/min/max: {sum(widths)/len(widths):.2f} / {min(widths):.2f} / {max(widths):.2f}")