import pandas as pd
from prometheus.metrica_adapter import load_tracking, filter_time
from prometheus.pitch import PITCH_LENGTH

# This first version has to be told who the goalkeepers are.
GOALKEEPER = HOME_GK = "Player11"
AWAY_GK = "Player25"
DATA_PATH = "data/raw/Sample_Game_1_RawTrackingData_Home_Team.csv"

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


def own_goal_x(df, goalkeeper, period):
    """Return the x (meters) of the goal this team defends in the given period.

    The goalkeeper stays near his own goal, so the sign of his average x
    tells the side: negative -> left goal (-52.5), positive -> right goal (+52.5).
    """
    in_period = df[df["Period"] == period]
    mean_x = in_period[goalkeeper + "_x"].mean()
    if mean_x < 0:
        return -PITCH_LENGTH / 2
    return PITCH_LENGTH / 2


def goalkeeper_distance(df, goalkeeper, goal_x):
    """Distance (meters) from the goalkeeper to the center of his goal (goal_x, 0), every frame."""
    dx = df[goalkeeper + "_x"] - goal_x
    dy = df[goalkeeper + "_y"]
    return (dx ** 2 + dy ** 2) ** 0.5


def last_defender_gap(df, goalkeeper, players, goal_x):
    """Goalkeeper-to-last-defender gap along the pitch length, every frame.

    Distances are measured from the team's own goal line along x, so the
    result does not depend on which side the team defends.
    'Last defender' = the outfield player closest to his own goal line.

    Returns a DataFrame (same index as df) with columns:
      gk_depth      goalkeeper's distance from his own goal line (m)
      line_depth    last defender's distance from his own goal line (m)
      gap           line_depth - gk_depth (m); negative = goalkeeper is
                    further from goal than the last defender
      last_defender name of the last defender, e.g. "Player2"
    No phase split yet: in and out of possession are mixed (Day 17).
    """
    # +1 if the team defends the left goal (attacks to the right), -1 otherwise.
    direction = 1 if goal_x < 0 else -1

    x_cols = [p + "_x" for p in players]
    depths = (df[x_cols] - goal_x) * direction  # rows = frames, columns = players
    depths.columns = players                    # "Player2_x" -> "Player2"

    line_depth = depths.min(axis=1)             # per frame (row); NaN players are skipped
    gk_depth = (df[goalkeeper + "_x"] - goal_x) * direction

    result = pd.DataFrame({
        "gk_depth": gk_depth,
        "line_depth": line_depth,
        "gap": line_depth - gk_depth,
    })

    # Name of the last defender. idxmin fails on a frame where every value is
    # NaN, so only frames with at least one outfield player are used; pandas
    # matches rows by index and leaves the other frames as NaN.
    valid = depths.dropna(how="all")
    result["last_defender"] = valid.idxmin(axis=1)
    return result


if __name__ == "__main__":
    path = "data/raw/Sample_Game_1_RawTrackingData_Home_Team.csv"

    df = load_tracking(path)
    first_min = filter_time(df, 1, 0, 60)
    players = get_outfield_players(first_min, GOALKEEPER)
    print("Outfield players:", players)

    # --- Team shape (Day 4) ---
    depths = []
    widths = []
    for _, row in first_min.iterrows():
        depth, width = team_shape(row, players)
        if depth is None:
            continue
        depths.append(depth)
        widths.append(width)

    print("Frames computed:", len(depths))
    print(f"First frame -> depth: {depths[0]:.2f} m, width: {widths[0]:.2f} m")
    print(f"Depth  avg/min/max: {sum(depths)/len(depths):.2f} / {min(depths):.2f} / {max(depths):.2f}")
    print(f"Width  avg/min/max: {sum(widths)/len(widths):.2f} / {min(widths):.2f} / {max(widths):.2f}")

    # --- Goalkeeper distance to own goal (Day 5) ---
    goal_x_1 = own_goal_x(df, GOALKEEPER, 1)
    goal_x_2 = own_goal_x(df, GOALKEEPER, 2)
    print(f"Own goal x -> 1st half: {goal_x_1}, 2nd half: {goal_x_2}")

    gk_dist = goalkeeper_distance(first_min, GOALKEEPER, goal_x_1)
    print(f"GK to goal avg/min/max: {gk_dist.mean():.2f} / {gk_dist.min():.2f} / {gk_dist.max():.2f} m")

    # --- Goalkeeper to last defender (Day 6) ---
    gap = last_defender_gap(first_min, GOALKEEPER, players, goal_x_1)
    print(f"GK depth   avg/min/max: {gap['gk_depth'].mean():.2f} / {gap['gk_depth'].min():.2f} / {gap['gk_depth'].max():.2f} m")
    print(f"Line depth avg/min/max: {gap['line_depth'].mean():.2f} / {gap['line_depth'].min():.2f} / {gap['line_depth'].max():.2f} m")
    print(f"Gap        avg/min/max: {gap['gap'].mean():.2f} / {gap['gap'].min():.2f} / {gap['gap'].max():.2f} m")
    print("Last defender (share of frames):")
    print(gap["last_defender"].value_counts(normalize=True).round(2))
