import pandas as pd
from schema import BALL, COLUMNS, validate

PITCH_LENGTH = 105.0  # meters (x axis)
PITCH_WIDTH = 68.0    # meters (y axis)
FPS = 25              # Metrica tracking data: 25 frames per second

# Metrica Sample_Game_1
HOME_PATH = "data/raw/Sample_Game_1_RawTrackingData_Home_Team.csv"
AWAY_PATH = "data/raw/Sample_Game_1_RawTrackingData_Away_Team.csv"
HOME_GK = "Player11"
AWAY_GK = "Player25"


def load_tracking(path):
    """Load a Metrica tracking CSV and return a clean DataFrame in meters.

    Works for both the home and the away file (same layout).
    Adds a 'Period Time [s]' column: seconds since the start of the period.
    """
    df = pd.read_csv(path, skiprows=2)

    # Each player/ball has a named x column, followed by an unnamed y column.
    columns = list(df.columns)
    new_names = {}
    for i in range(len(columns)):
        col = columns[i]
        if col.startswith("Player") or col == "Ball":
            new_names[col] = col + "_x"
            new_names[columns[i + 1]] = col + "_y"
    df = df.rename(columns=new_names)

    # Convert normalized 0-1 coordinates to meters (pitch center = 0, 0).
    for col in df.columns:
        if col.endswith("_x"):
            df[col] = (df[col] - 0.5) * PITCH_LENGTH
        elif col.endswith("_y"):
            df[col] = (0.5 - df[col]) * PITCH_WIDTH

    # 'Time [s]' runs over the whole match: the 2nd half starts at ~2850 s.
    # Add a clock that restarts in every period. It is built from frame numbers
    # (exact integers): the first frame of each period gets 1/FPS = 0.04 s,
    # just like the first frame of the 1st half, so 1st-half times do not change.
    first_frame = df.groupby("Period")["Frame"].min()  # e.g. {1: 1, 2: 71269}
    df["Period Time [s]"] = (df["Frame"] - df["Period"].map(first_frame) + 1) / FPS

    return df


def filter_time(df, period, start_s, end_s):
    """Return rows of the given period between start_s and end_s.

    Times are seconds since the start of that period ('Period Time [s]'),
    so filter_time(df, 2, 0, 60) is the first minute of the 2nd half.
    """
    mask = (
        (df["Period"] == period)
        & (df["Period Time [s]"] >= start_s)
        & (df["Period Time [s]"] <= end_s)
    )
    return df[mask]


def _object_rows(df, team, name, player_id):
    """All frames of one object (a player or the ball) as common-schema rows."""
    return pd.DataFrame({
        "period": df["Period"],
        "frame": df["Frame"],
        "timestamp": df["Period Time [s]"],
        "team": team,
        "player_id": player_id,
        "x": df[name + "_x"],
        "y": df[name + "_y"],
    })


def to_common_schema(home, away):
    """Turn the wide home and away tables into the common schema (one row per object per frame).

    - A player without a position is not on the pitch (substitute, bench): no row.
    - The ball keeps a row in every frame. When it is missing, x and y stay
      NaN and is_visible is False, so the gap stays visible (it is not filled).
      Both files carry the same ball columns, so the ball comes from 'home'.
    - Metrica positions are measured, not estimated: confidence 1.0
      (0.0 for a missing ball).
    """
    parts = []
    for team, df in (("home", home), ("away", away)):
        for col in df.columns:
            if col.startswith("Player") and col.endswith("_x"):
                name = col[:-2]  # "Player7_x" -> "Player7"
                rows = _object_rows(df, team, name, name)
                parts.append(rows[rows["x"].notna() & rows["y"].notna()])  # off the pitch -> no row
    parts.append(_object_rows(home, BALL, "Ball", BALL))  # the ball keeps every frame

    long = pd.concat(parts, ignore_index=True)

    # A few names repeat millions of times: store them as categories
    # (small integer codes + one lookup table, like an enum in C++).
    long["team"] = long["team"].astype("category")
    long["player_id"] = long["player_id"].astype("category")

    long["is_visible"] = long["x"].notna() & long["y"].notna()
    long["confidence"] = long["is_visible"].astype(float)

    # Time order, like a live stream: all objects of frame 1, then frame 2, ...
    # 'stable' keeps the order inside a frame: home players, away players, ball.
    long = long.sort_values("frame", kind="stable")
    return long[COLUMNS].reset_index(drop=True)


def load_match(home_path, away_path):
    """Load both Metrica files and return the whole match in the common schema."""
    return to_common_schema(load_tracking(home_path), load_tracking(away_path))


if __name__ == "__main__":
    home = load_tracking(HOME_PATH)
    away = load_tracking(AWAY_PATH)
    match = to_common_schema(home, away)
    validate(match)
    print(f"Common schema: {len(match):,} rows x {len(match.columns)} columns, validate OK")
    print(match[match["frame"] == 1].to_string())

    # Check 1: every player position of the wide tables became exactly one row.
    wide_positions = 0
    for df in (home, away):
        x_cols = [c for c in df.columns if c.startswith("Player") and c.endswith("_x")]
        wide_positions += int(df[x_cols].notna().sum().sum())
    long_positions = int((match["team"] != BALL).sum())
    print(f"Player positions -> wide tables: {wide_positions:,} | common schema: {long_positions:,}")

    ball = match[match["team"] == BALL]
    print(f"Ball rows: {len(ball):,} (frames: {len(home):,}), visible in {ball['is_visible'].mean():.1%}")

    # Check 2: Day 4 numbers again (home outfield players, first 60 s),
    # now with groupby on the long table instead of a loop over frames.
    window = match[
        (match["period"] == 1) & (match["timestamp"] <= 60)
        & (match["team"] == "home") & (match["player_id"] != HOME_GK)
    ]
    by_frame = window.groupby("frame")
    depth = by_frame["x"].max() - by_frame["x"].min()
    width = by_frame["y"].max() - by_frame["y"].min()
    print("Frames:", len(depth))
    print(f"First frame -> depth: {depth.iloc[0]:.2f} m, width: {width.iloc[0]:.2f} m")
    print(f"Depth  avg/min/max: {depth.mean():.2f} / {depth.min():.2f} / {depth.max():.2f}")
    print(f"Width  avg/min/max: {width.mean():.2f} / {width.min():.2f} / {width.max():.2f}")