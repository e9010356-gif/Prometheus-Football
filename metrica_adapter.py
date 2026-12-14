import pandas as pd

PITCH_LENGTH = 105.0  # meters (x axis)
PITCH_WIDTH = 68.0    # meters (y axis)


def load_tracking(path):
    """Load a Metrica tracking CSV and return a clean DataFrame in meters."""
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

    return df


def filter_time(df, period, start_s, end_s):
    """Return rows of the given period between start_s and end_s (match clock, seconds)."""
    mask = (
        (df["Period"] == period)
        & (df["Time [s]"] >= start_s)
        & (df["Time [s]"] <= end_s)
    )
    return df[mask]


if __name__ == "__main__":
    path = "data/raw/Sample_Game_1_RawTrackingData_Home_Team.csv"

    df = load_tracking(path)
    first_min = filter_time(df, 1, 0, 60)

    print("Frames in first 60 s:", len(first_min))
    print(first_min[["Player1_x", "Player1_y", "Ball_x", "Ball_y"]].head(3))