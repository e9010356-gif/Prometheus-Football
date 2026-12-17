import pandas as pd

PITCH_LENGTH = 105.0  # meters (x axis)
PITCH_WIDTH = 68.0    # meters (y axis)
FPS = 25              # Metrica tracking data: 25 frames per second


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


if __name__ == "__main__":
    path = "data/raw/Sample_Game_1_RawTrackingData_Home_Team.csv"

    df = load_tracking(path)

    for period in (1, 2):
        rows = df[df["Period"] == period]
        print(
            f"Period {period}: frames {rows['Frame'].min()}-{rows['Frame'].max()} | "
            f"match clock {rows['Time [s]'].min():.2f}-{rows['Time [s]'].max():.2f} s | "
            f"period clock {rows['Period Time [s]'].min():.2f}-{rows['Period Time [s]'].max():.2f} s"
        )

    first_min = filter_time(df, 1, 0, 60)
    second_half_first_min = filter_time(df, 2, 0, 60)
    print("Frames in first 60 s of the 1st half:", len(first_min))
    print("Frames in first 60 s of the 2nd half:", len(second_half_first_min))
    print(second_half_first_min[["Frame", "Time [s]", "Period Time [s]"]].head(3))