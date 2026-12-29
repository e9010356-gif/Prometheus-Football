"""Metrica Sports files -> the common data format (schema.py), in meters."""
import numpy as np
import pandas as pd

from prometheus.confidence import mark_guesses
from prometheus.goalkeeper import find_goalkeepers
from prometheus.pitch import PITCH_LENGTH, PITCH_WIDTH
from prometheus.schema import BALL, COLUMNS

FPS = 25  # Metrica tracking data: 25 frames per second

# Metrica Sample_Game_1
HOME_PATH = "data/raw/Sample_Game_1_RawTrackingData_Home_Team.csv"
AWAY_PATH = "data/raw/Sample_Game_1_RawTrackingData_Away_Team.csv"

ROUNDING = (1e-5 * PITCH_LENGTH, 1e-5 * PITCH_WIDTH)  # the files have 5 digits: about 1 mm


def meters_x(values):
    """Metrica x (0 = left goal line, 1 = right goal line) -> meters from the centre spot."""
    return (values - 0.5) * PITCH_LENGTH


def meters_y(values):
    """Metrica y (0 = top touchline, 1 = bottom touchline) -> meters from the centre spot, up is positive."""
    return (0.5 - values) * PITCH_WIDTH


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
            name = col.replace(" ", "")  # one name of the second match has a space in it
            new_names[col] = name + "_x"
            new_names[columns[i + 1]] = name + "_y"
    df = df.rename(columns=new_names)

    # Convert normalized 0-1 coordinates to meters (pitch center = 0, 0).
    for col in df.columns:
        if col.endswith("_x"):
            df[col] = meters_x(df[col])
        elif col.endswith("_y"):
            df[col] = meters_y(df[col])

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


def to_common_schema(home, away):
    """Turn the wide home and away tables into the common schema (one row per object per frame).

    - A player without a position is not on the pitch (substitute, bench): no row.
    - The ball keeps a row in every frame. When it is missing, x and y stay
      NaN and is_visible is False, so the gap stays visible (it is not filled).
      Both files carry the same ball columns, so the ball comes from 'home'.
    - A measured position has confidence 1.0, a missing ball 0.0. Metrica does
      not say that some player positions are only filled in, because he was out
      of view. mark_guesses() finds them; after a long gap he is not visible.
    - Metrica does not tell who the goalkeepers are: they are found by where they stand.
    """
    if not home["Frame"].equals(away["Frame"]):
        raise ValueError("the two files do not have the same frames: they are not from the same match")
    # Everybody and the ball side by side: one row per frame, one column per object.
    objects = [(team, table, column[:-2]) for team, table in (("home", home), ("away", away))  # Player7_x -> Player7
               for column in table.columns if column.startswith("Player") and column.endswith("_x")]
    objects.append((BALL, home, "Ball"))
    x, y = (np.column_stack([table[name + side] for _, table, name in objects]) for side in ("_x", "_y"))
    there = ~np.isnan(x) & ~np.isnan(y)
    rows = there.copy()   # off the pitch -> no row
    rows[:, -1] = True    # but the ball keeps every frame

    # Time order, like a live stream: all objects of frame 1, then frame 2, ... Inside a frame: home, away, ball.
    frame, number = np.nonzero(rows)
    long = pd.DataFrame({
        "period": home["Period"].to_numpy()[frame],
        "frame": home["Frame"].to_numpy()[frame],
        "timestamp": home["Period Time [s]"].to_numpy()[frame],
        # A few names repeat millions of times: store them as categories
        # (small integer codes + one lookup table, like an enum in C++).
        "team": pd.Categorical([team for team, _, _ in objects])[number],
        "player_id": pd.Categorical([*(name for _, _, name in objects[:-1]), BALL])[number],
        "x": x[rows],
        "y": y[rows],
        "confidence": there[rows].astype(float),
        "is_visible": there[rows],
    })
    long = mark_guesses(long, ROUNDING)
    long["is_goalkeeper"] = find_goalkeepers(long)
    return long[COLUMNS]


def load_match(home_path, away_path):
    """Load both Metrica files and return the whole match in the common schema."""
    return to_common_schema(load_tracking(home_path), load_tracking(away_path))
