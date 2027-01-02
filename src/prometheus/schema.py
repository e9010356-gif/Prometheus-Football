"""Common data format (schema) shared by every input adapter.

Every adapter (Metrica now; tactical camera, phone and broadcast video later)
turns its own data into one long table: one row per object (player or ball)
per frame. The core of the system (metrics, profiles, change detection) only
reads this table, so it does not care where the data came from.

What happens with the ball (passes, shots, duels) comes in a second table with
one row per event; its format is further down (EVENT_COLUMNS, EVENT_TYPES).

The rows are in time order, like a live stream.

Coordinates: meters, origin (0, 0) = centre spot, x to the right
(-52.5 .. 52.5), y up (-34 .. 34). Adapters keep the real sides of the
pitch; analysis code calls normalize_direction() so that one chosen team
always attacks to the right.

A player who is on the pitch but out of view keeps his row, with is_visible =
False: the system has to know how many players it does not see. A guess of
where he is may stand in x and y, with a low confidence (confidence.py), but
nothing is measured with it.
"""
import numpy as np
import pandas as pd

COLUMNS = ["period", "frame", "timestamp", "team", "player_id", "is_goalkeeper",
           "x", "y", "confidence", "is_visible"]
TEAMS = ("home", "away")
OPPONENT = {"home": "away", "away": "home"}
BALL = "ball"  # 'team' and 'player_id' value of the ball rows


def validate(df):
    """Raise ValueError if df breaks the common schema, otherwise return True."""
    if list(df.columns) != COLUMNS:
        raise ValueError(f"columns must be {COLUMNS}, got {list(df.columns)}")

    # The second half goes on counting the frames where the first one ends. So every object in every frame can have a
    # number of its own, and when they are sorted the same number twice stands side by side.
    player, names = pd.factorize(df["player_id"])
    if (np.diff(np.sort(df["frame"].to_numpy() * len(names) + player)) == 0).any():
        raise ValueError("the same object appears twice in one frame")

    # How long is a frame, and how fast is the ball? Whoever asks that looks from one row to the next.
    if (np.diff(df["frame"]) < 0).any():
        raise ValueError("rows must be in time order, like a live stream")

    # A visible object must have a position. The other way round is allowed:
    # a hidden object may carry an estimated position (low confidence).
    has_xy = df["x"].notna() & df["y"].notna()
    if (df["is_visible"] & ~has_xy).any():
        raise ValueError("a visible row has no x or y")

    if not df["confidence"].between(0, 1).all():
        raise ValueError("confidence must be between 0 and 1")

    # Every row says whether it is a goalkeeper. An adapter whose data does not tell can ask find_goalkeepers().
    if df["is_goalkeeper"].dtype != bool:
        raise ValueError("is_goalkeeper must be True or False in every row")
    if (df["is_goalkeeper"] & (df["team"] == BALL)).any():
        raise ValueError("the ball is no goalkeeper")

    return True


def attack_direction(df, team):
    """Return {period: +1 or -1} for a team.

    +1 = the team attacks to the right (+x) in that period, -1 = to the left.
    The goalkeeper stays near his own goal, so the sign of his average x
    tells which goal he defends (same idea as own_goal_x in first_days/metrics.py).
    """
    keepers = df[(df["team"] == team) & df["is_goalkeeper"] & df["is_visible"]]
    mean_x = keepers.groupby("period")["x"].mean()
    return {int(period): (1 if x < 0 else -1) for period, x in mean_x.items()}


def normalize_direction(df, team):
    """Return a copy of df where the team attacks to the right in every period.

    Periods where the team attacks to the left are rotated by 180 degrees
    around the centre spot: (x, y) -> (-x, -y). It is a rotation, not a
    mirror: flipping only x would also swap the team's left and right flanks.
    All rows of the period turn together (both teams and the ball), so the
    scene does not change; only the point of view moves to the other side.
    """
    direction = attack_direction(df, team)

    missing = set(df["period"].unique().tolist()) - set(direction)
    if missing:
        raise ValueError(f"no visible {team} goalkeeper in period(s) {sorted(missing)}")

    return turn(df, direction)


def turn(table, direction):
    """Return a copy with the periods of direction -1 rotated by 180 degrees.

    direction: {period: +1 or -1} from attack_direction(). Works on both tables,
    so events can be turned together with the positions they belong to.
    """
    sign = table["period"].map(direction)  # +1 or -1 on every row
    out = table.copy()
    for column in ("x", "y", "start_x", "start_y", "end_x", "end_y"):
        if column in table:
            out[column] = table[column] * sign  # NaN * sign stays NaN: missing data stays missing
    return out


# ---------------------------------------------------------------- events

# One row per event, from its start to its end: a pass starts at the passer and
# ends where the ball arrives. When nothing travels (a duel, a card) the end is
# the same moment, and positions the provider does not give stay empty: DFL, for
# example, does not tell where a pass ends.
EVENT_COLUMNS = ["period", "type", "outcome", "team", "player_id", "receiver_id",
                 "frame", "timestamp", "start_x", "start_y",
                 "end_frame", "end_timestamp", "end_x", "end_y"]

EVENT_TYPES = {  # type -> the possible outcomes
    # the ball leaves a player; it reaches a teammate, an opponent, or nobody
    "pass": ("complete", "incomplete", "out"),       # he had the ball and played it
    "touch": ("complete", "incomplete", "out"),      # first contact in a duel or when cutting out a pass
    "clearance": ("complete", "incomplete", "out"),  # kicked away from danger, meant for nobody
    "lost": ("tackled", "stopped"),                  # gone without a kick: taken off him, or play stopped
    "shot": ("goal", "saved", "blocked", "off_target"),
    "own_goal": ("goal",),                           # 'team' is the team of the player: it counts for the other
    # the ball comes to a player, or is fought over
    "recovery": ("interception", "tackle", "save", "block", "loose_ball"),
    "duel": ("won", "lost", "even"),
    # the referee
    "fouled": ("free_kick",),
    "restart": ("kick_off", "throw_in", "free_kick", "corner", "penalty", "goal_kick"),
    "card": ("yellow", "red"),
}


def validate_events(events):
    """Raise ValueError if the table breaks the common event format, otherwise return True."""
    if list(events.columns) != EVENT_COLUMNS:
        raise ValueError(f"columns must be {EVENT_COLUMNS}, got {list(events.columns)}")

    for kind, outcome in events[["type", "outcome"]].drop_duplicates().itertuples(index=False):
        if outcome not in EVENT_TYPES.get(kind, ()):
            raise ValueError(f"unknown event: type {kind!r} with outcome {outcome!r}")

    in_order = events.sort_values(["period", "frame"], kind="stable").index
    if not in_order.equals(events.index):
        raise ValueError("events must be in time order, like a live stream")

    if (events["end_frame"] < events["frame"]).any():
        raise ValueError("an event ends before it starts")

    travels = events["type"].isin(["pass", "shot"])
    if events.loc[travels, ["start_x", "start_y"]].isna().any(axis=None):
        raise ValueError("a pass or a shot has no start position")
    if (events["end_x"].isna() != events["end_y"].isna()).any():
        raise ValueError("an event ends at half a position")

    return True
