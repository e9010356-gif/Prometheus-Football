"""Common data format (schema) shared by every input adapter.

Every adapter (Metrica now; tactical camera, phone and broadcast video later)
turns its own data into one long table: one row per object (player or ball)
per frame. The core of the system (metrics, profiles, change detection) only
reads this table, so it does not care where the data came from.

Coordinates: meters, origin (0, 0) = centre spot, x to the right
(-52.5 .. 52.5), y up (-34 .. 34). Adapters keep the real sides of the
pitch; analysis code calls normalize_direction() so that one chosen team
always attacks to the right.
"""

COLUMNS = ["period", "frame", "timestamp", "team", "player_id",
           "x", "y", "confidence", "is_visible"]
BALL = "ball"  # 'team' and 'player_id' value of the ball rows


def validate(df):
    """Raise ValueError if df breaks the common schema, otherwise return True."""
    if list(df.columns) != COLUMNS:
        raise ValueError(f"columns must be {COLUMNS}, got {list(df.columns)}")

    if df.duplicated(["period", "frame", "player_id"]).any():
        raise ValueError("the same object appears twice in one frame")

    # A visible object must have a position. The other way round is allowed:
    # a hidden object may carry an estimated position (low confidence).
    has_xy = df["x"].notna() & df["y"].notna()
    if (df["is_visible"] & ~has_xy).any():
        raise ValueError("a visible row has no x or y")

    if not df["confidence"].between(0, 1).all():
        raise ValueError("confidence must be between 0 and 1")

    return True


def attack_direction(df, goalkeeper):
    """Return {period: +1 or -1} for the goalkeeper's team.

    +1 = the team attacks to the right (+x) in that period, -1 = to the left.
    The goalkeeper stays near his own goal, so the sign of his average x
    tells which goal he defends (same idea as own_goal_x in first_days/metrics.py).
    """
    gk = df[(df["player_id"] == goalkeeper) & df["is_visible"]]
    mean_x = gk.groupby("period")["x"].mean()
    return {int(period): (1 if x < 0 else -1) for period, x in mean_x.items()}


def normalize_direction(df, goalkeeper):
    """Return a copy of df where the goalkeeper's team attacks to the right in every period.

    Periods where the team attacks to the left are rotated by 180 degrees
    around the centre spot: (x, y) -> (-x, -y). It is a rotation, not a
    mirror: flipping only x would also swap the team's left and right flanks.
    All rows of the period turn together (both teams and the ball), so the
    scene does not change; only the point of view moves to the other side.
    """
    direction = attack_direction(df, goalkeeper)

    missing = set(df["period"].unique()) - set(direction)
    if missing:
        raise ValueError(f"{goalkeeper} has no visible position in period(s) {sorted(missing)}")

    sign = df["period"].map(direction)  # +1 or -1 on every row
    out = df.copy()
    out["x"] = df["x"] * sign           # NaN * sign stays NaN: missing data stays missing
    out["y"] = df["y"] * sign
    return out
