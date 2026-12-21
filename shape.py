"""Team shape metrics on the common schema (Day 10).

One row per frame for one team, outfield players only (the goalkeeper has
his own metrics in metrics.py). Call it on normalize_direction(match, gk),
so the team attacks to the right and the numbers mean the same thing in
both halves and for both teams:

  n_players      visible outfield players in the frame (Day 24: confidence)
  depth, width   max - min of x and y (the Day 4 metrics, same numbers)
  centroid_x     team centre along the pitch = block height
                 (+ = in the opponent's half, - = in its own half)
  centroid_y     team centre across the pitch = the flank it leans to
                 (+ = its left flank, - = its right flank)
  stretch_index  average distance of the players to the centroid
                 (small = compact; every player counts, not only two)
  hull_area      area of the convex hull around the players, in m^2
                 ("surface area" in the literature); NaN with fewer than
                 3 players, 0 when they all stand on one line
  line_height    distance of the back line (the 4 deepest outfield players,
                 on average) from the team's own goal line, in meters
  def_mid_gap    distance between the back line and the midfield
  mid_att_gap    distance between the midfield and the attack (the 2 most
                 advanced players). Lines are set by where the players stand
                 in that frame, not by name, so position swaps are fine.
"""
import numpy as np
import pandas as pd

COLLINEAR_EPS = 1e-9  # m^2: a cross product this small counts as "on one line" (rounding noise)
OWN_GOAL_X = -52.5    # own goal line in the team's own view (normalize_direction)
BACK_LINE = 4         # the 4 deepest outfield players form the back line
FRONT_LINE = 2        # the 2 most advanced form the attack; everybody in between is midfield


def outfield_rows(df, team, goalkeeper):
    """Visible rows of one team's outfield players (goalkeeper and ball left out)."""
    mask = (df["team"] == team) & (df["player_id"] != goalkeeper) & df["is_visible"]
    return df[mask]


def frame_arrays(players):
    """Players as a grid: one row per frame (in frame order), one column per player slot.

    Returns xs, ys with shape (frames, slots); NaN where a frame has fewer players.
    """
    frame_no, row = np.unique(players["frame"].to_numpy(), return_inverse=True)
    slot = players.groupby("frame").cumcount().to_numpy()  # 0, 1, 2, ... inside each frame
    n_slots = slot.max() + 1 if len(slot) else 0
    xs = np.full((len(frame_no), n_slots), np.nan)
    ys = np.full((len(frame_no), n_slots), np.nan)
    xs[row, slot] = players["x"].to_numpy()
    ys[row, slot] = players["y"].to_numpy()
    return xs, ys


def hull_areas(xs, ys):
    """Convex hull area of every frame at once (gift wrapping, vectorized over frames).

    Start at the leftmost player, who is always a corner of the hull. From each
    corner, the next corner is the player who leaves everybody else on the left.
    Walking around like this (counter-clockwise) until we are back at the start,
    the shoelace formula adds up the area edge by edge. Each numpy line does the
    same step for every frame at once, so Python loops slots x slots times
    (11 x 11), not once per frame.
    """
    if xs.size == 0:
        return np.full(len(xs), np.nan)
    n_frames, n_slots = xs.shape
    rows = np.arange(n_frames)
    n_points = (~np.isnan(xs)).sum(axis=1)

    # Start: smallest x (smallest y among equal x) -> always a corner of the hull.
    x_min = np.where(np.isnan(xs), np.inf, xs).min(axis=1)
    start = np.where(xs == x_min[:, None], ys, np.inf).argmin(axis=1)
    sx, sy = xs[rows, start], ys[rows, start]

    current = start.copy()
    twice_area = np.zeros(n_frames)
    done = n_points < 3                     # fewer than 3 players: nothing to measure
    for _ in range(n_slots):                # a hull has at most n_slots corners
        cx, cy = xs[rows, current], ys[rows, current]
        best = current.copy()               # no candidate yet (a zero-length edge)
        bx, by = cx.copy(), cy.copy()
        for r in range(n_slots):            # try every player as the next corner
            rx, ry = xs[:, r], ys[:, r]
            # Cross product: > 0 r is left of the edge current -> best, < 0 right, 0 same line.
            cross = (bx - cx) * (ry - cy) - (by - cy) * (rx - cx)
            farther = (rx - cx) ** 2 + (ry - cy) ** 2 > (bx - cx) ** 2 + (by - cy) ** 2
            # r on the right: the edge would leave r outside, so r is better.
            # On the same line: the farther one is better. Empty slots (NaN) -> False.
            better = (cross < -COLLINEAR_EPS) | ((np.abs(cross) <= COLLINEAR_EPS) & farther)
            best = np.where(better, r, best)
            bx = np.where(better, rx, bx)
            by = np.where(better, ry, by)
        twice_area += np.where(done, 0.0, cx * by - bx * cy)  # shoelace term of this edge
        current = np.where(done, current, best)
        done = done | ((bx == sx) & (by == sy))  # back at the start position: closed
        if done.all():
            break

    area = np.abs(twice_area) / 2
    area[(n_points < 3) | ~done] = np.nan  # not closed (should not happen): no forced answer
    return area


def line_metrics(xs):
    """Back line height and the gaps between the three lines, for every frame at once.

    xs: x values with shape (frames, slots), NaN where a slot is empty.
    Returns line_height, def_mid_gap, mid_att_gap (NaN when a frame has too
    few players for three lines).
    """
    xs = np.sort(xs, axis=1)                  # deepest player first; empty slots (NaN) go last
    n = (~np.isnan(xs)).sum(axis=1)[:, None]  # players in each frame, as a column
    rank = np.arange(xs.shape[1])             # 0 = deepest, 1 = next, ...
    back = (rank < BACK_LINE) & (rank < n)
    front = (rank >= n - FRONT_LINE) & (rank < n)
    mid = (rank >= BACK_LINE) & (rank < n - FRONT_LINE)

    def line_x(mask):
        """Average x of the players in one line, per frame."""
        return np.where(mask, xs, 0.0).sum(axis=1) / np.maximum(mask.sum(axis=1), 1)

    back_x, mid_x, front_x = line_x(back), line_x(mid), line_x(front)
    too_few = n[:, 0] < BACK_LINE + FRONT_LINE + 1  # no midfield left
    line_height = np.where(too_few, np.nan, back_x - OWN_GOAL_X)
    def_mid_gap = np.where(too_few, np.nan, mid_x - back_x)
    mid_att_gap = np.where(too_few, np.nan, front_x - mid_x)
    return line_height, def_mid_gap, mid_att_gap


def shape_series(df, team, goalkeeper):
    """Return a DataFrame indexed by frame with the team's shape metrics."""
    players = outfield_rows(df, team, goalkeeper)
    by_frame = players.groupby("frame")

    out = pd.DataFrame({
        "period": by_frame["period"].first(),
        "timestamp": by_frame["timestamp"].first(),
        "n_players": by_frame.size(),
        "depth": by_frame["x"].max() - by_frame["x"].min(),
        "width": by_frame["y"].max() - by_frame["y"].min(),
        "centroid_x": by_frame["x"].mean(),
        "centroid_y": by_frame["y"].mean(),
    })

    # Stretch index: every row gets the centre of its own frame (transform),
    # then the distance of each player to it is averaged per frame.
    cx = by_frame["x"].transform("mean")
    cy = by_frame["y"].transform("mean")
    distance = np.hypot(players["x"] - cx, players["y"] - cy)
    out["stretch_index"] = distance.groupby(players["frame"]).mean()

    # Hull area of all frames in one go; the grid rows are in the same frame order as out.
    xs, ys = frame_arrays(players)
    out["hull_area"] = hull_areas(xs, ys)

    # Lines (Day 11): back line height and the gaps between the lines.
    out["line_height"], out["def_mid_gap"], out["mid_att_gap"] = line_metrics(xs)

    return out


if __name__ == "__main__":
    import time

    from metrica_adapter import AWAY_GK, AWAY_PATH, HOME_GK, HOME_PATH, load_match
    from schema import normalize_direction

    print("Loading the match...", flush=True)
    start = time.perf_counter()
    match = load_match(HOME_PATH, AWAY_PATH)
    print(f"Loaded {len(match):,} rows in {time.perf_counter() - start:.1f} s")
    columns = ["centroid_x", "centroid_y", "stretch_index", "hull_area", "depth", "width"]

    for team, gk in (("home", HOME_GK), ("away", AWAY_GK)):
        print(f"\n{team}: computing shape metrics for every frame...", flush=True)
        view = normalize_direction(match, gk)  # this team attacks to the right
        start = time.perf_counter()
        shape = shape_series(view, team, gk)
        seconds = time.perf_counter() - start
        print(f"{team}: {len(shape):,} frames in {seconds:.1f} s")

        if team == "home":
            # Check: the Day 4 numbers (first 60 s) must come out unchanged.
            first = shape[(shape["period"] == 1) & (shape["timestamp"] <= 60)]
            print(f"Day 4 check, first 60 s: {len(first)} frames | first frame depth "
                  f"{first['depth'].iloc[0]:.2f}, width {first['width'].iloc[0]:.2f}")
            print(f"  depth avg/min/max {first['depth'].mean():.2f} / {first['depth'].min():.2f} / "
                  f"{first['depth'].max():.2f} | width avg/min/max {first['width'].mean():.2f} / "
                  f"{first['width'].min():.2f} / {first['width'].max():.2f}")

        print("Average per half (phases mixed until Day 17):")
        print(shape.groupby("period")[columns].mean().round(2).to_string())
        print("Lines per half (back line from own goal line, gaps between lines):")
        print(shape.groupby("period")[["line_height", "def_mid_gap", "mid_att_gap"]].mean().round(2).to_string())
        print("Frames with 11 outfield players (substitutions):", int((shape["n_players"] == 11).sum()))
        print("Frames without a hull area:", int(shape["hull_area"].isna().sum()))