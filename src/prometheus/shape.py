"""Team shape metrics on the common schema (Day 10).

One row per frame for one team, outfield players only (the goalkeeper has
his own metrics in goalkeeper.py). Call it on normalize_direction(match, team),
so the team attacks to the right and the numbers mean the same thing in
both halves and for both teams:

  n_players      visible outfield players in the frame (how many are not in view: team_metrics.py)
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

from prometheus.pitch import HALF_LENGTH

OWN_GOAL_X = -HALF_LENGTH  # own goal line in the team's own view (normalize_direction)
BACK_LINE = 4         # the 4 deepest outfield players form the back line
FRONT_LINE = 2        # the 2 most advanced form the attack; everybody in between is midfield
PIECE = 4096          # frames that are measured in one go: so many fit into the fast part of the memory


def outfield_rows(df, team):
    """Visible rows of one team's outfield players (goalkeeper and ball left out)."""
    return df[(df["team"] == team) & ~df["is_goalkeeper"] & df["is_visible"]]


def by_frame(rows):
    """How the rows are spread over the frames: order, begins, count.

    order:  the rows sorted by frame (in a match they are in that order already)
    begins: where every frame begins in that order, count: how many rows it has
    """
    frames = rows["frame"].to_numpy()
    order = np.argsort(frames, kind="stable")
    begins = np.flatnonzero(np.diff(frames[order], prepend=-1))  # no frame has the number -1
    return order, begins, np.diff(begins, append=len(frames))


def frame_arrays(players):
    """Players as a grid: one column per frame (in frame order), one row per player slot.

    Returns xs, ys with shape (slots, frames), NaN where a frame has fewer players, and the first row of every frame.
    """
    order, begins, count = by_frame(players)
    slots = np.arange(count.max(initial=1))[:, None]
    place = np.where(slots < count, begins + slots, len(order))  # an empty slot points behind the last row: NaN
    xs, ys = (np.append(players[side].to_numpy()[order], np.nan)[place] for side in ("x", "y"))
    return xs, ys, order[begins]


def hull_areas(xs, ys):
    """Area of the convex hull around the players, for every frame at once.

    xs, ys: shape (slots, frames), the players of every frame from the deepest to the most advanced one; empty slots
            (NaN) come last.

    Put a rubber band around the players. How far is it from its lower to its upper side at the place of each player?
    The upper side is as high as the highest line between any two others that passes him there, or as high as he is
    himself. Between two players in a row the band is a trapezoid, and all of them together are the hull.
    """
    top, bottom = ys.copy(), ys.copy()
    with np.errstate(divide="ignore", invalid="ignore"):  # two players side by side: no line, and nobody in between
        for i in range(len(xs) - 2):
            run = xs[i + 1:] - xs[i]
            slope = (ys[i + 1:] - ys[i]) / run
            for between in range(1, len(run)):  # the line from player i to another one, with so many between them
                line, passed = ys[i] + slope[between] * run[:between], slice(i + 1, i + 1 + between)
                top[passed], bottom[passed] = np.fmax(top[passed], line), np.fmin(bottom[passed], line)
    height = top - bottom
    area = np.nansum(np.diff(xs, axis=0) * (height[1:] + height[:-1]) / 2, axis=0)
    return np.where((~np.isnan(xs)).sum(axis=0) < 3, np.nan, area)


def line_metrics(xs):
    """Back line height and the gaps between the three lines, for every frame at once.

    xs: as in hull_areas(). Returns line_height, def_mid_gap, mid_att_gap (NaN when a frame has too few players for
    three lines).
    """
    there = ~np.isnan(xs)
    n = there.sum(axis=0)
    rank = np.arange(len(xs))[:, None]  # 0 = deepest, 1 = next, ...
    back = there & (rank < BACK_LINE)
    front = there & (rank >= n - FRONT_LINE)

    def line_x(line):
        """Average x of the players in one line, per frame."""
        return np.where(line, xs, 0).sum(axis=0) / np.maximum(line.sum(axis=0), 1)

    back_x, mid_x, front_x = line_x(back), line_x(there & ~back & ~front), line_x(front)
    three = np.where(n > BACK_LINE + FRONT_LINE, 1, np.nan)  # with fewer players there is no midfield left
    return three * (back_x - OWN_GOAL_X), three * (mid_x - back_x), three * (front_x - mid_x)


def measure(xs, ys):
    """Every metric of some frames: {name: one value per frame}. xs, ys: from frame_arrays()."""
    order = np.argsort(xs, axis=0)  # the deepest player first; empty slots (NaN) go last
    xs, ys = np.take_along_axis(xs, order, axis=0), np.take_along_axis(ys, order, axis=0)
    n = (~np.isnan(xs)).sum(axis=0)
    xs, ys = xs[:n.max(initial=1)], ys[:n.max(initial=1)]  # without the slots that nobody needs here
    centre_x, centre_y = np.nansum(xs, axis=0) / n, np.nansum(ys, axis=0) / n
    line_height, def_mid_gap, mid_att_gap = line_metrics(xs)
    return {"n_players": n,
            "depth": np.fmax.reduce(xs) - xs[0],
            "width": np.fmax.reduce(ys) - np.fmin.reduce(ys),
            "centroid_x": centre_x,
            "centroid_y": centre_y,
            "stretch_index": np.nansum(np.hypot(xs - centre_x, ys - centre_y), axis=0) / n,
            "hull_area": hull_areas(xs, ys),
            "line_height": line_height, "def_mid_gap": def_mid_gap, "mid_att_gap": mid_att_gap}


def shape_series(df, team):
    """Return a DataFrame indexed by frame with the team's shape metrics."""
    players = outfield_rows(df, team)
    xs, ys, first = frame_arrays(players)
    pieces = [measure(xs[:, begin:begin + PIECE], ys[:, begin:begin + PIECE])
              for begin in range(0, max(len(first), 1), PIECE)]
    out = players[["frame", "period", "timestamp"]].iloc[first].set_index("frame")
    return out.assign(**{name: np.concatenate([piece[name] for piece in pieces]) for name in pieces[0]})
