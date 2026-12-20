"""Day 9 + Day 10 check: team shape metrics drawn on the pitch.

Three random frames from the whole match. The seed is fixed, so every run,
on every computer, picks the same frames. Home team: convex hull, centroid,
stretch-index circle and the depth/width box, all drawn from the raw
positions; the numbers in the titles come from shape_series(). If the
metric code were wrong, the drawing and the numbers would not match.
The away team is drawn for context (hull dashed, centroid).
In the terminal every home metric is computed a second, independent way.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.patches import Circle, Polygon, Rectangle
from scipy.spatial import ConvexHull

from metrica_adapter import AWAY_GK, AWAY_PATH, HOME_GK, HOME_PATH, load_match
from pitch import draw_pitch
from plot_two_halves import AWAY_COLOR, HOME_COLOR
from schema import BALL, normalize_direction
from shape import outfield_rows, shape_series

SEED = 10      # any number works; the same number gives the same frames
N_FRAMES = 3
FIG_DIR = "figures"


def mmss(seconds):
    """Seconds -> 'mm:ss', e.g. 754.4 -> '12:34' (same as in main.py)."""
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"


def shoelace_area(corners):
    """Area of a polygon from its corners in order (shoelace formula)."""
    x, y = corners[:, 0], corners[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def draw_players(ax, rows, goalkeeper, color):
    """One team in one frame: circles, the goalkeeper as a square, shirt numbers."""
    for _, r in rows.iterrows():
        marker = "s" if r["player_id"] == goalkeeper else "o"
        ax.scatter(r["x"], r["y"], s=130, color=color, marker=marker, edgecolors="black", zorder=4)
        ax.text(r["x"] + 1.2, r["y"] + 1.2, str(r["player_id"]).replace("Player", ""),
                color="white", fontsize=8, zorder=5)


def draw_shape(ax, points, metrics, color, full):
    """Hull and centroid of one team; with full=True also the stretch circle and depth/width box."""
    corners = points[ConvexHull(points).vertices]  # hull corners, in order around the hull
    face = to_rgba(color, 0.25) if full else "none"
    ax.add_patch(Polygon(corners, closed=True, facecolor=face, edgecolor=color, linewidth=2,
                         linestyle="-" if full else "--", zorder=2))
    cx, cy = metrics["centroid_x"], metrics["centroid_y"]
    ax.plot(cx, cy, "X", color=color, markeredgecolor="black", markersize=15 if full else 11, zorder=6)
    if full:
        ax.add_patch(Circle((cx, cy), metrics["stretch_index"], fill=False, edgecolor="white",
                            linestyle=":", linewidth=1.8, zorder=3))
        x, y = points[:, 0], points[:, 1]
        ax.add_patch(Rectangle((x.min(), y.min()), x.max() - x.min(), y.max() - y.min(), fill=False,
                               edgecolor="yellow", linestyle="--", linewidth=1.2, zorder=2))


def check_metrics(points, metrics):
    """Compute the home metrics again, without shape_series, and print both."""
    hull = ConvexHull(points)
    shoelace = shoelace_area(points[hull.vertices])
    centre = points.mean(axis=0)
    distances = np.hypot(points[:, 0] - centre[0], points[:, 1] - centre[1])
    depth = points[:, 0].max() - points[:, 0].min()
    width = points[:, 1].max() - points[:, 1].min()

    print(f"  hull area     : shape_series {metrics['hull_area']:.2f} | shoelace on the "
          f"{len(hull.vertices)} corners {shoelace:.2f} m2 (perimeter, ConvexHull.area: {hull.area:.2f} m)")
    print(f"  centroid      : shape_series ({metrics['centroid_x']:.2f}, {metrics['centroid_y']:.2f}) | "
          f"mean of the points ({centre[0]:.2f}, {centre[1]:.2f})")
    print(f"  stretch index : shape_series {metrics['stretch_index']:.2f} | direct {distances.mean():.2f} m "
          f"({int((distances < metrics['stretch_index']).sum())} of {len(points)} players inside the circle)")
    print(f"  depth x width : shape_series {metrics['depth']:.2f} x {metrics['width']:.2f} | "
          f"{depth:.2f} x {width:.2f} m")

    mine = [shoelace, centre[0], centre[1], distances.mean(), depth, width]
    theirs = [metrics[c] for c in ("hull_area", "centroid_x", "centroid_y", "stretch_index", "depth", "width")]
    print("  all equal:", bool(np.allclose(mine, theirs)))


if __name__ == "__main__":
    match = load_match(HOME_PATH, AWAY_PATH)
    view = normalize_direction(match, HOME_GK)  # home attacks to the right; both teams drawn in this view
    home_shape = shape_series(view, "home", HOME_GK)
    away_shape = shape_series(view, "away", AWAY_GK)

    rng = np.random.default_rng(SEED)
    frames = np.sort(rng.choice(home_shape.index.to_numpy(), size=N_FRAMES, replace=False))
    print("Random frames:", frames.tolist())

    fig, axes = plt.subplots(1, N_FRAMES, figsize=(19, 5.6), layout="constrained")
    for ax, frame in zip(axes, frames):
        rows = view[view["frame"] == frame]
        h = home_shape.loc[frame]
        period, t = int(h["period"]), h["timestamp"]
        print(f"\nFrame {frame} (period {period}, {mmss(t)}), home team:")

        draw_pitch(ax)
        draw_players(ax, rows[rows["team"] == "home"], HOME_GK, HOME_COLOR)
        draw_players(ax, rows[rows["team"] == "away"], AWAY_GK, AWAY_COLOR)
        ball = rows[(rows["team"] == BALL) & rows["is_visible"]]
        if not ball.empty:
            ax.scatter(ball["x"], ball["y"], s=60, color="white", edgecolors="black", zorder=7)

        home_points = outfield_rows(rows, "home", HOME_GK)[["x", "y"]].to_numpy()
        away_points = outfield_rows(rows, "away", AWAY_GK)[["x", "y"]].to_numpy()
        draw_shape(ax, home_points, h, HOME_COLOR, full=True)
        draw_shape(ax, away_points, away_shape.loc[frame], AWAY_COLOR, full=False)
        check_metrics(home_points, h)

        ax.set_title(f"Period {period}, {mmss(t)} (frame {frame}), ball {'visible' if len(ball) else 'missing'}\n"
                     f"home: hull {h['hull_area']:.0f} m², stretch {h['stretch_index']:.1f} m, "
                     f"centroid ({h['centroid_x']:.1f}, {h['centroid_y']:.1f}), "
                     f"{h['depth']:.1f} x {h['width']:.1f} m", fontsize=10)

    fig.suptitle(f"Home team shape in {N_FRAMES} random frames (seed {SEED}), home attacks to the right\n"
                 "red area = convex hull, X = centroid, dotted circle = stretch index, "
                 "yellow box = depth x width; away hull dashed blue", fontsize=13)
    os.makedirs(FIG_DIR, exist_ok=True)
    out_path = os.path.join(FIG_DIR, "day10_shape_check.png")
    fig.savefig(out_path, dpi=110)
    print("\nSaved:", out_path)
    plt.show()