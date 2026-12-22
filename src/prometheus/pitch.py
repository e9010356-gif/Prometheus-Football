import math

import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, Rectangle

# Pitch size in meters, origin (0, 0) = centre spot
PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
HALF_LENGTH = PITCH_LENGTH / 2   # 52.5 -> goal lines at x = -52.5 and +52.5
HALF_WIDTH = PITCH_WIDTH / 2     # 34.0 -> touchlines at y = -34 and +34

# Standard markings (meters)
PENALTY_AREA_DEPTH = 16.5
PENALTY_AREA_HALF_WIDTH = 20.16
GOAL_AREA_DEPTH = 5.5
GOAL_AREA_HALF_WIDTH = 9.16
PENALTY_SPOT_DISTANCE = 11.0
CIRCLE_RADIUS = 9.15
GOAL_HALF_WIDTH = 3.66
GOAL_NET_DEPTH = 2.0


def _draw_box(ax, side, depth, half_width, color, lw):
    """Rectangle starting at the goal line of `side` (-1 left, +1 right).
    Positive depth goes into the pitch, negative depth goes behind the goal line."""
    goal_line_x = side * HALF_LENGTH
    other_x = goal_line_x - side * depth
    left_x = min(goal_line_x, other_x)
    ax.add_patch(Rectangle((left_x, -half_width), abs(depth), 2 * half_width,
                           fill=False, edgecolor=color, linewidth=lw))


def draw_pitch(ax=None, line_color="white", pitch_color="#3a7d44"):
    """Draw a 105 x 68 m pitch, origin at the centre spot. Returns the axes."""
    if ax is None:
        _, ax = plt.subplots(figsize=(10.5, 6.8))

    lw = 1.5
    ax.set_facecolor(pitch_color)

    # Outline and halfway line
    ax.add_patch(Rectangle((-HALF_LENGTH, -HALF_WIDTH), PITCH_LENGTH, PITCH_WIDTH,
                           fill=False, edgecolor=line_color, linewidth=lw))
    ax.plot([0, 0], [-HALF_WIDTH, HALF_WIDTH], color=line_color, linewidth=lw)

    # Centre circle and centre spot
    ax.add_patch(Circle((0, 0), CIRCLE_RADIUS, fill=False,
                        edgecolor=line_color, linewidth=lw))
    ax.plot(0, 0, "o", color=line_color, markersize=3)

    # Angle where the penalty arc meets the penalty area line
    arc_angle = math.degrees(math.acos(
        (PENALTY_AREA_DEPTH - PENALTY_SPOT_DISTANCE) / CIRCLE_RADIUS))

    for side in (-1, 1):  # -1 = left goal, +1 = right goal
        _draw_box(ax, side, PENALTY_AREA_DEPTH, PENALTY_AREA_HALF_WIDTH, line_color, lw)
        _draw_box(ax, side, GOAL_AREA_DEPTH, GOAL_AREA_HALF_WIDTH, line_color, lw)
        _draw_box(ax, side, -GOAL_NET_DEPTH, GOAL_HALF_WIDTH, line_color, lw)

        spot_x = side * (HALF_LENGTH - PENALTY_SPOT_DISTANCE)
        ax.plot(spot_x, 0, "o", color=line_color, markersize=3)

        if side == -1:
            theta1, theta2 = -arc_angle, arc_angle
        else:
            theta1, theta2 = 180 - arc_angle, 180 + arc_angle
        ax.add_patch(Arc((spot_x, 0), 2 * CIRCLE_RADIUS, 2 * CIRCLE_RADIUS,
                         theta1=theta1, theta2=theta2,
                         edgecolor=line_color, linewidth=lw))

    margin = 4
    ax.set_xlim(-HALF_LENGTH - margin, HALF_LENGTH + margin)
    ax.set_ylim(-HALF_WIDTH - margin, HALF_WIDTH + margin)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    return ax


def draw_arrow(ax, x1, x2, y, text, color, fontsize=10):
    """Double arrow along the pitch, from x1 to x2 at height y, with its length written above it."""
    ax.annotate("", xy=(x2, y), xytext=(x1, y),
                arrowprops=dict(arrowstyle="<->", color=color, linewidth=2), zorder=6)
    ax.text((x1 + x2) / 2, y + 1.2, text, color=color, ha="center", fontsize=fontsize,
            fontweight="bold", zorder=7)
