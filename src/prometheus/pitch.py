"""The pitch: its size and its markings in meters, seen from the centre spot (0, 0).

Only numbers, so that the engine can measure without loading a drawing library. The pictures
are in drawing.py.
"""

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
HALF_LENGTH = PITCH_LENGTH / 2   # 52.5 -> goal lines at x = -52.5 and +52.5
HALF_WIDTH = PITCH_WIDTH / 2     # 34.0 -> touchlines at y = -34 and +34

# Standard markings
PENALTY_AREA_DEPTH = 16.5
PENALTY_AREA_HALF_WIDTH = 20.16
GOAL_AREA_DEPTH = 5.5
GOAL_AREA_HALF_WIDTH = 9.16
PENALTY_SPOT_DISTANCE = 11.0
CIRCLE_RADIUS = 9.15
GOAL_HALF_WIDTH = 3.66
GOAL_NET_DEPTH = 2.0
