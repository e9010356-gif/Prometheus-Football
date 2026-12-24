"""Zones of the pitch: words for a place, and heat maps (Day 20).

A coach does not say "17 m from the goal line and 14 m to the left". He says "own third, left half-space".
The pitch is cut into three thirds and five lanes, seen by a team that attacks to the right:

                       own third   middle third   last third
    left wing                                                    outside of the penalty area
    left half-space                                              between penalty area and goal area
    centre                                                       as wide as the goal area
    right half-space
    right wing

The lanes follow lines that are painted on every pitch, only longer: the sides of the goal area and of the
penalty area.

Zones are for words and pictures only. Two players who stand 20 cm apart can be in different zones, and two
others 30 m apart in the same one. So everything that is measured stays in meters.

  zones()        the third and the lane of every row
  zone_shares()  how the rows are spread over the zones, in percent
"""
import numpy as np
import pandas as pd

from prometheus.pitch import GOAL_AREA_HALF_WIDTH, HALF_LENGTH, HALF_WIDTH, PENALTY_AREA_HALF_WIDTH

THIRDS = ["own third", "middle third", "last third"]
LANES = ["right wing", "right half-space", "centre", "left half-space", "left wing"]
THIRD_EDGES = [-HALF_LENGTH, -HALF_LENGTH / 3, HALF_LENGTH / 3, HALF_LENGTH]
LANE_EDGES = [-HALF_WIDTH, -PENALTY_AREA_HALF_WIDTH, -GOAL_AREA_HALF_WIDTH,
              GOAL_AREA_HALF_WIDTH, PENALTY_AREA_HALF_WIDTH, HALF_WIDTH]


def cut(values, edges, names):
    """The name of the strip in which every value lies. Off the pitch: the strip next to it."""
    return pd.cut(values, [-np.inf, *edges[1:-1], np.inf], labels=names)


def zones(rows):
    """The zone of every row, as two columns: third and lane. No position (NaN), no zone.

    rows: a table with x and y in which the team attacks to the right (normalize_direction, turn)
    """
    return pd.DataFrame({"third": cut(rows["x"], THIRD_EDGES, THIRDS), "lane": cut(rows["y"], LANE_EDGES, LANES)})


def zone_shares(rows):
    """How many percent of the rows lie in each zone: one column per third, the left wing on top, like on the pitch."""
    counts = zones(rows).value_counts().unstack("third").reindex(index=LANES[::-1], columns=THIRDS).fillna(0)
    return 100 * counts / counts.to_numpy().sum()
