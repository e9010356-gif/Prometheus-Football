"""All metrics of a match in one table per team (Day 13).

Everything after this (windows, phases, normal profile, change detection)
starts from the same table: one row per frame, one column per metric, each
team in its own view (own goal on the left, attacking to the right). The
table joins shape.py and goalkeeper.py and adds three metrics that need more
than the players of one team:

  line_opp_gap   distance along the pitch from the team's back line up to the
                 centre of the opponents' outfield players, in meters.
                 line_height tells where the back line is on the pitch, and
                 that mostly follows the ball. line_opp_gap tells how far
                 behind the play the line stays: smaller = the line has
                 pushed up, larger = it has dropped off.
  ball_distance  distance from the ball to the team's nearest player (Day 17).
                 While the opponents have the ball this is the pressure on it:
                 smaller = the team is on them. Counting passes and tackles
                 (event_metrics.pressing) gives one number per half; this one
                 is there in every frame and needs no events.
  ball_depth     distance of the ball from the team's own goal line, along the
                 pitch, like gk_depth and line_height (Day 18). It tells where
                 the ball goes after the team has won it.
"""
from prometheus.goalkeeper import goalkeeper_series
from prometheus.possession import nearest_distance
from prometheus.schema import BALL, normalize_direction
from prometheus.shape import OWN_GOAL_X, shape_series

OPPONENT = {"home": "away", "away": "home"}


def match_metrics(match, goalkeepers):
    """Return {"home": table, "away": table} with every metric in every frame.

    goalkeepers: {"home": player_id, "away": player_id}
    """
    tables = {}
    for team, goalkeeper in goalkeepers.items():
        view = normalize_direction(match, goalkeeper)  # this team attacks to the right
        shape = shape_series(view, team, goalkeeper)
        keeper = goalkeeper_series(view, team, goalkeeper)
        # Same frames in both tables, so join() puts them side by side (matched by frame).
        tables[team] = shape.join(keeper.drop(columns=["period", "timestamp"]))
        ball = view[(view["team"] == BALL) & view["is_visible"]].set_index("frame")
        tables[team]["ball_depth"] = ball["x"] - OWN_GOAL_X

    for team, table in tables.items():
        # The opponents' table is in their own view, turned by 180 degrees: their centre
        # at x is at -x for this team. Then measure it from this team's own goal line.
        opponents_centre = -tables[OPPONENT[team]]["centroid_x"] - OWN_GOAL_X
        table["line_opp_gap"] = opponents_centre - table["line_height"]
        table["ball_distance"] = nearest_distance(match, team)  # a frame without the ball stays empty
    return tables
