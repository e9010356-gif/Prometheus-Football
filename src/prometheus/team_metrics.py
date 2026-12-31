"""All metrics of a match in one table per team (Day 13).

Everything after this (windows, phases, normal profile, change detection)
starts from the same table: one row per frame, one column per metric, each
team in its own view (own goal on the left, attacking to the right). The
table joins shape.py and goalkeeper.py and adds three metrics that need more
than the players of one team, and two numbers that tell how much of both teams
is in view:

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
  missing        how many of its outfield players are on the pitch but out of
                 view (Day 24). With more than MISSING of them the other
                 columns are empty: a width without the left winger is wrong.
  opponents_missing  the same number of the other team (Day 37)
"""
from prometheus.confidence import MISSING
from prometheus.goalkeeper import goalkeeper_series
from prometheus.possession import nearest_distance
from prometheus.schema import BALL, OPPONENT, TEAMS, normalize_direction, turn
from prometheus.shape import OWN_GOAL_X, shape_series


def match_metrics(match, direction=None):
    """Return {"home": table, "away": table} with every metric in every frame.

    direction: {team: attack_direction()} if it is known from before. A live match needs that: in the newest
               seconds a goalkeeper can be out of view, and he is the one who tells it.
    """
    clock = match[match["team"] == BALL].set_index("frame")[["period", "timestamp"]]  # a row in every frame
    hidden = match[(match["team"] != BALL) & ~match["is_goalkeeper"] & ~match["is_visible"]]
    tables = {}
    for team in TEAMS:
        view = match[((match["team"] == team) | (match["team"] == BALL)) & match["is_visible"]]  # nobody else is needed
        view = turn(view, direction[team]) if direction else normalize_direction(view, team)  # it attacks to the right
        # join() puts the columns side by side, matched by frame.
        tables[team] = clock.join([series(view, team).drop(columns=list(clock))
                                   for series in (shape_series, goalkeeper_series)])
        tables[team]["ball_depth"] = view[view["team"] == BALL].set_index("frame")["x"] - OWN_GOAL_X
        tables[team]["ball_distance"] = nearest_distance(view, team)  # a frame without the ball stays empty
        missing = hidden[hidden["team"] == team].groupby("frame").size()
        tables[team]["missing"] = missing.reindex(clock.index, fill_value=0)

    for team, table in tables.items():
        # The opponents' table is in their own view, turned by 180 degrees: their centre
        # at x is at -x for this team. Then measure it from this team's own goal line.
        opponents_centre = -tables[OPPONENT[team]]["centroid_x"] - OWN_GOAL_X
        table["line_opp_gap"] = opponents_centre - table["line_height"]

    enough = {team: table["missing"] <= MISSING for team, table in tables.items()}
    for team, table in tables.items():
        table["line_opp_gap"] = table["line_opp_gap"].where(enough[OPPONENT[team]])  # this one needs both teams
        rest = table.columns.difference([*clock, "missing"], sort=False)
        table[rest] = table[rest].astype({"n_players": float}).where(enough[team])  # float: it can be empty (NaN)
        table["opponents_missing"] = tables[OPPONENT[team]]["missing"]
    return tables
