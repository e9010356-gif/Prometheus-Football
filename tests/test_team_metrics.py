"""Every metric of the tiny match has a value that can be worked out by hand."""
import numpy as np
import pandas as pd
import pytest

from prometheus.schema import attack_direction
from prometheus.shape import hull_areas, shape_series
from prometheus.team_metrics import match_metrics

EXPECTED = {
    "home": {
        "n_players": 10,
        "missing": 0,
        "depth": 30.0,           # from -30 to 0
        "width": 30.0,           # from -15 to 15
        "centroid_x": -18.0,     # (4 * -30 + 4 * -15 + 2 * 0) / 10
        "centroid_y": 0.0,
        "hull_area": 750.0,      # rectangle 15 x 30 + trapezoid 15 x (30 + 10) / 2
        "line_height": 22.5,     # from -52.5 to -30
        "def_mid_gap": 15.0,
        "mid_att_gap": 15.0,
        "gk_goal_distance": 2.5,
        "gk_depth": 2.5,         # from -52.5 to -50
        "last_defender_depth": 22.5,
        "gk_gap": 20.0,
        "line_opp_gap": 38.0,    # from -30 to the away centre, (4 * 20 + 4 * 5 + 2 * -10) / 10 = 8
        "ball_distance": 104 ** 0.5,  # from the player at (0, 5) to the ball at (10, 3): 10 across, 2 down
        "ball_depth": 62.5,      # from -52.5 to 10
    },
    "away": {                    # in the away team's own view everything is measured from x = 52.5
        "n_players": 10,
        "missing": 0,
        "depth": 30.0,
        "width": 30.0,
        "centroid_x": -8.0,
        "centroid_y": 0.0,
        "hull_area": 750.0,
        "line_height": 32.5,     # from 52.5 to 20
        "def_mid_gap": 15.0,
        "mid_att_gap": 15.0,
        "gk_goal_distance": 2.5,
        "gk_depth": 2.5,
        "last_defender_depth": 32.5,
        "gk_gap": 30.0,
        "line_opp_gap": 38.0,    # from 20 to the home centre at -18
        "ball_distance": 29 ** 0.5,   # from the player at (5, 5): 5 across, 2 down
        "ball_depth": 42.5,      # from 52.5 to 10
    },
}


@pytest.mark.parametrize("team", ["home", "away"])
@pytest.mark.parametrize("period", [1, 2])
def test_metrics_worked_out_by_hand(tiny_match, team, period):
    table = match_metrics(tiny_match)[team]
    row = table[table["period"] == period].iloc[0]
    for metric, value in EXPECTED[team].items():
        assert row[metric] == pytest.approx(value), metric


def test_stretch_index_is_the_average_distance_to_the_centre(tiny_match):
    table = match_metrics(tiny_match)["home"]
    home = tiny_match[(tiny_match["team"] == "home") & (tiny_match["period"] == 1)].iloc[1:]  # no goalkeeper
    by_hand = [((x + 18) ** 2 + y ** 2) ** 0.5 for x, y in zip(home["x"], home["y"])]
    assert table["stretch_index"].iloc[0] == pytest.approx(sum(by_hand) / 10)


def test_a_push_up_of_the_back_line_shows_one_to_one(tiny_match):
    before = match_metrics(tiny_match)["home"]
    back = tiny_match["player_id"].astype(str).str.startswith("home_back")
    direction = tiny_match["period"].map({1: 1, 2: -1})
    tiny_match.loc[back, "x"] += 5 * direction[back]  # 5 m towards the opponents' goal
    after = match_metrics(tiny_match)["home"]
    assert (after["line_height"] - before["line_height"]).tolist() == pytest.approx([5, 5])
    assert (after["line_opp_gap"] - before["line_opp_gap"]).tolist() == pytest.approx([-5, -5])


def test_when_the_whole_game_moves_only_the_position_changes(tiny_match):
    before = match_metrics(tiny_match)["home"]
    tiny_match.loc[~tiny_match["is_goalkeeper"], "x"] += 4  # both teams, same way
    after = match_metrics(tiny_match)["home"]
    assert (after["line_height"] - before["line_height"]).tolist() == pytest.approx([4, -4])
    assert (after["line_opp_gap"] - before["line_opp_gap"]).tolist() == pytest.approx([0, 0])


def test_estimated_positions_are_not_used(tiny_match):
    # A hidden player may carry a guessed position, but no metric may use it (design rule: fresh data only).
    guess = tiny_match["player_id"] == "home_back_-15"
    tiny_match.loc[guess, ["x", "confidence", "is_visible"]] = [0.0, 0.2, False]
    table = match_metrics(tiny_match)["home"]
    assert table["n_players"].tolist() == [9, 9] and table["missing"].tolist() == [1, 1]
    assert table["last_defender_depth"].tolist() == pytest.approx([22.5, 22.5])


def test_with_two_players_out_of_view_the_team_has_no_shape(tiny_match):
    gone = tiny_match["player_id"].isin(["home_back_-15", "home_mid_5"]) & (tiny_match["period"] == 1)
    tiny_match.loc[gone, "is_visible"] = False
    tables = match_metrics(tiny_match)
    first, second = tables["home"].iloc[0], tables["home"].iloc[1]
    numbers = ["missing", "opponents_missing"]
    assert first[numbers].tolist() == [2, 0] and first.drop(["period", "timestamp", *numbers]).isna().all()
    assert second[numbers].tolist() == [0, 0] and second["width"] == 30
    # The other team is there, so only the metric that needs both teams is empty.
    away = tables["away"].iloc[0]
    assert np.isnan(away["line_opp_gap"]) and away["width"] == 30 and away.drop("line_opp_gap").notna().all()
    assert away[numbers].tolist() == [0, 2]


def test_the_order_of_the_rows_does_not_matter(tiny_match):
    whole, mixed = match_metrics(tiny_match), match_metrics(tiny_match.sample(frac=1, random_state=4))
    for team, table in whole.items():  # only who is called the last defender: here four of them are equally deep
        pd.testing.assert_frame_equal(mixed[team].sort_index().drop(columns="last_defender"),
                                      table.drop(columns="last_defender"))


def test_a_team_that_is_not_in_the_picture_still_has_its_frames(tiny_match):
    gone = (tiny_match["team"] == "away") & ~tiny_match["is_goalkeeper"]
    tiny_match.loc[gone, "is_visible"] = False
    away = match_metrics(tiny_match)["away"]
    assert away.index.tolist() == [1, 2] and away["missing"].tolist() == [10, 10] and away["width"].isna().all()


def test_after_a_red_card_nobody_is_missing(tiny_match):
    nine = tiny_match[tiny_match["player_id"] != "home_front_5"]     # sent off: no row, so he is not on the pitch
    home = match_metrics(nine)["home"]
    assert home["missing"].tolist() == [0, 0] and home["n_players"].tolist() == [9, 9]


def test_the_direction_can_be_known_from_before(tiny_match):
    # In the newest seconds of a live match the goalkeeper can be out of view.
    whole = match_metrics(tiny_match)
    direction = {team: attack_direction(tiny_match, team) for team in ("home", "away")}
    tiny_match.loc[tiny_match["is_goalkeeper"], "is_visible"] = False
    with pytest.raises(ValueError, match="no visible home goalkeeper"):
        match_metrics(tiny_match)
    live = match_metrics(tiny_match, direction)
    for team, table in live.items():
        assert table["gk_depth"].isna().all()
        same = ["width", "line_height", "line_opp_gap", "ball_depth"]
        pd.testing.assert_frame_equal(table[same], whole[team][same])


def test_a_hidden_goalkeeper_leaves_a_gap(tiny_match):
    later = tiny_match[tiny_match["period"] == 1].assign(frame=3, timestamp=0.08)  # one more moment
    later.loc[later["player_id"] == "home_keeper", "is_visible"] = False     # where he is not seen
    match = pd.concat([tiny_match, later], ignore_index=True)
    row = match_metrics(match)["home"].loc[3]
    assert np.isnan(row["gk_depth"]) and np.isnan(row["gk_gap"])  # not filled in
    assert row["last_defender_depth"] == pytest.approx(22.5)      # everything else is still measured


def test_a_ball_out_of_view_has_no_place(tiny_match):
    ball = tiny_match["team"] == "ball"
    tiny_match.loc[ball, ["confidence", "is_visible"]] = [0.2, False]  # a tracker may still guess where it is
    table = match_metrics(tiny_match)["home"]
    assert table[["ball_depth", "ball_distance"]].isna().all(axis=None)
    assert table["line_height"].notna().all()


def test_too_few_players_give_no_answer(tiny_match):
    few = tiny_match[tiny_match["player_id"].isin(["home_keeper", "home_back_-15", "home_back_15"])]
    shape = shape_series(few, "home")
    assert shape["hull_area"].isna().all()    # two points have no area
    assert shape["line_height"].isna().all()  # and make no three lines


def test_players_on_one_line_have_no_area():
    assert hull_areas(np.array([[0.0], [10.0], [20.0]]), np.array([[0.0], [5.0], [10.0]]))[0] == 0


def test_hull_area_when_many_players_are_side_by_side():
    # On a grid of 1 m many of them stand on one line or in the same place. The band around them, checked on paper:
    # a square of 2 x 2 with somebody in the middle, a triangle with two of them on its sides, a line across the pitch,
    # and only two places.
    square, triangle = ([0, 0, 1, 2, 2], [0, 2, 1, 2, 0]), ([0, 1, 2, 2, 2], [0, 0, 0, 3, 1])
    across, together = ([1, 1, 1, 1, 1], [4, 0, 2, 1, 3]), ([5, 5, 5, 6, 6], [1, 1, 1, 0, 0])
    xs, ys = np.array([square, triangle, across, together], dtype=float).transpose(1, 2, 0)
    assert hull_areas(xs, ys).tolist() == [4, 3, 0, 0]


def test_empty_slots_are_no_players():
    xs = np.array([[0, 0], [10, 10], [10, np.nan]])
    assert hull_areas(xs, np.array([[0, 0], [0, 0], [10, np.nan]])).tolist() == pytest.approx([50, np.nan], nan_ok=True)


def test_hull_area_is_the_same_as_scipy():
    from scipy.spatial import ConvexHull
    rng = np.random.default_rng(3)
    xs, ys = np.sort(rng.uniform(-50, 50, (10, 200)), axis=0), rng.uniform(-34, 34, (10, 200))
    scipy_areas = [ConvexHull(np.column_stack(frame)).volume for frame in zip(xs.T, ys.T)]  # 2D: volume = area
    assert np.allclose(hull_areas(xs, ys), scipy_areas)
