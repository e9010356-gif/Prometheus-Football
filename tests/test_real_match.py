"""The real match (Metrica Sample_Game_1). Skipped when the files are not in data/raw.

The numbers were checked one by one on the days they were first computed. If
one of them changes, the code has changed its answer.
"""
import numpy as np
import pandas as pd
import pytest

from prometheus.change_list import all_changes
from prometheus.changes import (PLAYER_PRICE, metric_changes, metric_series, player_moves, since_last_change,
                                team_changes)
from prometheus.deviation import WHERE, by_kind, deviation, farthest, runs_outside, typical, whole_halves
from prometheus.display import mmss, reason
from prometheus.event_metrics import half_totals, pressing, score_timeline
from prometheus.lasting import count_points, episodes, reasons_for
from prometheus.match_context import context_events, score_state
from prometheus.metrica_adapter import AWAY_PATH, HOME_PATH, load_tracking
from prometheus.normal_profile import (LIMIT, METRICS, MINUTE_NOISE, RANGE, compare, learn, load_normals,
                                       minute_noise, normal_over_time, places_apart, save_normals, usual_distance)
from prometheus.phases import balls_won, play_state
from prometheus.places import FROM_CENTRE, average_places, find_places, places_moved, player_places
from prometheus.possession import team_in_possession
from prometheus.schema import BALL, attack_direction, turn, validate, validate_events
from prometheus.shuffle import shuffled
from prometheus.time_windows import (MIN_COVERAGE, PHASE_COVERAGE, WINDOWS, LiveWindow, between, frames_in, noise_floor,
                                     window_means, window_seconds)
from prometheus.zones import zone_shares


def first_minute(table):
    return table[(table["period"] == 1) & (table["timestamp"] <= 60)]


def test_the_whole_match_is_loaded(real_match):
    assert validate(real_match)
    assert len(real_match) == 3_335_144
    assert (real_match["team"] != BALL).sum() == 3_190_138  # every player position in the two files


def test_team_shape_in_the_first_minute(real_tables):
    shape = first_minute(real_tables["home"])
    assert len(shape) == 1500
    assert shape["depth"].iloc[0] == pytest.approx(25.53, abs=0.005)
    assert shape["width"].iloc[0] == pytest.approx(34.96, abs=0.005)
    assert shape["depth"].agg(["mean", "min", "max"]).tolist() == pytest.approx([30.86, 18.79, 53.57], abs=0.005)
    assert shape["width"].agg(["mean", "min", "max"]).tolist() == pytest.approx([33.57, 24.51, 39.19], abs=0.005)


def test_back_line_per_half(real_tables):
    columns = ["line_height", "line_opp_gap"]
    home = real_tables["home"].groupby("period")[columns].mean()
    away = real_tables["away"].groupby("period")[columns].mean()
    assert home.to_numpy().ravel().tolist() == pytest.approx([41.88, 18.06, 35.58, 17.13], abs=0.006)
    assert away.to_numpy().ravel().tolist() == pytest.approx([34.72, 17.27, 40.87, 17.45], abs=0.006)


@pytest.mark.parametrize("team, goalkeeper, path", [("home", "Player11", HOME_PATH), ("away", "Player25", AWAY_PATH)])
def test_goalkeeper_metrics_match_the_first_version_in_every_frame(real_tables, team, goalkeeper, path):
    # first_days/metrics.py measures the same things in another way (wide table, one half at a time). It does not
    # know that some positions were only filled in, so it also has a value where the engine gives no answer.
    from metrics import get_outfield_players, goalkeeper_distance, last_defender_gap, own_goal_x
    wide, halves = load_tracking(path), []
    for period in (1, 2):
        half = wide[wide["Period"] == period]
        goal_x = own_goal_x(wide, goalkeeper, period)
        old = last_defender_gap(half, goalkeeper, get_outfield_players(wide, goalkeeper), goal_x)
        old["gk_goal_distance"] = goalkeeper_distance(half, goalkeeper, goal_x)
        halves.append(old.set_index(half["Frame"].to_numpy()))
    old = pd.concat(halves).rename(columns={"line_depth": "last_defender_depth", "gap": "gk_gap"})
    new = real_tables[team]
    columns = ["gk_goal_distance", "gk_depth", "last_defender_depth", "gk_gap"]
    whole = (new["missing"] == 0).to_numpy()
    measured = new.loc[whole, columns].notna()
    assert whole.mean() > 0.9 and measured.mean().min() > 0.92
    both = [table[whole][columns].where(measured, 0) for table in (new, old)]
    assert np.allclose(*both, rtol=0, atol=1e-9)
    assert (new["last_defender"] == old["last_defender"])[whole].all()


@pytest.mark.parametrize("minutes", WINDOWS)
def test_a_live_match_gives_the_same_averages(real_tables, minutes):
    home = real_tables["home"]
    live = []
    for _, half in home.groupby("period"):
        window = LiveWindow(minutes, round(MIN_COVERAGE * frames_in(home, minutes)))
        live += [window.add(t, value) for t, value in zip(half["timestamp"], half["line_height"])]
    recorded = window_means(home, ["line_height"], minutes)["line_height"]
    assert np.allclose(live, recorded, rtol=0, atol=1e-9, equal_nan=True)


def test_noise_floor_of_the_back_line(real_tables):
    floor = noise_floor(real_tables["home"], ["line_height", "line_opp_gap"], 5)
    assert floor.tolist() == pytest.approx([15.6, 2.2], abs=0.05)


def tracked(match, frames, players):
    """Where the tracking data has each player at the given frame."""
    rows = match[match["frame"].isin(frames)].set_index(["frame", "player_id"])[["x", "y"]]
    return rows.reindex(pd.MultiIndex.from_arrays([frames, players])).to_numpy()


def test_every_event_starts_where_the_tracking_data_has_the_player(real_match, real_events):
    # Frames, halves, names, meters and directions must all be right for this. Event positions
    # are written in hundredths of the pitch: at most 0.63 m of rounding, and nothing more.
    assert validate_events(real_events)
    assert len(real_events) == 1745
    placed = real_events[real_events["start_x"].notna()]
    assert len(placed) == 1664
    away = placed[["start_x", "start_y"]] - tracked(real_match, placed["frame"], placed["player_id"])
    assert np.hypot(away["start_x"], away["start_y"]).max() < 0.63


def test_every_ball_that_reaches_a_teammate_ends_at_that_teammate(real_match, real_events):
    reached = real_events[real_events["receiver_id"].notna()]
    assert len(reached) == 799
    away = reached[["end_x", "end_y"]] - tracked(real_match, reached["end_frame"], reached["receiver_id"])
    assert np.hypot(away["end_x"], away["end_y"]).max() < 0.63


def test_after_every_goal_the_other_team_kicks_off(real_events):
    goals = score_timeline(real_events)
    assert list(zip(goals["home"], goals["away"])) == [(1, 0), (1, 1), (2, 1), (3, 1)]
    restarts = real_events[real_events["type"] == "restart"]
    for goal in goals.itertuples():
        following = restarts[restarts["frame"] > goal.frame].iloc[0]
        assert following["outcome"] == "kick_off"
        assert following["team"] != goal.team


def test_all_shots_are_taken_in_the_opponents_half(real_match, real_events):
    view = turn(real_events, attack_direction(real_match, "home"))
    shots = view[view["type"] == "shot"]
    assert (shots.loc[shots["team"] == "home", "start_x"] > 0).all()
    assert (shots.loc[shots["team"] == "away", "start_x"] < 0).all()


def test_passes_shots_and_goals_per_half(real_events):
    totals = half_totals(real_events)
    columns = ["passes", "passes_complete", "shots", "shots_on_target", "goals"]
    assert totals.loc[("home", 1), columns].tolist() == [227, 167, 11, 4, 1]
    assert totals.loc[("home", 2), columns].tolist() == [290, 243, 7, 3, 2]
    assert totals.loc[("away", 1), columns].tolist() == [217, 164, 2, 1, 0]
    assert totals.loc[("away", 2), columns].tolist() == [227, 176, 4, 2, 1]


def test_the_passing_team_has_the_ball(real_possession, real_events):
    # The events say whose ball it is, the rule only sees positions.
    passes = real_events[real_events["type"] == "pass"]
    assert (real_possession.loc[passes["frame"]].to_numpy() == passes["team"].to_numpy()).sum() == 933      # of 961
    arrived = passes[passes["outcome"] == "complete"]
    at_the_end = real_possession.loc[arrived["end_frame"]].to_numpy()
    assert (at_the_end == arrived["team"].to_numpy()).sum() == 748                                          # of 750


def test_possession_per_half(real_match, real_possession):
    period = real_match[real_match["team"] == BALL].set_index("frame")["period"]
    share = 100 * (real_possession.dropna() == "home").groupby(period).mean()
    assert share.tolist() == pytest.approx([48.3, 57.8], abs=0.05)


@pytest.mark.parametrize("seconds", [20, 47.4, 90])
def test_a_live_match_knows_who_has_the_ball_a_moment_later(real_match, real_possession, seconds):
    so_far = real_match[(real_match["period"] == 1) & (real_match["timestamp"] <= seconds)]
    live = team_in_possession(so_far).iloc[:-5]  # the last 0.2 s can still change
    pd.testing.assert_series_equal(live, real_possession.loc[live.index])


def test_how_much_of_the_match_is_played(real_tables, real_state):
    minutes = real_state.groupby(real_tables["home"]["period"]).value_counts().unstack() / 1500
    minutes = minutes[["open play", "set piece", "stopped"]]
    assert minutes.loc[1].tolist() == pytest.approx([23.72, 0.88, 22.91], abs=0.01)
    assert minutes.loc[2].tolist() == pytest.approx([27.88, 0.46, 20.82], abs=0.01)


def test_the_game_is_stopped_before_every_restart_and_on_after_it(real_state, real_events):
    # The labels only see positions; the event data wrote down every throw-in, free kick, corner and kick-off.
    restarts = real_events[real_events["type"] == "restart"].drop_duplicates("frame")["frame"].iloc[1:]
    assert len(restarts) == 76
    assert (real_state.loc[restarts - 25] == "stopped").sum() == 75  # one throw-in is taken after less than a second
    assert (real_state.loc[restarts + 12] != "stopped").sum() == 74  # two kicks themselves are not in view


def test_every_corner_is_a_set_piece(real_state, real_events):
    restarts = real_events[real_events["type"] == "restart"]
    for kind, share in (("corner", 1.0), ("throw_in", 0.0), ("kick_off", 0.0)):
        frames = restarts.loc[restarts["outcome"] == kind, "frame"]
        assert np.mean(["set piece" in set(real_state.loc[f:f + 100]) for f in frames]) == share, kind
    begins = (real_state == "set piece") & (real_state.shift() != "set piece")
    assert begins.sum() == 14  # 11 corners and 3 free kicks near a goal


def test_a_foul_with_the_ball_in_view_stops_the_game(real_state):
    foul, free_kick = 38478, 42476  # 25:39 and 28:19 of the first half: the ball lies there all the time
    assert set(real_state.loc[foul:free_kick - 1]) == {"stopped"}
    assert set(real_state.loc[free_kick:free_kick + 250]) == {"open play"}


def test_each_team_with_and_without_the_ball(real_phases):
    columns = ["line_height", "width", "ball_distance"]
    found = {(team, phase): table[columns].mean().tolist() for team, split in real_phases.items()
             for phase, table in split.items()}
    assert found["home", "with"] == pytest.approx([38.96, 46.73, 2.22], abs=0.01)
    assert found["home", "without"] == pytest.approx([32.50, 36.55, 6.04], abs=0.01)
    assert found["away", "with"] == pytest.approx([43.23, 49.40, 2.12], abs=0.01)
    assert found["away", "without"] == pytest.approx([37.21, 38.70, 5.73], abs=0.01)


def test_the_width_without_the_ball_is_calmer_than_the_mixture(real_tables, real_phases):
    for team, mixed, alone in (("home", 7.7, 5.3), ("away", 9.2, 4.8)):
        without = real_phases[team]["without"]
        assert noise_floor(real_tables[team], ["width"], 5)["width"] == pytest.approx(mixed, abs=0.05)
        assert noise_floor(without, ["width"], 5, PHASE_COVERAGE)["width"] == pytest.approx(alone, abs=0.05)


def test_a_live_match_gives_the_same_averages_without_the_ball(real_phases):
    table = real_phases["away"]["without"]
    live = []
    for _, half in table.groupby("period"):
        window = LiveWindow(5, round(PHASE_COVERAGE * frames_in(table, 5)))
        live += [window.add(t, value) for t, value in zip(half["timestamp"], half["ball_distance"])]
    recorded = window_means(table, ["ball_distance"], 5, PHASE_COVERAGE)["ball_distance"]
    assert np.allclose(live, recorded, rtol=0, atol=1e-9, equal_nan=True)


def test_the_events_also_have_the_team_winning_the_ball(real_match, real_possession, real_state, real_events):
    won = balls_won(real_match, real_possession, real_state)
    assert won.groupby(["team", "period"]).size().tolist() == [28, 25, 29, 25]  # away, away, home, home
    recoveries = real_events[real_events["type"] == "recovery"]
    agree = [((recoveries["team"] == ball.team)
              & recoveries["frame"].between(ball.frame - 75, ball.frame + 25)).any() for ball in won.itertuples()]
    assert sum(agree) == 106  # of 107


def test_pressing_per_half(real_match, real_tables, real_possession, real_events):
    expected = {"home": ([150, 149], [15, 13]), "away": ([151, 219], [27, 26])}
    for team, (passes, actions) in expected.items():
        view = turn(real_events, attack_direction(real_match, team))
        result = pressing(view, real_tables[team], real_possession, team)
        assert (result["passes_allowed"].tolist(), result["defensive_actions"].tolist()) == (passes, actions)


def test_a_ball_on_the_ground_after_a_foul_belongs_to_nobody(real_possession):
    foul, free_kick = 38478, 42476  # away players stand next to it for 38 s, but nobody touches it
    assert (real_possession.loc[foul:free_kick - 1] == "away").sum() == 0


@pytest.mark.parametrize("seconds", [100, 520, 1700])
def test_a_live_match_gives_the_same_labels_eight_seconds_later(real_match, real_state, seconds):
    so_far = real_match[(real_match["period"] == 1) & (real_match["timestamp"] <= seconds)]
    live = play_state(so_far).iloc[:-200]
    pd.testing.assert_series_equal(live, real_state.loc[live.index])


def test_what_happens_around_the_match(real_context):
    found = [(event.period, mmss(event.timestamp), f"{event.home}-{event.away}", event.what)
             for event in real_context.itertuples()]
    assert found == [
        (1, "01:31", "1-0", "goal, home (Player9)"),
        (1, "28:19", "1-0", "end of a long stoppage (02:41)"),
        (1, "31:08", "1-0", "substitution, home (Player12 for Player1)"),
        (1, "32:48", "1-0", "yellow card, home (Player5)"),
        (2, "00:00", "1-0", "half-time"),
        (2, "10:48", "1-1", "goal, away (own goal by Player5)"),
        (2, "12:29", "2-1", "goal, home (Player10)"),
        (2, "18:30", "3-1", "goal, home (Player9)"),
        (2, "23:33", "3-1", "substitution, away (Player26 for Player24)"),
        (2, "23:44", "3-1", "substitution, away (Player27 for Player22)"),
        (2, "26:23", "3-1", "substitution, home (Player13 for Player6)"),
        (2, "28:01", "3-1", "end of a long stoppage (02:12)"),
        (2, "32:04", "3-1", "substitution, away (Player28 for Player19)"),
        (2, "33:24", "3-1", "substitution, home (Player14 for Player10)"),
        (2, "36:27", "3-1", "yellow card, away (Player26)"),
        (2, "38:13", "3-1", "yellow card, home (Player14)"),
        (2, "43:59", "3-1", "yellow card, away (Player15)"),
    ]


def test_players_change_at_the_halfway_line_while_the_game_is_stopped(real_match, real_context, real_state):
    # The list only looks at names that end and begin. If it is right, both players stand at the right place then.
    changes = real_context[real_context["kind"] == "substitution"]
    assert set(real_state[changes["frame"]]) == {"stopped"}
    for name in ("player_id", "replaced_id"):
        place = tracked(real_match, changes["frame"], changes[name])
        assert np.abs(place[:, 0]).max() < 1                # on the halfway line ...
        assert np.abs(np.abs(place[:, 1]) - 34).max() < 2.5  # ... at the touchline


def test_cards_are_shown_while_the_game_is_stopped(real_context, real_state):
    cards = real_context[real_context["kind"] == "yellow_card"]
    assert len(cards) == 4 and set(real_state[cards["frame"]]) == {"stopped"}


def test_the_positions_know_about_the_goals_too(real_match, real_events, real_context):
    # After a goal the ball lies on the centre spot, everybody is in his own half, and the other team kicks off.
    kick_offs = real_events.loc[real_events["outcome"] == "kick_off", "frame"]
    direction = attack_direction(real_match, "home")
    for goal in real_context[real_context["kind"] == "goal"].itertuples():
        rows = real_match[real_match["frame"] == kick_offs[kick_offs > goal.frame].min()]
        ball, players = rows[rows["team"] == BALL].iloc[0], rows[rows["team"] != BALL]
        assert np.hypot(ball["x"], ball["y"]) < 1
        assert (players["x"] * direction[goal.period] * np.where(players["team"] == "home", 1, -1)).max() < 1
        nearest = np.hypot(players["x"] - ball["x"], players["y"] - ball["y"]).idxmin()
        assert players["team"][nearest] != goal.team


def test_how_long_the_home_team_is_ahead(real_events, real_tables):
    score = score_state(real_events, real_tables["home"])
    minutes = score.groupby(["home", "away", "home_state", "away_state"]).size() / 1500
    assert minutes.to_dict() == pytest.approx({
        (0, 0, "level", "level"): 1.53, (1, 0, "ahead", "behind"): 56.79, (1, 1, "level", "level"): 1.69,
        (2, 1, "ahead", "behind"): 6.02, (3, 1, "ahead", "behind"): 30.65}, abs=0.006)


@pytest.mark.parametrize("now", [42700, 90010, 106600, 113500])
def test_a_live_match_gives_the_same_list(real_match, real_events, real_context, now):
    # A change of players is sure one frame later, the end of a long stoppage eight seconds later.
    so_far = real_match[real_match["frame"] <= now]
    live = context_events(so_far, real_events[real_events["frame"] <= now], play_state(so_far))
    sure = real_context["frame"] < np.where(real_context["kind"] == "long_stoppage", now - 200, now)
    assert live["what"].tolist() == real_context.loc[sure, "what"].tolist()
    assert live["frame"].tolist() == real_context.loc[sure, "frame"].tolist()


def test_the_away_team_closes_down_less_after_the_last_goal(real_phases, real_context):
    last_goal = real_context.loc[real_context["kind"] == "goal", "frame"].iloc[-1]
    for team, expected in (("away", [5.10, 5.26, 6.61]), ("home", [6.11, 6.15, 5.86])):
        table = real_phases[team]["without"]
        part = np.where(table["period"] == 1, 0, np.where(table.index < last_goal, 1, 2))
        assert table["ball_distance"].groupby(part).mean().tolist() == pytest.approx(expected, abs=0.006)


def shirts(average):
    """The numbers of the players who stand on the places, from the deepest to the highest."""
    return [int(name.replace("Player", "")) for name in average["player_id"]]


def test_the_ten_places_of_each_team_and_who_stands_there(real_looks):
    moved, names = {}, {}
    for key, rows in real_looks.items():
        average = average_places(find_places(rows, rows["period"]), ["period"])
        moved[key], names[key] = places_moved(average, 1, 2).mean(), [shirts(average.loc[period]) for period in (1, 2)]
    assert moved == pytest.approx({("home", "with"): 1.65, ("home", "without"): 1.48,
                                   ("away", "with"): 2.77, ("away", "without"): 3.78}, abs=0.006)
    assert names["home", "without"] == [[3, 2, 4, 1, 7, 6, 5, 8, 10, 9], [3, 2, 4, 7, 12, 6, 5, 8, 9, 9]]
    assert names["away", "without"] == [[15, 16, 17, 18, 20, 22, 21, 19, 23, 24],
                                        [15, 16, 20, 17, 21, 27, 18, 18, 23, 23]]


def test_the_away_team_changes_places_although_nobody_comes_on(real_looks, real_context):
    rows = real_looks["away", "without"]
    first_change = real_context.loc[(real_context["kind"] == "substitution") & (real_context["team"] == "away")].iloc[0]
    assert (first_change["period"], mmss(first_change["timestamp"])) == (2, "23:33")
    part = np.select([(rows["period"] == 1) & (rows["timestamp"] <= 40 * 60 + 3),    # the ball goes out
                      (rows["period"] == 1) & (rows["timestamp"] >= 40 * 60 + 31),   # the goal kick
                      (rows["period"] == 2) & (rows["timestamp"] <= first_change["timestamp"])],
                     ["before", "short", "after"], "")
    average = average_places(find_places(rows[part != ""], part[part != ""]).assign(part=part[part != ""]), ["part"])
    assert shirts(average.loc["before"]) == [16, 15, 17, 18, 20, 22, 21, 19, 23, 24]
    assert shirts(average.loc["short"]) == [16, 15, 22, 17, 20, 18, 21, 19, 24, 23]
    assert shirts(average.loc["after"]) == [16, 15, 20, 17, 21, 22, 18, 19, 24, 23]
    assert places_moved(average, "before", "short").mean() == pytest.approx(5.4, abs=0.05)
    assert places_moved(average, "before", "after").mean() == pytest.approx(4.2, abs=0.05)
    # The simple average of his name puts player 17 where he hardly ever stands in this half.
    he = rows[(rows["period"] == 1) & (rows["player_id"] == "Player17")][["ahead", "left"]]
    assert (np.hypot(*(he - he.mean()).to_numpy().T) < 5).mean() == pytest.approx(0.19, abs=0.005)


def test_a_substitute_does_not_always_take_the_old_place(real_looks, real_context):
    changes, found = real_context[real_context["kind"] == "substitution"], {}
    for change in changes.itertuples():
        # Ten minutes to each side, or until the same team changes again (more than a minute apart).
        others = changes.loc[changes["team"] == change.team, "frame"]
        begin = max([change.frame - 15_000, *others[others < change.frame - 1500]])
        end = min([change.frame + 15_000, *others[others > change.frame + 1500]])
        rows = real_looks[change.team, "without"]
        near = rows[(rows["period"] == change.period) & rows["frame"].between(begin + 1, end - 1)]
        side = np.where(near["frame"] < change.frame, "before", "after")
        stands = find_places(near, side).assign(side=side)
        own, average = player_places(stands, ["side"]), average_places(stands, ["side"])
        old, new = own["before", change.replaced_id], own["after", change.player_id]
        way = average.loc[("after", new), ["ahead", "left"]] - average.loc[("before", old), ["ahead", "left"]]
        found[change.player_id] = round(np.hypot(*way)), average.loc[("after", old), "player_id"]
    # How far the substitute plays from the old place (m), and who stands there now.
    assert found == {"Player12": (25, "Player7"), "Player13": (16, "Player12"), "Player14": (6, "Player14"),
                     "Player26": (3, "Player26"), "Player27": (4, "Player27"), "Player28": (4, "Player28")}


def test_the_position_of_a_player_next_to_the_pitch_is_filled_in(real_match, real_state):
    # After both long stoppages the game goes on while a home player stands outside of the touchline. Nobody measured
    # him there: he slides along a straight line at constant speed. For a while the team has nine outfield players.
    for player, first, seconds in (("Player1", 42476, 160), ("Player10", 113325, 30)):
        he = real_match[real_match["player_id"] == player].set_index("frame").loc[first:first + 25 * seconds]
        assert he["y"].abs().mean() > 34 - 0.3 and he["y"].abs().iloc[0] > 34.5
        speed = 25 * he[["x", "y"]].diff().iloc[1:]
        assert np.hypot(speed["x"], speed["y"]).max() < 0.3
        assert (real_state.loc[he.index] == "open play").sum() > 25 * 30


def test_where_the_ball_is_while_a_team_has_it(real_match, real_phases):
    middle = {}
    for team, split in real_phases.items():
        view = turn(real_match[real_match["team"] == BALL], attack_direction(real_match, team))
        shares = zone_shares(view.set_index("frame").loc[split["with"]["ball_depth"].dropna().index])
        assert shares.to_numpy().sum() == pytest.approx(100)
        middle[team] = shares["middle third"].round().tolist()
    assert middle == {"home": [9, 7, 11, 9, 14], "away": [12, 10, 14, 9, 11]}  # from the left wing to the right wing


def test_what_is_normal_for_each_team(real_normals):
    # The first 15 minutes of each half; the second half is mixed with the whole first one.
    normals, remembered = real_normals
    columns = ["width", "line_height", "ball_distance"]
    found = {(team, period): [normal.seconds, *normal.average[columns]]
             for (team, phase, period), normal in normals.items() if phase == "without"}
    assert found["home", 1] == pytest.approx([284.80, 35.38, 35.04, 5.73], abs=0.006)
    assert found["home", 2] == pytest.approx([469.72, 36.27, 31.76, 6.00], abs=0.006)
    assert found["away", 1] == pytest.approx([156.20, 36.90, 40.71, 5.18], abs=0.006)
    assert found["away", 2] == pytest.approx([478.72, 38.62, 35.76, 5.17], abs=0.006)
    # Player 1 is the right back of the home team until he is hurt. After half-time it is player 7, at once.
    assert shirts(normals["home", "without", 1].places) == [2, 3, 4, 1, 7, 6, 5, 8, 9, 10]
    assert shirts(normals["home", "without", 2].places) == [2, 3, 4, 7, 12, 6, 5, 8, 9, 10]
    assert [round(remembered["away", phase, 1].seconds) for phase in ("with", "without")] == [748, 670]


def test_most_averages_are_within_the_normal_range(real_phases):
    # With the range of two usual distances it should be 95% if nothing ever changed. Without the seconds of play
    # behind each average, or with the noise of the first 15 minutes, it is far less (checks/plot_normal.py).
    inside = {}
    for minutes in (1, 5, 10):
        values = []
        for split in real_phases.values():
            for phase, table in split.items():
                normal, seconds = normal_over_time(table, minutes), window_seconds(table, minutes)
                away = window_means(table, METRICS, minutes, PHASE_COVERAGE) - normal[METRICS]
                values.append((away / usual_distance(phase, seconds, normal["seconds"])).to_numpy().ravel())
        values = np.concatenate(values)
        inside[minutes] = (np.abs(values[~np.isnan(values)]) <= RANGE).mean()
    assert inside == pytest.approx({1: 0.954, 5: 0.949, 10: 0.954}, abs=0.002)


def test_this_match_is_calmer_than_the_table_of_seven_matches(real_phases):
    # In the Bundesliga the attacks differ more from each other. The largest difference is in the hull area.
    for phase, used in MINUTE_NOISE.items():
        halves = [half for split in real_phases.values() for _, half in split[phase].groupby("period")]
        typical = np.exp(np.log(pd.DataFrame([minute_noise(half) for half in halves])).mean())
        assert (typical / pd.Series(used)).between(0.67, 1.17).all()


def test_the_second_half_can_begin_with_the_file_of_the_first_one(tmp_path, real_phases, real_normals):
    path = tmp_path / "match.json"
    save_normals(path, "Sample_Game_1", {key: normal for key, normal in real_normals[1].items() if key[2] == 1})
    _, saved = load_normals(path)
    assert len(saved) == 4
    for (team, phase, _), first in saved.items():
        table = real_phases[team][phase]
        second = table[table["period"] == 2]
        whole, alone = normal_over_time(table, 5).loc[second.index], normal_over_time(second, 5, before=first)
        assert np.allclose(alone, whole, rtol=0, atol=0.001, equal_nan=True)
        # At the end of the learning time it is the same as match_normals() says.
        normal = real_normals[0][team, phase, 2]
        assert alone.iloc[-1].to_dict() == pytest.approx({**normal.average, "seconds": normal.seconds}, abs=0.001)


def test_a_live_match_has_the_same_normal(real_phases):
    table = real_phases["away"]["without"]
    everything = normal_over_time(table, 5)
    for frame in (20_000, 72_000, 100_000):
        pd.testing.assert_frame_equal(normal_over_time(table.loc[:frame], 5), everything.loc[:frame])


def test_the_places_leave_the_normal_when_the_away_team_changes(real_looks, real_normals):
    # In minutes 40 to 45 of the first half (test above: 40:03). No other five minutes with that much play are so far.
    for phase, expected in (("without", 5.7), ("with", 6.1)):
        rows, normal = real_looks["away", phase], real_normals[0]["away", phase, 1].places
        away = {}
        for begin in range(15, 45, 5):
            minute = rows["timestamp"] / 60
            part = rows[(rows["period"] == 1) & (minute > begin) & (minute <= begin + 5)]
            if part["frame"].nunique() >= 60:
                way = average_places(find_places(part, known=normal))[FROM_CENTRE] - normal[FROM_CENTRE]
                away[begin] = np.hypot(way["ahead"], way["left"]).mean()
        assert max(away, key=away.get) == 40 and away[40] == pytest.approx(expected, abs=0.05)
        assert max(value for begin, value in away.items() if begin != 40) < 0.7 * expected


def test_how_far_each_team_is_from_its_normal(real_scores):
    found = {}
    for (team, phase), scores in real_scores.items():
        for period, half in scores.dropna(subset=["score"]).groupby("period"):
            most = half.loc[half["score"].idxmax()]
            found[team, phase, period] = ((half["score"] > 1).sum(), len(half), round(most["score"], 1),
                                          mmss(most["timestamp"]), most["what"])
    assert found == {
        ("home", "with", 1): (2, 21, 1.1, "38:00", "line_height"),
        ("home", "with", 2): (0, 44, 0.8, "23:00", "line_opp_gap"),
        ("home", "without", 1): (0, 22, 0.9, "47:00", "hull_area"),
        ("home", "without", 2): (7, 44, 1.3, "40:00", "mid_att_gap"),
        ("away", "with", 1): (1, 22, 1.1, "44:00", "places"),
        ("away", "with", 2): (1, 44, 1.1, "40:00", "def_mid_gap"),
        ("away", "without", 1): (7, 27, 1.1, "47:00", "places"),
        ("away", "without", 2): (5, 44, 1.2, "08:00", "places"),
    }


def test_how_sure_the_answers_are_and_why_there_is_none(real_scores):
    every = pd.concat(real_scores.values())
    assert every["confidence"].value_counts().to_dict() == {"high": 215, "medium": 37, "low": 16}
    assert every["no_decision"].value_counts().to_dict() == {"normal not known yet": 60, "too little play": 10,
                                                             "another view than before": 6, "nothing new": 8}
    assert (every["score"].notna() == every["confidence"].notna()).all()
    assert (every["confidence"].notna() == every["no_decision"].isna()).all()
    # Nearly everybody is in view all the time, so here the confidence only depends on how much is played.
    assert every["seen"].min() == 1 and every.loc[every["confidence"] == "low", "seconds"].max() < 45
    # "Another view": home player 1 is hurt, he waits at the touchline from 28:19 to 31:08, and nobody measures where he is.
    # The team plays on with nine others, and nine players are narrower than ten.
    view = every[every["no_decision"] == "another view than before"]
    assert set(view["period"]) == {1} and (view["timestamp"] / 60).tolist() == [29, 30, 31, 32, 33, 34]
    # "Nothing new" are the last minutes of the two long stoppages: nobody has the ball there.
    waits = every[every["no_decision"] == "nothing new"]
    assert sorted(set(zip(waits["period"], (waits["timestamp"] / 60).astype(int)))) == [(1, 28), (2, 28)]
    assert waits["age"].between(120, 160).all()


def test_the_score_finds_the_change_that_no_metric_sees(real_scores):
    # The away team changes its places at 40:03 of the first half. From 43:00 on most of the last 5 minutes are new.
    scores = real_scores["away", "without"]
    late = scores[(scores["period"] == 1) & (scores["timestamp"] >= 43 * 60)]
    assert len(late) == 5 and (late["score"] > 1.03).all() and (late["what"] == "places").all()
    assert (late["confidence"] == "high").all()
    # All 13 metrics stay in their own normal range.
    assert (late[METRICS].abs() < RANGE / LIMIT).all(axis=None)


def test_the_pressure_leaves_its_normal_range_after_the_last_goal(real_scores):
    # For one metric alone that is outside, but not for the score, which looks at 14 things at once: in the Bundesliga
    # the pressure strays much more, and the table is made for all of them.
    scores = real_scores["away", "without"]
    far = scores["ball_distance"].astype(float)
    outside = scores[far > RANGE / LIMIT]
    assert set(outside["period"]) == {2} and (outside["timestamp"] / 60).tolist() == [32, 33, 34, 35, 44]
    assert far.max() < 1


def test_when_the_teams_stay_beyond_the_edge_and_why(real_scores):
    found = [(team, phase, run["period"].iloc[0], *(run["timestamp"].iloc[[0, -1]] / 60), reason(typical(run)))
             for (team, phase), moments in real_scores.items() for run in runs_outside(moments, 3)]
    assert found == [
        ("home", "without", 2, 36, 40, "Midfield to attack: 18.9 m, normally 13.7 m"),
        ("away", "without", 1, 43, 47, "The ten places: moved by 5.0 m")]


def test_the_game_has_moved_or_the_team_has_changed(real_scores):
    def beyond(team, phase, minute):
        kinds = by_kind(real_scores[team, phase])
        moment, = kinds.index[(real_scores[team, phase]["period"] == 1)
                              & (real_scores[team, phase]["timestamp"] == 60 * minute)]
        return {kind: np.sign(distance) for kind, distance in kinds.loc[moment].items() if abs(distance) > 1}
    # 33:00 to 38:00: the home team pushes the game to the other end. Both teams are there, each in its own view.
    assert (beyond("home", "with", 38), beyond("away", "without", 38)) == ({"Up the pitch": 1}, {"Up the pitch": -1})
    # 39:00 to 44:00: only the away team, and only its places.
    assert (beyond("home", "with", 44), beyond("home", "without", 44)) == ({}, {})
    assert beyond("away", "with", 44) == beyond("away", "without", 44) == {"The ten places": 1}


def test_when_the_game_moves_both_teams_leave_their_normal(real_scores):
    where = [part for parts in WHERE.values() for part in parts]
    both = {True: [], False: []}  # is the reason where the game is played? -> is the other team beyond the edge, too?
    for team, phase in real_scores:
        other = real_scores["away" if team == "home" else "home", "without" if phase == "with" else "with"]
        outside = real_scores[team, phase][real_scores[team, phase]["score"] > 1]
        for frame, what in outside["what"].items():
            both[what in where].append(other.loc[frame, "score"] > 1)
    assert [(sum(too), len(too)) for too in both.values()] == [(4, 4), (2, 19)]


def test_the_half_is_over_before_the_change_is_proven(real_scores):
    # 40:03 of the first half: the away team changes its places. Seven minutes later the half is over, and the count is
    # at 6 points. It would need LASTS. Nothing else in this match comes farther either.
    found = episodes(real_scores).sort_values("points", ascending=False)
    assert (found["verdict"] != "lasting").all() and found["points"].tolist() == [6, 5, 2, 1, 1, 1, 1, 1, 1, 1]
    one = found.iloc[0]
    assert (one["team"], one["kind"], one["period"], mmss(one["begin"]), mmss(one["end"]), one["verdict"]) == (
        "away", "team", 1, "43:00", "47:00", "open")
    assert reasons_for(one, real_scores) == {"with": "The ten places: moved by 8.0 m",
                                             "without": "The ten places: moved by 5.0 m"}
    assert set(found.loc[found["kind"] == "game", "begin"]) == {38 * 60}  # both teams at once: the game has moved


def test_a_live_match_has_the_same_count(real_scores):
    count = count_points(real_scores, "away", "team")
    late = count[(count["period"] == 1) & (count["timestamp"] >= 42 * 60)]
    assert late["points"].tolist() == [0, 1, 3, 4, 5, 6]
    so_far = {key: scores[(scores["period"] == 1) & (scores["timestamp"] <= 60 * 45)]
              for key, scores in real_scores.items()}
    assert episodes(so_far).iloc[-1][["team", "begin", "points", "verdict"]].tolist() == ["away", 43 * 60, 4, "open"]


def test_what_is_different_after_half_time(real_phases, real_looks, real_normals, real_events, real_tables):
    score = score_state(real_events, real_tables["home"])
    found, same = {}, {}
    for (team, phase), rows in real_looks.items():
        first, second = (real_normals[1][team, phase, period] for period in (1, 2))
        distance, what = farthest(compare(second, first, phase))
        found[team, phase] = round(distance, 2), what, round(places_apart(second, first).mean(), 1)
        # Home is ahead in nearly all of both halves. Without the few other minutes it is the same.
        ahead = whole_halves(real_phases[team][phase], rows, score["home_state"] == "ahead")
        same[team, phase] = farthest(compare(ahead[2], ahead[1], phase))
    assert found == {("home", "with"): (0.44, "places", 1.6), ("home", "without"): (0.98, "mid_att_gap", 1.5),
                     ("away", "with"): (1.07, "def_mid_gap", 2.8), ("away", "without"): (1.38, "places", 4.3)}
    assert [what for _, what in same.values()][1:] == ["mid_att_gap", "def_mid_gap", "places"]
    assert [distance for distance, _ in same.values()] == pytest.approx([0.45, 0.92, 1.05, 1.39], abs=0.006)
    assert all(normal.changed == () for normal in real_normals[0].values())  # not yet sure after 15 minutes


def test_a_change_like_that_would_be_seen_at_half_time(real_phases, real_looks):
    # The minutes from 40:31 to half-time against those until 40:03, as if they were two halves: only seven minutes,
    # but far enough. In the second half this would not be mixed with the first one (normal_of_half).
    for phase, expected in (("without", 1.29), ("with", 1.02)):
        table, rows = real_phases["away"][phase], real_looks["away", phase]
        first, players = table[table["period"] == 1], rows[rows["period"] == 1]
        before = learn(between(first, 0, 40.05), between(players, 0, 40.05))
        after = learn(between(first, 40 + 31 / 60, 48), between(players, 40 + 31 / 60, 48), before)
        assert farthest(compare(after, before, phase)) == (pytest.approx(expected, abs=0.006), "places")


def test_a_shuffled_match_is_mostly_normal(real_phases, real_looks):
    # Nothing can have changed in it, and in the long run 1 moment in 20 is outside (checks/plot_deviation.py).
    rng = np.random.default_rng(23)
    scores = pd.concat([deviation(*shuffled(real_phases[team][phase], rows, rng), phase, every=5)
                        for (team, phase), rows in real_looks.items()])["score"].dropna()
    assert len(scores) == 56 and (scores > 1).sum() == 3 and scores.max() < 1.4


def test_a_live_match_has_the_same_scores(real_phases, real_looks, real_scores):
    table, rows = real_phases["away"]["without"], real_looks["away", "without"]
    for frame in (69_000, 85_000):
        live = deviation(table.loc[:frame], rows[rows["frame"] <= frame], "without")
        pd.testing.assert_frame_equal(live, real_scores["away", "without"].loc[:frame])


# ---------------------------------------------------------------- when it changes (Day 30)

def test_the_players_who_go_to_another_place(real_looks, real_phases, real_context):
    found = player_moves(real_looks, real_phases, real_context)
    assert found[["team", "player_id", "period", "earliest", "latest"]].to_numpy().tolist() == [
        ["home", "Player7", 1, 26, 31],    # the right back is hurt at 25:39, the game goes on at 28:19: 7 takes his place
        ["away", "Player16", 1, 37, 40],   # the change of tactics at 40:03, without a substitution. The centre-back
        ["away", "Player17", 1, 40, 40],   # beside 17 moves a little, 17 goes to the other side,
        ["away", "Player22", 1, 33, 43],   # 22 drops back into the place that he leaves,
        ["away", "Player18", 1, 41, 42],   # and 18 follows after the next stoppage
        ["away", "Player20", 2, 0, 0],     # at half-time 20 drops back into the defence,
        ["away", "Player21", 2, 0, 0],     # 21 closes the gap in midfield,
        ["away", "Player22", 2, 0, 0],     # and 22 goes up the wing again
        ["away", "Player18", 2, 25, 25],
        ["home", "Player5", 2, 25, 29]]    # a home substitution at 26:23
    assert found["meters"].round().tolist() == [21, 5, 28, 9, 37, 11, 8, 7, 16, 15]
    # Three of them are not clear without a teammate, or without half-time.
    alone = player_moves(real_looks, real_phases, event=PLAYER_PRICE, beside=PLAYER_PRICE, half_time=PLAYER_PRICE)
    assert alone["player_id"].tolist() == [f"Player{number}" for number in (7, 17, 18, 20, 21, 18, 5)]


def test_everything_that_changes_in_one_list(real_phases, real_looks, real_scores, real_context):
    entries = all_changes(real_phases, real_looks, real_scores, real_context)
    assert [(one.team, one.period, one.minute, [move["player_id"] for move in one.moves], one.known)
            for one in entries] == [
        ("home", 1, 26, ["Player7"], 40),
        ("away", 1, 40, ["Player16", "Player17", "Player22", "Player18"], 45),      # the change of tactics at 40:03
        ("away", 2, 0, ["Player20", "Player21", "Player22"], 3),
        ("away", 2, 25, ["Player18"], 36),
        ("home", 2, 26, ["Player5"], 33)]
    assert not any(one.metrics or one.lasts or one.places for one in entries)
    # The count has seen the change of tactics, too, but it comes only two minutes before the half is over.
    assert [[count["points"] for count in one.counted] for one in entries] == [[], [6], [], [], []]
    assert [one.confidence for one in entries] == ["high", "high", "high", "high", "high"]


def test_no_metric_of_the_teams_changes(real_phases):
    # Not even at 40:03: all metrics are normal there, only the places are not.
    assert team_changes(real_phases).empty
    # What comes nearest to it is far from the price of 34.
    assert team_changes(real_phases, price=18)["strength"].max() < 28
    # The pressure of the away team gets less after the 3-1 at 18:30. At once, or little by little? In this match nobody
    # can tell.
    first, second = (metric_series(real_phases["away"], period) for period in (1, 2))
    before = since_last_change(first, {})["ball_distance"]
    (pressure, *_), = metric_changes("ball_distance", *second["ball_distance"], before, price=18)
    assert pressure.strength == pytest.approx(18.6, abs=0.05) and pressure.pace == ""
    assert pressure.earliest < 18.5 < pressure.latest


def test_a_live_match_sees_a_move_soon(real_looks, real_phases):
    # Player 17 goes to the other side at 40:03. When does a live match know it?
    def so_far(rows, minute):
        return rows[(rows["period"] == 1) & (rows["timestamp"] <= 60 * minute)]

    known = {minute: player_moves(
        {key: so_far(rows, minute) for key, rows in real_looks.items()},
        {team: {phase: so_far(table, minute) for phase, table in split.items()}
         for team, split in real_phases.items()}).query("team == 'away'")["player_id"].tolist() for minute in range(43, 47)}
    assert known == {43: [], 44: [], 45: ["Player17"], 46: ["Player16", "Player17", "Player22", "Player18"]}
