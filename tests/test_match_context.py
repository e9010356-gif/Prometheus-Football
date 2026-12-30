"""The list of what happens around the game, and the score in every frame, on small hand-made matches.

One frame per second, so a frame number is also a time: 300 seconds per half, the second half begins
with frame 301. Three players per team; who is on the pitch and when the game is stopped is written
down in every test.
"""
import numpy as np
import pandas as pd
import pytest

from prometheus.match_context import (WIDE, chances, circumstances, context_events, long_stoppages, score_state,
                                      substitutions)
from prometheus.schema import BALL, COLUMNS, EVENT_COLUMNS, validate, validate_events

HALF = 300
ALWAYS = (1, 2 * HALF)


def a_match(**players):
    """A match in the common data format. players: name=(first frame, last frame); "h1" is a home player."""
    everybody = {**{name: ALWAYS for name in ("h1", "h2", "h3", "a1", "a2", "a3")}, **players}
    rows = []
    for frame in range(1, 2 * HALF + 1):
        now = (1 if frame <= HALF else 2, frame, float((frame - 1) % HALF + 1))
        for place, (name, (first, last)) in enumerate(everybody.items()):
            if first <= frame <= last:
                rows.append((*now, "home" if name[0] == "h" else "away", name, False, float(place), 0.0, 1.0, True))
        rows.append((*now, BALL, BALL, False, 0.0, 0.0, 1.0, True))
    match = pd.DataFrame(rows, columns=COLUMNS)
    return match.astype({"team": "category", "player_id": "category"})


def clock_of(match):
    return match[match["team"] == BALL].set_index("frame")[["period", "timestamp"]]


def the_events(*happened):
    """Events in the common event format from (frame, type, outcome, team, player)."""
    rows = [{"period": 1 if frame <= HALF else 2, "type": kind, "outcome": outcome, "team": team, "player_id": player,
             "receiver_id": None, "frame": frame, "timestamp": float((frame - 1) % HALF + 1), "start_x": 0.0,
             "start_y": 0.0, "end_frame": frame, "end_timestamp": float((frame - 1) % HALF + 1), "end_x": 0.0,
             "end_y": 0.0} for frame, kind, outcome, team, player in happened]
    return pd.DataFrame(rows, columns=EVENT_COLUMNS)


def stopped_from(match, *spells):
    """The label of every frame: "stopped" from the first to the last frame of each spell, open play otherwise."""
    state = pd.Series("open play", index=clock_of(match).index)
    for first, last in spells:
        state.loc[first:last] = "stopped"
    return state


# ---------------------------------------------------------------- the score

GOALS = the_events((50, "shot", "goal", "home", "h1"), (70, "shot", "saved", "away", "a1"),
                   (100, "own_goal", "goal", "home", "h2"), (350, "shot", "goal", "away", "a1"))


def test_the_score_and_who_is_ahead_in_every_frame():
    score = score_state(GOALS, clock_of(a_match()))
    assert validate_events(GOALS)
    assert score.loc[[1, 49, 50, 99, 100, 300, 301, 349, 350, 600], ["home", "away"]].to_numpy().tolist() == [
        [0, 0], [0, 0], [1, 0], [1, 0], [1, 1], [1, 1], [1, 1], [1, 1], [1, 2], [1, 2]]  # from the frame of the goal on
    assert score["home_state"].value_counts().to_dict() == {"level": 49 + 250, "ahead": 50, "behind": 251}
    assert score.loc[[60, 200, 400], "home_state"].tolist() == ["ahead", "level", "behind"]
    assert score.loc[[60, 200, 400], "away_state"].tolist() == ["behind", "level", "ahead"]


def test_without_goals_it_is_level_all_the_time():
    for events in (the_events(), the_events((70, "shot", "saved", "away", "a1"))):
        score = score_state(events, clock_of(a_match()))
        assert (score[["home", "away"]] == 0).all(axis=None)
        assert set(score["home_state"]) == set(score["away_state"]) == {"level"}


# ---------------------------------------------------------------- substitutions

def changes(**players):
    match = a_match(**players)
    assert validate(match)
    table = substitutions(match)
    return [(row.frame, row.team, None if pd.isna(row.player_id) else row.player_id,
             None if pd.isna(row.replaced_id) else row.replaced_id) for row in table.itertuples()]


def test_nobody_comes_on():
    assert changes() == []


def test_one_name_ends_where_another_one_begins():
    assert changes(h2=(1, 120), h12=(120, 600)) == [(120, "home", "h12", "h2")]
    assert changes(a2=(1, 400), a12=(401, 600)) == [(401, "away", "a12", "a2")]


def test_two_changes_shortly_after_each_other_stay_apart():
    assert changes(h1=(1, 120), h2=(1, 125), h12=(125, 600), h13=(120, 600), a3=(1, 121), a12=(121, 600)) == [
        (120, "home", "h13", "h1"), (121, "away", "a12", "a3"), (125, "home", "h12", "h2")]


def test_a_change_at_half_time():
    assert changes(a1=(1, 300), a12=(301, 600)) == [(301, "away", "a12", "a1")]


def test_a_substitute_can_be_replaced_too():
    assert changes(h2=(1, 120), h12=(120, 500), h13=(500, 600)) == [
        (120, "home", "h12", "h2"), (500, "home", "h13", "h12")]


def test_a_player_who_is_sent_off_is_not_replaced():
    # The coach answers half a minute later with a change of his own: that belongs to the other one who goes off.
    assert changes(h1=(1, 200), h3=(1, 230), h12=(230, 600)) == [(200, "home", None, "h1"), (230, "home", "h12", "h3")]
    # A change long after it has nothing to do with it, even when the data does not show who goes off.
    assert changes(h1=(1, 200), h12=(290, 600)) == [(200, "home", None, "h1"), (290, "home", "h12", None)]


def test_a_player_who_is_lost_for_a_while_has_not_gone_off():
    match = a_match()
    gap = (match["player_id"] == "h1") & match["frame"].between(100, 400)
    assert len(substitutions(match[~gap])) == 0             # treated next to the pitch, then he is back
    match.loc[match["player_id"].eq("a1") & (match["frame"] > 100), ["is_visible", "confidence"]] = [False, 0.2]
    assert len(substitutions(match)) == 0                   # on the pitch, but nobody sees him


# ---------------------------------------------------------------- long stoppages

def test_only_long_stoppages_count():
    match = a_match()
    state = stopped_from(match, (10, 128), (150, 269), (460, 589))
    state.loc[270:280] = "set piece"                        # the game goes on with a free kick near the goal
    found = long_stoppages(clock_of(match), state)
    assert found.to_dict() == {270: 121, 590: 131}          # from the last frame of play to the first; the first is 120


def test_the_wait_before_a_half_is_no_stoppage():
    match = a_match()
    assert len(long_stoppages(clock_of(match), stopped_from(match, (1, 150), (200, 450)))) == 0
    assert len(long_stoppages(clock_of(match), stopped_from(match, (20, 450)))) == 0


# ---------------------------------------------------------------- the whole list

@pytest.fixture
def everything():
    """A match in which something of every kind happens."""
    match = a_match(h2=(1, 180), h12=(180, 600), a3=(1, 420))
    events = the_events((50, "shot", "goal", "home", "h1"), (55, "card", "yellow", "away", "a2"),
                        (290, "pass", "complete", "home", "h1"), (400, "own_goal", "goal", "home", "h3"),
                        (418, "card", "red", "away", "a3"), (570, "shot", "goal", "away", "a1"))
    return match, events, stopped_from(match, (51, 70), (175, 190), (445, 569))


def test_everything_in_time_order_with_the_score_after_it(everything):
    match, events, state = everything
    table = context_events(match, events, state)
    assert list(zip(table["frame"], table["kind"], table["home"], table["away"])) == [
        (50, "goal", 1, 0), (55, "yellow_card", 1, 0), (180, "substitution", 1, 0), (301, "half_time", 1, 0),
        (400, "goal", 1, 1), (418, "red_card", 1, 1), (420, "player_off", 1, 1),
        (570, "long_stoppage", 1, 1), (570, "goal", 1, 2)]  # first the game goes on, then the penalty goes in
    assert table["what"].tolist() == [
        "goal, home (h1)", "yellow card, away (a2)", "substitution, home (h12 for h2)", "half-time",
        "goal, away (own goal by h3)", "red card, away (a3)", "goes off and nobody comes on, away (a3)",
        "end of a long stoppage (02:06)", "goal, away (a1)"]
    names = table.set_index("kind")[["team", "player_id", "replaced_id"]].fillna("")
    assert names.loc["substitution"].tolist() == ["home", "h12", "h2"]
    assert names.loc["player_off"].tolist() == ["away", "", "a3"]
    assert table.loc[3, ["period", "timestamp"]].tolist() == [2, 1]
    assert table.loc[[3, 7], ["team", "player_id", "replaced_id"]].isna().all(axis=None)  # nobody's
    assert table["frame"].dtype.kind == table["period"].dtype.kind == "i"


def test_the_list_and_the_score_in_every_frame_agree(everything):
    match, events, state = everything
    table, score = context_events(match, events, state), score_state(events, clock_of(match))
    after = table.drop_duplicates("frame", keep="last")
    assert np.array_equal(after[["home", "away"]], score.loc[after["frame"], ["home", "away"]])


def test_without_event_data_the_positions_still_tell_the_rest(everything):
    match, _, state = everything
    table = context_events(match, the_events(), state)
    assert table["kind"].tolist() == ["substitution", "half_time", "player_off", "long_stoppage"]
    assert (table[["home", "away"]] == 0).all(axis=None)


def test_a_match_in_which_nothing_happens():
    match = a_match()
    first_half = match[match["period"] == 1]
    table = context_events(first_half, the_events(), stopped_from(first_half))
    assert len(table) == 0
    assert list(table.columns) == ["period", "frame", "timestamp", "kind", "team", "player_id", "replaced_id", "what",
                                   "home", "away"]


def test_a_live_match_gives_the_same_list(everything):
    match, events, state = everything
    whole = context_events(match, events, state)
    for now in range(2, 601, 7):
        so_far = context_events(match[match["frame"] <= now], events[events["frame"] <= now], state.loc[:now])
        sure = whole["frame"] < now                          # one frame later it is sure that the other player is gone
        assert so_far.iloc[:sure.sum()].fillna("").to_numpy().tolist() == whole[sure].fillna("").to_numpy().tolist()


# ---------------------------------------------------------------- next to a change (Day 33)

def test_when_a_coach_has_a_reason_or_a_chance(everything):
    # First half: goal at 0:50, yellow card at 0:55, home substitution at 3:00. An event between two full minutes
    # stands for both of them, because the change may be found after the one or after the other.
    table = context_events(*everything)
    assert chances(table, "home", 1) == {0, 1, 3}
    assert chances(table, "away", 1) == {0, 1}                       # the opponents bring on somebody: no reason
    # Second half: it begins, goal at 1:40, red card at 1:58, he is off at 2:00, the game goes on at 4:30 with a goal.
    assert chances(table, "home", 2) == chances(table, "away", 2) == {0, 1, 2, 4, 5}
    assert chances(table, "home", 3) == chances(None, "home", 1) == set()


@pytest.mark.parametrize("kind, both, own", [
    ("goal", True, True), ("red_card", True, True), ("player_off", True, True), ("player_on", True, True),
    ("long_stoppage", True, True), ("half_time", True, True), ("substitution", False, True), ("yellow_card", False, False)])
def test_what_can_change_both_teams_and_what_only_one(kind, both, own):
    table = pd.DataFrame({"period": [2], "timestamp": [605.0], "kind": [kind], "team": ["away"]})
    assert chances(table, "away", 2) == ({10, 11} if own else set())
    assert chances(table, "home", 2) == ({10, 11} if both else set())
    assert chances(table, "away", 1) == set()
    assert chances(table.assign(timestamp=600.0), "away", 2) == ({10} if own else set())


def test_the_score_at_a_change_and_what_else_happens(everything):
    table = context_events(*everything)
    assert circumstances(table, 1, 0) == ("1-0", ["goal, home (h1)", "yellow card, away (a2)"])
    assert circumstances(table, 1, 2) == ("1-0", [])                 # the substitution comes a whole minute later
    assert circumstances(table, 1, 3) == ("1-0", ["substitution, home (h12 for h2)"])
    assert circumstances(table, 2, 0)[0] == "1-0"
    assert circumstances(table, 2, 3) == circumstances(table, 2, 3.5) == ("1-1", [])
    assert circumstances(table, 2, 4) == ("1-2", ["end of a long stoppage (02:06)", "goal, away (a1)"])
    # It may have been at any time from 1:00 to 3:00. When that is more than five minutes, nothing is told.
    everything_then = ["goal, home (h1)", "yellow card, away (a2)", "substitution, home (h12 for h2)"]
    assert WIDE == 5 and circumstances(table, 1, 2, 1, 3) == ("1-0", everything_then)
    assert circumstances(table, 1, 2, 1, 6) == ("1-0", everything_then)
    assert circumstances(table, 1, 3, 1, 6.5) == ("1-0", [])
    assert circumstances(table.iloc[:1], 2, 3) == ("1-0", []) and circumstances(table.iloc[:0], 2, 3) == ("0-0", [])


def test_several_substitutions_are_told_in_a_few_words():
    match = a_match(h1=(1, 120), h2=(1, 125), h12=(125, 600), h13=(120, 600), a3=(1, 121), a12=(121, 600))
    table = context_events(match, the_events(), stopped_from(match))
    assert circumstances(table, 1, 2) == ("0-0", ["2 substitutions, home", "substitution, away (a12 for a3)"])
    # Two goals are more than a number: it is told who scores.
    goals = pd.DataFrame([(1, 600.0, "goal", "home", "goal, home (h9)", 1, 0),
                          (1, 650.0, "goal", "home", "goal, home (h10)", 2, 0)],
                         columns=["period", "timestamp", "kind", "team", "what", "home", "away"])
    assert circumstances(goals, 1, 10) == ("2-0", ["goal, home (h9)", "goal, home (h10)"])
