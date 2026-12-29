"""What happens around the game: goals, cards, substitutions, long stoppages, half-time, and the score (Day 19).

When a team begins to play in another way, the first question is: what has just happened? This file
puts everything that can change a game into one list, in time order, and tells for every frame who
is ahead. It does not decide anything. The change detection will look closer after such a moment,
and the report will name it next to a change. That one thing comes after another does not prove
that it is the reason.

The kinds of events in the list:

  goal                   from the event data; an own goal counts for the other team
  yellow_card, red_card  from the event data
  substitution           from the positions. A player who is not on the pitch has no row (schema.py),
                         so one name ends where another one begins. A camera that loses track of who
                         is who cannot do this; then the list has to come from somewhere else.
  player_off, player_on  only one of the two: sent off, or hurt with no substitute left; or he comes late
  long_stoppage          the game goes on after more than LONG_STOP seconds: an injury, a long check.
                         Time for the coach to talk to his players
  half_time              the next half begins

  context_events()  the list, with the score after every event
  score_state()     the score in every frame, and what it means for each team
"""
import numpy as np
import pandas as pd

from prometheus.display import mmss
from prometheus.event_metrics import score_timeline
from prometheus.schema import BALL
from prometheus.time_windows import frames_in

# In the two sample matches a goal stops the game for 75 s at most. Only three stops are longer, and they
# all take 130 s or more, so the exact value does not matter.
LONG_STOP = 120.0  # seconds
SWAP = 60.0        # seconds: who goes off and who comes on belong together when they are at most this far apart


def score_state(events, table):
    """The score in every frame, and for each team "ahead", "level" or "behind".

    table: one row per frame, for example from match_metrics(). A goal counts from its own frame on.
    Returns the columns home, away (goals so far), home_state and away_state.
    """
    goals = score_timeline(events)
    score = pd.DataFrame({team: np.searchsorted(goals.loc[goals["team"] == team, "frame"], table.index, side="right")
                          for team in ("home", "away")}, index=table.index)
    lead = score["home"] - score["away"]
    score["home_state"] = np.select([lead > 0, lead < 0], ["ahead", "behind"], "level")
    score["away_state"] = np.select([lead < 0, lead > 0], ["ahead", "behind"], "level")
    return score


def substitutions(match):
    """One row per change on the pitch: frame, team, player_id (comes on), replaced_id (goes off).

    One of the two names is empty when nobody comes on or nobody goes off. When several players of a
    team change at the same moment, the positions do not tell who replaces whom: any pair is as good.
    """
    players = match.loc[match["team"] != BALL, ["team", "player_id", "frame"]].groupby("player_id", observed=True)
    on_pitch = players.agg(team=("team", "first"), min=("frame", "min"), max=("frame", "max")).reset_index()
    begin, end = match["frame"].min(), match["frame"].max()
    near = frames_in(match[match["team"] == BALL], SWAP / 60)

    rows = []
    for team, names in on_pitch.groupby("team", observed=True):
        comes = names[names["min"] > begin].sort_values("min", kind="stable")
        goes = names[names["max"] < end].set_index("player_id")["max"].sort_values(kind="stable")
        for player, frame in zip(comes["player_id"], comes["min"]):
            apart = (goes - frame).abs()
            replaced = apart.idxmin() if (apart <= near).any() else None
            goes = goes[goes.index != replaced]
            rows.append((frame, team, player, replaced))
        rows += [(frame, team, None, player) for player, frame in goes.items()]
    changes = pd.DataFrame(rows, columns=["frame", "team", "player_id", "replaced_id"])
    return changes.sort_values("frame", kind="stable", ignore_index=True)


def long_stoppages(clock, state):
    """Every frame in which the game goes on after more than LONG_STOP seconds -> how long it was stopped.

    clock: one row per frame with `period` and `timestamp`, state: from play_state()
    """
    on, period = state != "stopped", clock["period"]
    last_on = clock["timestamp"].where(on).groupby(period).ffill().groupby(period).shift()  # none before the kick-off
    stopped = (clock["timestamp"] - last_on)[on]
    return stopped[stopped > LONG_STOP]


def context_events(match, events, state):
    """Everything that can change a game: one row per event, in time order.

      period, frame, timestamp
      kind         one of the kinds above
      team         whose goal, card or change it is
      player_id    who scores (an own goal: a player of the other team), sees the card or comes on
      replaced_id  who goes off
      what         the same in words
      home, away   the score after it

    state: from play_state()
    """
    clock = match[match["team"] == BALL].set_index("frame")[["period", "timestamp"]]
    rows = []  # (frame, kind, team, player_id, replaced_id, what)
    new_half = clock["period"].ne(clock["period"].shift())
    for frame in clock.index[new_half][1:]:
        rows.append((frame, "half_time", None, None, None, "half-time"))
    for frame, seconds in long_stoppages(clock, state).items():
        rows.append((frame, "long_stoppage", None, None, None, f"end of a long stoppage ({mmss(round(seconds))})"))
    for goal in score_timeline(events).itertuples():
        scorer = f"own goal by {goal.player_id}" if goal.own_goal else goal.player_id
        rows.append((goal.frame, "goal", goal.team, goal.player_id, None, f"goal, {goal.team} ({scorer})"))
    for card in events[events["type"] == "card"].itertuples():
        rows.append((card.frame, f"{card.outcome}_card", card.team, card.player_id, None,
                     f"{card.outcome} card, {card.team} ({card.player_id})"))
    for frame, team, comes, goes in substitutions(match).itertuples(index=False):
        if pd.isna(comes):
            rows.append((frame, "player_off", team, None, goes, f"goes off and nobody comes on, {team} ({goes})"))
        elif pd.isna(goes):
            rows.append((frame, "player_on", team, comes, None, f"comes on and nobody goes off, {team} ({comes})"))
        else:
            rows.append((frame, "substitution", team, comes, goes, f"substitution, {team} ({comes} for {goes})"))

    # At the same frame the order above stays: after a long check, first the game goes on, then the penalty goes in.
    table = pd.DataFrame(rows, columns=["frame", "kind", "team", "player_id", "replaced_id", "what"])
    table = table.astype({"frame": "int64"}).sort_values("frame", kind="stable", ignore_index=True)
    table = table.join(clock, on="frame")
    for team in ("home", "away"):
        table[team] = ((table["kind"] == "goal") & (table["team"] == team)).cumsum()
    return table[["period", "frame", "timestamp", "kind", "team", "player_id", "replaced_id", "what", "home", "away"]]
