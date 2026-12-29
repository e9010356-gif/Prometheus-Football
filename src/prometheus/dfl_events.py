"""DFL events (German Bundesliga) -> the common event format (schema.py), in meters (Day 27).

DFL writes one XML element per event, and what happened stands inside of it: a corner is a CornerKick with a Play in
it, and a Play is a pass. Here that becomes two rows, a restart and a pass. This file translates the words once, and the
rest of the system never has to know them.

People write these events down while they watch the match. So their time is a second or two off, and not always by the
same amount. In the five open matches they come 0.8 to 2.0 s too early. But the positions know better: a pass happens
when the ball leaves the feet of this player. So what is usual in each half is taken away (`lateness`, below zero when
they are early), and then every pass moves to the nearest such moment.
Tested with the Metrica matches, whose times are exact: when the written times are off by 1.8 s (as much as Bassek et
al. found in this data), this brings 85% of the passes back to within 0.4 s of the truth. Without it, it is 18%.

  translate()    one event in our words
  contacts()     when the ball comes to every player, and when it leaves him
  lateness()     how much later than the positions the events of a half are written down
  load_events()  the small file of dfl_adapter.pack() -> the common event format

DFL does not tell where a pass ends, so its end stays empty.
"""
import warnings
from collections import Counter

import numpy as np
import pandas as pd

from prometheus.dfl_adapter import FPS, times, unpack
from prometheus.pitch import HALF_LENGTH, HALF_WIDTH
from prometheus.schema import BALL, EVENT_COLUMNS

RESTARTS = {"KickOff": "kick_off", "ThrowIn": "throw_in", "FreeKick": "free_kick", "CornerKick": "corner",
            "Penalty": "penalty", "GoalKick": "goal_kick"}
SHOTS = {"SuccessfulShot": "goal", "SavedShot": "saved", "BlockedShot": "blocked",
         "ShotWide": "off_target", "ShotWoodWork": "off_target", "OtherShot": "off_target"}
CLAIMS = {"InterceptedBall": "interception", "BallHeld": "save", "BallClaimed": "loose_ball"}
CARDS = {"yellow": "yellow", "yellowRed": "red", "red": "red"}
REACHED = ("successfullyCompleted", "successful")

# Words that we know and do not need. "Delete" stands where DFL has taken an event out again. Substitutions are found
# from the positions (match_context.py), and nobody can say whether an OtherBallAction reached anybody.
NOT_NEEDED = {
    "Delete", "OtherBallAction", "BallDeflection", "FinalWhistle", "RefereeBall", "Substitution", "Offside",
    "VideoAssistantAction", "PenaltyNotAwarded", "PlayerNotSentOff", "GoalDisallowed", "SitterPrevented",
    "ChanceWithoutShot", "SpectacularPlay", "Nutmeg", "Run", "PossessionLossBeforeGoal", "FairPlay",
    "OtherPlayerAction", "CautionTeamofficial"}

NEAR = 1.5    # meters: from here on the ball is with a player ...
GONE = 3.0    # ... and until it is farther away than this. In between he is running with it
LATEST = 6.0  # seconds: no half is written down later (or earlier) than this
MOVES = 3.0   # seconds: farther than this no event is moved. Then the ball was never seen at his feet


def translate(event):
    """One DFL event in our words: a list of (type, outcome, DFL's id of the player, of his club, of the receiver).

    event: the XML element. The list is empty for NOT_NEEDED. A word that nobody knows here comes back as it is, with
    the outcome None.
    """
    found, here = [], event[0] if len(event) else None
    while here is not None and here.tag in RESTARTS:
        inside = here[0] if len(here) else None
        taker = here.attrib if inside is None else {**here.attrib, **inside.attrib}  # he stands in the pass or the shot
        found.append(("restart", RESTARTS[here.tag], taker.get("Player"), taker.get("Team"), None))
        here = inside
    if here is None or here.tag in NOT_NEEDED:
        return found

    word, value = here.tag, here.attrib
    player, club = value.get("Player"), value.get("Team")
    if word == "Play":
        reached = value.get("Evaluation") in REACHED
        return [*found, ("pass", "complete" if reached else "incomplete", player, club,
                         value.get("Recipient") if reached else None)]
    if word == "ShotAtGoal" and len(here) and here[0].tag in SHOTS:
        return [*found, ("shot", SHOTS[here[0].tag], player, club, None)]
    if word == "OwnGoal":
        return [*found, ("own_goal", "goal", player, club, None)]
    if word == "BallClaiming" and value.get("Type") in CLAIMS:
        return [*found, ("recovery", CLAIMS[value["Type"]], player, club, None)]
    if word == "TacklingGame":
        winner = value.get("Winner"), value.get("WinnerTeam"), None
        found.append(("duel", "won", *winner))
        if value.get("PossessionChange") == "true" and value.get("WinnerRole") == "withoutBallControl":
            found.append(("recovery", "tackle", *winner))
        return found
    if word == "Foul":
        return [*found, ("fouled", "free_kick", value.get("Fouled"), value.get("TeamFouled"), None)]
    if word == "Caution" and value.get("CardColor") in CARDS:
        return [*found, ("card", CARDS[value["CardColor"]], player, club, None)]
    details = [value[name] for name in ("Type", "CardColor") if name in value] + [part.tag for part in here]
    return [*found, (" ".join([word, *details]), None, player, club, None)]


def raw_table(recording):
    """One row per event in our words, with the time and the place as DFL writes them. event: its number in the file."""
    rows, unknown, nobody = [], Counter(), (None, None, None)
    for number, event in enumerate(recording.events.iter("Event")):
        for kind, outcome, player, club, receiver in translate(event):
            if outcome is None:
                unknown[kind] += 1
                continue
            team, name, _ = recording.players.get(player, nobody)
            rows.append((number, event.get("EventTime"), kind, outcome, team or recording.team_ids.get(club), name,
                         recording.players.get(receiver, nobody)[1], event.get("X-Position"), event.get("Y-Position")))
    if unknown:  # nothing is left out in silence
        warnings.warn("DFL events that this program does not know, left out: "
                      + ", ".join(f"{word} ({count} times)" for word, count in unknown.items()), stacklevel=3)
    table = pd.DataFrame(rows, columns=["event", "time", "type", "outcome", "team", "player_id", "receiver_id",
                                        "start_x", "start_y"])
    return table.assign(time=times(table["time"]))


# ---------------------------------------------------------------- when did it happen?

def contacts(paths):
    """When does the ball come to every player, and when does it leave him? {player_id: (frames, frames)}.

    paths: the paths of one half (dfl_adapter.Path)
    """
    ball = next(one for one in paths if one.team == BALL)
    moments = {}
    for one in paths:
        if one.team == BALL:
            continue
        at = np.searchsorted(ball.frames, one.frames)
        far = np.hypot(one.x - ball.x[at], one.y - ball.y[at])
        # Put a mark where something is certain; it holds until the next mark.
        with_him = pd.Series(np.select([far <= NEAR, far > GONE], [1.0, 0.0], np.nan)).ffill().fillna(0)
        edges = np.flatnonzero(np.diff(with_him, prepend=0, append=0))
        last_near = np.maximum.accumulate(np.where(far <= NEAR, np.arange(len(far)), 0))
        moments[one.player_id] = one.frames[edges[::2]], one.frames[last_near[edges[1::2] - 1]]
    return moments


def lateness(leaves, frames, players):
    """How much later than the positions the passes of a half are written down, in frames.

    leaves: {player_id: the frames in which the ball leaves him}
    frames: when the passes are written down, players: whose passes they are
    """
    apart = [frame - leaves[player] for frame, player in zip(frames, players) if player in leaves]
    if not apart:
        return 0
    # A player gives the ball away many times. Only one of these moments is this pass, and the others lie anywhere.
    # So over all passes together, most of the differences are near the right one.
    apart, late = np.concatenate(apart), np.arange(-LATEST * FPS, LATEST * FPS + 1)
    return int(late[np.argmax([np.exp(-((apart - one) / FPS) ** 2 / 2).sum() for one in late])])


def nearest(moments, frame):
    """The moment that is nearest to this frame, or the frame itself when all of them are farther away than MOVES."""
    best = moments[np.abs(moments - frame).argmin()] if len(moments) else np.inf
    return best if abs(best - frame) <= MOVES * FPS else frame


def frames_of(half, period, recording):
    """The frame in which every event of a half happens. half: these rows of raw_table()."""
    begin, length = recording.begins[period], recording.lengths[period]
    written = begin + ((half["time"] - recording.clock[period]).dt.total_seconds() * FPS).round().astype(int)
    moments = contacts([one for one in recording.paths if one.period == period])
    comes, leaves = ({player: both[which] for player, both in moments.items()} for which in (0, 1))
    passes = half.loc[half["type"].isin(["pass", "shot"]), "player_id"]
    won = half.loc[half["type"] == "recovery", "player_id"]
    frame = written - lateness(leaves, written[passes.index], passes)
    for players, known in ((passes, leaves), (won, comes)):  # a pass: the ball leaves him. Won: it comes to him
        for number, player in players.items():
            frame[number] = nearest(known.get(player, ()), frame[number])
    # A corner and its pass are one event. The pass comes last, and it is the one that has been moved.
    return frame.groupby(half["event"]).transform("last").clip(begin, begin + length - 1)


# ---------------------------------------------------------------- the common event format

def load_events(path):
    """The events of a match in the common event format. path: the small file of dfl_adapter.pack()."""
    recording = unpack(path)
    table = raw_table(recording)

    # Which half? What is written down during the break belongs to the half that is nearer.
    table["period"] = 1
    for period in list(recording.begins)[1:]:
        ends = recording.clock[period - 1] + pd.Timedelta(seconds=recording.lengths[period - 1] / FPS)
        table.loc[table["time"] > ends + (recording.clock[period] - ends) / 2, "period"] = period
    table["frame"] = 0
    for period, half in table.groupby("period"):
        table.loc[half.index, "frame"] = frames_of(half, period, recording)
    table["timestamp"] = (table["frame"] - table["period"].map(recording.begins) + 1) / FPS

    # DFL measures events from the corner at the bottom left. A foul or a card has no place: there the player stands.
    table["start_x"] = pd.to_numeric(table["start_x"]) * recording.scale[0] - HALF_LENGTH
    table["start_y"] = pd.to_numeric(table["start_y"]) * recording.scale[1] - HALF_WIDTH
    nowhere = table.index[table["start_x"].isna() | table["start_y"].isna()]
    for number, frame, player in table.loc[nowhere, ["frame", "player_id"]].itertuples():
        for one in recording.paths:
            if one.player_id == player and one.frames[0] <= frame <= one.frames[-1]:
                there = np.searchsorted(one.frames, frame)
                table.loc[number, ["start_x", "start_y"]] = one.x[there], one.y[there]

    table = table.assign(end_frame=table["frame"], end_timestamp=table["timestamp"], end_x=np.nan, end_y=np.nan)
    return table.sort_values(["period", "frame"], kind="stable", ignore_index=True)[EVENT_COLUMNS]
