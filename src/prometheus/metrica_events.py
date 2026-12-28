"""Metrica Sports event file -> the common event format (schema.py), in meters (Day 15).

The tracking data tells where everybody is. The event data tells what happens
with the ball: who passes to whom, who shoots, who wins the ball back. Metrica
has its own words for that; this file translates them once, and the rest of
the system never has to know them.

The question that needs care is: what is a pass? Metrica writes PASS only when
the ball reaches a teammate. A pass that goes wrong is a BALL LOST (an opponent
gets it) or a BALL OUT (it leaves the pitch), but so is a ball that was tackled
away, cleared, or deflected. Here a ball only counts as a pass when the player
had it and played it himself. The rest gets its own type:

  touch      the first contact while cutting out an opponent's pass or in a
             duel. Metrica calls it PASS when it happens to reach a teammate,
             which is about half of the time: a coin toss, not a pass.
  clearance  kicked away from danger, meant for nobody
  lost       gone without a kick: tackled, or the referee stopped play
"""
import os

import pandas as pd

from prometheus.metrica_adapter import AWAY_PATH, FPS, HOME_PATH, load_match, meters_x, meters_y
from prometheus.schema import EVENT_COLUMNS

EVENTS_PATH = "data/raw/Sample_Game_1_RawEventsData.csv"

BALL_PLAYED = {"PASS": "complete", "BALL LOST": "incomplete", "BALL OUT": "out"}

OTHER_EVENTS = {  # Metrica type -> (our type, {Metrica subtype: our outcome}, outcome when none of them fits)
    "SHOT": ("shot", {"GOAL": "goal", "SAVED": "saved", "BLOCKED": "blocked"}, "off_target"),
    "RECOVERY": ("recovery", {"INTERCEPTION": "interception", "THEFT": "tackle",
                              "SAVED": "save", "BLOCKED": "block"}, "loose_ball"),
    "CHALLENGE": ("duel", {"WON": "won", "LOST": "lost"}, "even"),
    "FAULT RECEIVED": ("fouled", {}, "free_kick"),
    "SET PIECE": ("restart", {"KICK OFF": "kick_off", "THROW IN": "throw_in", "FREE KICK": "free_kick",
                              "CORNER KICK": "corner", "PENALTY": "penalty"}, None),
    "CARD": ("card", {"YELLOW": "yellow", "RED": "red"}, None),
}

PLAY_STOPPED = {"FORCED", "OFFSIDE", "HAND BALL", "END HALF"}


def translate(kind, words, contested, travels):
    """One Metrica event in our words: (type, outcome).

    kind:      the Metrica type
    words:     its subtypes as a set, e.g. {"HEAD", "INTERCEPTION"}. Whole words
               only: a {"GOAL KICK"} is not a {"GOAL"}.
    contested: the player touched the ball in a duel or cut out a pass in the same frame
    travels:   the event has an end position
    """
    if kind not in BALL_PLAYED:
        # A word that is not in the table stays as it is, and validate_events() refuses it.
        our_type, outcomes, otherwise = OTHER_EVENTS.get(kind, (kind, {}, None))
        return our_type, next((outcomes[word] for word in outcomes if word in words), otherwise)

    if "GOAL" in words:
        return "own_goal", "goal"
    if "THEFT" in words:
        return "lost", "tackled"
    if words & PLAY_STOPPED:
        return "lost", "stopped"
    if not travels:  # INTERCEPTION: beaten to the ball while receiving it; otherwise he committed a foul
        return "lost", "tackled" if "INTERCEPTION" in words else "stopped"
    if "CLEARANCE" in words:
        return "clearance", BALL_PLAYED[kind]
    return "touch" if contested else "pass", BALL_PLAYED[kind]


def load_events(path, match):
    """Load a Metrica event CSV and return it in the common event format.

    match: the tracking data of the same match in the common format. Both files
    count the same frames, so the clock of each half is taken from there: an
    event at 12:29 and the positions at 12:29 are the same moment.
    """
    raw = pd.read_csv(path, dtype={"Subtype": str, "To": str})  # text, also when a file leaves them empty
    words = [set(subtypes.split("-")) for subtypes in raw["Subtype"].fillna("")]
    travels = raw["End X"].notna()

    # In which frames did a player cut out a pass or fight for the ball? A RECOVERY without a
    # subtype (a loose ball, a goal kick) is no fight: there the player has time to play it.
    fights = raw[raw["Type"].eq("CHALLENGE") | (raw["Type"].eq("RECOVERY") & raw["Subtype"].notna())]
    fights = set(zip(fights["Start Frame"], fights["From"]))
    contested = [moment in fights for moment in zip(raw["Start Frame"], raw["From"])]

    ours = [translate(*event) for event in zip(raw["Type"], words, contested, travels)]

    first_frame = raw["Period"].map(match.groupby("period")["frame"].min())
    end_frame = raw[["Start Frame", "End Frame"]].max(axis=1)  # the first kick-off has end frame 0
    return pd.DataFrame({
        "period": raw["Period"],
        "type": [our_type for our_type, _ in ours],
        "outcome": [outcome for _, outcome in ours],
        "team": raw["Team"].str.lower(),
        "player_id": raw["From"].str.replace(" ", ""),  # "Player 26" in the second match, as in the positions
        "receiver_id": raw["To"].str.replace(" ", ""),
        "frame": raw["Start Frame"],
        "timestamp": (raw["Start Frame"] - first_frame + 1) / FPS,  # the same clock as load_tracking()
        "start_x": meters_x(raw["Start X"]),
        "start_y": meters_y(raw["Start Y"]),
        "end_frame": end_frame,
        "end_timestamp": (end_frame - first_frame + 1) / FPS,
        "end_x": meters_x(raw["End X"]),
        "end_y": meters_y(raw["End Y"]),
    }, columns=EVENT_COLUMNS)


def sample_paths(name):
    """The three files of a sample match: home, away, events. name: "Sample_Game_1" or "Sample_Game_2"."""
    return [path.replace("Sample_Game_1", name) for path in (HOME_PATH, AWAY_PATH, EVENTS_PATH)]


def second_sample():
    """The other match of the sample data and its events, or None when its three files are not in data/raw.

    What is found in one match has to hold in another one, so most scripts in checks/ look at both.
    """
    paths = sample_paths("Sample_Game_2")
    if not all(os.path.exists(path) for path in paths):
        return None
    match = load_match(*paths[:2])
    return match, load_events(paths[2], match)
