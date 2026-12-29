"""DFL files (German Bundesliga) -> the common data format (schema.py), in meters (Day 27).

Seven matches of the season 2022/23 are open data (Bassek et al. 2025, see README). A match comes in three XML files:
who plays (match information), what happens with the ball (events), and where everybody is 25 times per second
(positions). The last one is 350 to 420 MB of text, and nobody wants to wait for that every time. So pack() reads the
three files once and puts everything the system needs into one small file. From then on only that one is read.

  file_names()    the names of the three files of a match
  pack()          the three files -> one small file
  unpack()        the small file again, in our words: a Recording
  load_match()    the small file -> the common data format
  written_down()  who has the ball and whether the game is on, as DFL tells it: an answer key for our own rules

What is different from Metrica:

  - DFL tells who the goalkeepers are, and the names of the players and the clubs.
  - The ball is also measured while the game is stopped, and DFL tells when that is. Nothing may be measured with it
    then, so it counts as out of view, just as in the Metrica data. Its position stays in the table.
  - Positions are rounded to a centimeter, not to a millimeter. So a real player looks as if he was on a straight line
    much more often, and the rule for filled-in positions has to ask for a longer line (STRAIGHT).
"""
import json
import os
from dataclasses import dataclass
from operator import itemgetter
from xml.etree import ElementTree
from xml.parsers import expat

import numpy as np
import pandas as pd

from prometheus.confidence import mark_guesses
from prometheus.pitch import PITCH_LENGTH, PITCH_WIDTH
from prometheus.schema import BALL, COLUMNS, TEAMS

FPS = 25        # frames per second
VERSION = 1     # of the small file
HALVES = {"firstHalf": 1, "secondHalf": 2}
GOALKEEPER = "TW"  # Torwart

# With positions in centimeters 1 s on a straight line proves nothing: in the two Metrica matches, rounded like this,
# a quarter of all real positions in open play would seem to be filled in. With 4 s it is 1 in 1,400, and 98% of the
# gaps that are too long to be used are still found.
STRAIGHT = 4.0  # seconds


def file_names(match):
    """The names of the three files of a match: match information, events, positions. match: for example "J03WOH"."""
    return [f"DFL_{kind}_DFL-COM-000002_DFL-MAT-{match}.xml"
            for kind in ("02_01_matchinformation", "03_02_events_raw", "04_03_positions_raw_observed")]


# ---------------------------------------------------------------- the small file

def read_paths(path):
    """The large file with the positions: one table per half and object. (half, team, person, time, numbers).

    time:    the time of day in the first frame
    numbers: one row per frame: its number, x and y in centimeters; for the ball also its height in centimeters, its
             status (1: the game is on) and who has it (1: home, 2: away)
    """
    paths, rows = [], []
    of_a_player = itemgetter("N", "X", "Y")

    def of_the_ball(value):  # without a word about the game, nothing is known: 0
        return *of_a_player(value), *(value.get(name, "0") for name in ("Z", "BallStatus", "BallPossession"))

    def begin(tag, value):
        nonlocal wanted
        if tag == "Frame":
            if not rows:
                paths[-1][3] = value["T"]
            rows.append(wanted(value))
        elif tag == "FrameSet":
            paths.append([value["GameSection"], value["TeamId"], value["PersonId"], None, None])
            wanted = of_the_ball if value["TeamId"].upper() == "BALL" else of_a_player

    def end(tag):
        if tag == "FrameSet" and rows:
            numbers = np.array(rows, dtype=float)
            numbers[:, 1:4] *= 100  # meters with two digits -> whole centimeters
            paths[-1][4] = numbers.round().astype(np.int32)
            rows.clear()

    wanted, reader = None, expat.ParserCreate()
    reader.StartElementHandler, reader.EndElementHandler = begin, end
    with open(path, "rb") as file:
        try:
            reader.ParseFile(file)
        except expat.ExpatError as error:
            raise ValueError(f"{path} is not complete ({error}). Delete it and download it again.") from None
    return [one for one in paths if one[4] is not None]


def pack(folder, match, path):
    """Put the three files of a match into one small file. folder: where they are, path: the new file (.zip)."""
    information, events, positions = (os.path.join(folder, name) for name in file_names(match))
    texts = {}
    for name, source in (("information", information), ("events", events)):
        with open(source, "rb") as file:
            texts[name] = np.frombuffer(file.read(), dtype=np.uint8)
    paths = read_paths(positions)
    about = [[half, team, person, time, len(numbers)] for half, team, person, time, numbers in paths]

    # The way from one frame to the next hardly changes. So these changes are written down instead of the positions:
    # small numbers need little room, and adding them up twice brings everything back (unpack).
    small = [np.diff(numbers[:, :3], n=2, axis=0, prepend=np.zeros((2, 3), dtype=np.int32)) for *_, numbers in paths]
    ball = [numbers[:, 3:] for *_, numbers in paths if numbers.shape[1] > 3]
    with open(path + ".part", "wb") as file:
        np.savez_compressed(file, version=VERSION, about=json.dumps(about), small=np.vstack(small).T,
                            ball=np.vstack(ball).astype(np.int16), **texts)
    os.replace(path + ".part", path)  # whoever stops in the middle has no half file


@dataclass
class Path:
    """Where one object is in one half. The frames count through the whole match, as in the common data format."""
    period: int
    team: str           # "home", "away" or "ball"
    player_id: str      # number and name, for example "33 F. Kastenmeier"
    is_goalkeeper: bool
    frames: np.ndarray
    x: np.ndarray       # meters
    y: np.ndarray
    height: np.ndarray | None = None  # only the ball, in meters
    on: np.ndarray | None = None      # only the ball: is the game on?
    owner: np.ndarray | None = None   # only the ball: "home" or "away" has it


@dataclass
class Recording:
    """One match in our words."""
    clubs: dict         # {"home": name, "away": name}
    result: str         # for example "4:0"
    players: dict       # DFL's id of a player -> (team, player_id, his position on the team sheet)
    team_ids: dict      # DFL's id of a club -> "home" or "away"
    scale: tuple        # from the meters of this pitch to the ones of ours, for x and for y
    paths: list         # of Path
    begins: dict        # period -> its first frame
    lengths: dict       # period -> how many frames it has
    clock: dict         # period -> the time of day in its first frame
    events: ElementTree.Element


def times(texts):
    """Times as DFL writes them, for example "2022-08-26T18:30:02.480+02:00", in one time zone. Without one: German."""
    known = [time if time.tzinfo else time.tz_localize("Europe/Berlin") for time in map(pd.Timestamp, texts)]
    return pd.DatetimeIndex([time.tz_convert("UTC") for time in known], tz="UTC")


def unpack(path):
    """Read a file of pack(): a Recording."""
    with np.load(path) as packed:
        if packed["version"] != VERSION:
            raise ValueError(f"{path} is packed in format {packed['version']}, but this program reads format {VERSION}. "
                             "Delete it and pack the match again.")
        about, small, ball = json.loads(str(packed["about"])), packed["small"].T, packed["ball"]
        information, events = (ElementTree.fromstring(packed[name].tobytes()) for name in ("information", "events"))

    general, pitch = information.find(".//General"), information.find(".//Environment")
    # On a pitch of another size the lines have to be where the system looks for them.
    scale = PITCH_LENGTH / float(pitch.get("PitchX")), PITCH_WIDTH / float(pitch.get("PitchY"))
    team_ids = {general.get("HomeTeamId"): "home", general.get("GuestTeamId"): "away"}
    players = {player.get("PersonId"): (team_ids[team.get("TeamId")],
                                        f"{player.get('ShirtNumber')} {player.get('Shortname')}",
                                        player.get("PlayingPosition"))
               for team in information.iter("Team") if team.get("TeamId") in team_ids for player in team.iter("Player")}

    # DFL begins to count at 10,000 in the first half and at 100,000 in the second one. Here the second half goes on
    # where the first one ends, as in the Metrica data. So a change at half-time is a change from one frame to the next.
    ends = np.cumsum([frames for *_, frames in about])
    raw = [(HALVES[half], team, person, time, part.cumsum(axis=0).cumsum(axis=0))
           for (half, team, person, time, _), part in zip(about, np.split(small, ends[:-1]))]
    first, last, begins, lengths, clock = {}, {}, {}, {}, {}
    for period, team, _, time, numbers in raw:
        if team.upper() == "BALL":
            first[period], last[period], clock[period] = numbers[0, 0], numbers[-1, 0], times([time])[0]
    for period in sorted(first):
        begins[period] = 1 + sum(lengths.values())
        lengths[period] = int(last[period] - first[period]) + 1

    paths = []
    for period, team, person, _, numbers in raw:
        frames = numbers[:, 0] - first[period] + begins[period]
        x, y = (numbers[:, 1:] / 100 * scale).T
        if team.upper() == "BALL":
            (height, on, owner), ball = ball[:len(frames)].T, ball[len(frames):]
            paths.append(Path(period, BALL, BALL, False, frames, x, y,
                              height / 100, on == 1, np.array([None, *TEAMS])[owner]))
        elif person in players:  # not the referees
            side, name, position = players[person]
            inside = (frames >= begins[period]) & (frames < begins[period] + lengths[period])
            paths.append(Path(period, side, name, position == GOALKEEPER, frames[inside], x[inside], y[inside]))
    clubs = {"home": general.get("HomeTeamName"), "away": general.get("GuestTeamName")}
    return Recording(clubs, general.get("Result"), players, team_ids, scale, paths, begins, lengths, clock, events)


# ---------------------------------------------------------------- the common data format

def load_match(path):
    """The small file of a match -> the common data format, one row per object per frame.

    - A player has rows from the first to the last frame in which DFL has him, in each half. If he is missing in
      between, his row stays there with is_visible = False.
    - The ball has a row in every frame. It is only visible while the game is on.
    """
    recording = unpack(path)
    paths, parts = sorted(recording.paths, key=lambda one: [*TEAMS, BALL].index(one.team)), []
    for number, one in enumerate(paths):
        begin, count = one.frames[0], one.frames[-1] - one.frames[0] + 1
        if one.team == BALL:
            begin, count = recording.begins[one.period], recording.lengths[one.period]
        x, y, visible = np.full(count, np.nan), np.full(count, np.nan), np.zeros(count, dtype=bool)
        at = one.frames - begin
        x[at], y[at], visible[at] = one.x, one.y, True if one.on is None else one.on
        frame = np.arange(begin, begin + count)
        parts.append(pd.DataFrame({
            "period": one.period, "frame": frame, "timestamp": (frame - recording.begins[one.period] + 1) / FPS,
            "number": number, "is_goalkeeper": one.is_goalkeeper,
            "x": x, "y": y, "confidence": (~np.isnan(x)).astype(float), "is_visible": visible}))
    long = pd.concat(parts, ignore_index=True)
    # A few names repeat millions of times: they are stored as categories, small numbers and one list of names.
    long["team"] = pd.Categorical([one.team for one in paths])[long["number"]]
    long["player_id"] = pd.Categorical([one.player_id for one in paths])[long["number"]]
    long = mark_guesses(long, (0.01 * recording.scale[0], 0.01 * recording.scale[1]), STRAIGHT)
    return long.sort_values("frame", kind="stable")[COLUMNS].reset_index(drop=True)


def written_down(path):
    """What DFL tells about every frame: `owner` ("home" or "away" has the ball) and `on` (False: the game is stopped)."""
    ball = [one for one in unpack(path).paths if one.team == BALL]
    return pd.concat([pd.DataFrame({"owner": one.owner, "on": one.on}, index=one.frames) for one in ball]).sort_index()
