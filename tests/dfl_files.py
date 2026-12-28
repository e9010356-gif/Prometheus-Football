"""Two small halves in the file format of DFL, for the tests of the reader. Everything can be checked on paper.

The pitch is only 100 m long. The first half has 10 s (250 frames), the second one 4 s. Home attacks to the right first.
The striker (9) has the ball at his feet until second 4. Then it flies to the winger (10), who gets it at second 5 and
keeps it. The game is stopped in the last second of the first half. In the file the second half comes first: nobody
promises an order.
"""
import datetime

import numpy as np

KICK_OFF = {"firstHalf": datetime.datetime.fromisoformat("2022-08-26T18:30:02.480+02:00"),
            "secondHalf": datetime.datetime.fromisoformat("2022-08-26T19:33:00.000+02:00")}
FIRST = {"firstHalf": 10_000, "secondHalf": 100_000}  # where DFL begins to count
STRIKER, WINGER = (10.0, 5.0), (30.0, 25.0)

INFORMATION = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<PutDataRequest><MatchInformation>
<General MatchId="DFL-MAT-TEST" HomeTeamName="Fortuna Düsseldorf" HomeTeamId="CLU-H" GuestTeamName="Gäste" GuestTeamId="CLU-A" Result="1:0"/>
<Environment PitchX="100.0" PitchY="68.0"/>
<Teams>
<Team TeamId="CLU-H" Role="home"><Players>
<Player PersonId="H1" ShirtNumber="1" Shortname="A. Keeper" PlayingPosition="TW"/>
<Player PersonId="H9" ShirtNumber="9" Shortname="B. Müller" PlayingPosition="STZ"/>
<Player PersonId="H10" ShirtNumber="10" Shortname="C. Winger" PlayingPosition="LA"/>
<Player PersonId="H20" ShirtNumber="20" Shortname="D. Bench"/>
</Players></Team>
<Team TeamId="CLU-A" Role="guest"><Players>
<Player PersonId="A1" ShirtNumber="1" Shortname="E. Torwart" PlayingPosition="TW"/>
<Player PersonId="A4" ShirtNumber="4" Shortname="F. Back" PlayingPosition="IVZ"/>
<Player PersonId="A5" ShirtNumber="5" Shortname="G. Late" PlayingPosition="IVZ"/>
<Player PersonId="A6" ShirtNumber="6" Shortname="H. Runner" PlayingPosition="DMZ"/>
</Players></Team>
</Teams>
<Referees><Referee PersonId="R1" Role="referee"/></Referees>
</MatchInformation></PutDataRequest>"""


def clock(half, seconds):
    """The time of day so many seconds after the kick-off, as DFL writes it."""
    return (KICK_OFF[half] + datetime.timedelta(seconds=seconds)).isoformat(timespec="milliseconds")


def frame_set(half, team, person, places, begin=0, missing=(), status=None):
    """The path of one object. places: (x, y) in every frame, begin: its first frame, status: for the ball, 1 = on."""
    lines = [f'<FrameSet GameSection="{half}" MatchId="DFL-MAT-TEST" TeamId="{team}" PersonId="{person}">']
    for number, (x, y) in enumerate(places, start=begin):
        if number in missing:
            continue
        more = "" if status is None else f' Z="1.25" BallPossession="{1 if number < 200 else 2}" BallStatus="{status[number]}"'
        lines.append(f'<Frame N="{FIRST[half] + number}" T="{clock(half, number / 25)}" X="{x:.2f}" Y="{y:.2f}"{more} M="1"/>')
    return "\n".join([*lines, "</FrameSet>"])


def standing(x, y, frames, seed=0):
    """Somebody who stands there. A real player is never quite still."""
    return np.array([x, y]) + np.random.default_rng(seed).normal(0, 0.03, (frames, 2))


def the_ball():
    """At the feet of the striker for 4 s, one second in the air, then with the winger."""
    flight = np.linspace(0, 1, 26)[1:, None]
    return np.vstack([np.tile(np.add(STRIKER, (0.4, 0)), (101, 1)),
                      np.add(STRIKER, (0.4, 0)) * (1 - flight) + np.array(WINGER) * flight,
                      np.tile(WINGER, (124, 1))])


def the_runner():
    """He runs on a perfectly straight line twice: for 2.4 s, as real players do, and for 6 s, as only a pencil does."""
    path = np.arange(250)[:, None] * [-0.2, 0.05] + standing(40, 10, 250, 11)
    for begin, end in ((0, 60), (90, 240)):
        part = np.linspace(0, 1, end - begin + 1)[:, None]
        path[begin:end + 1] = path[begin] * (1 - part) + path[end] * part
    return path


def positions():
    first, second = "firstHalf", "secondHalf"
    paths = [
        frame_set(second, "BALL", "THE-BALL", np.tile([50.0, -34.0], (100, 1)), status=[1] * 100),
        frame_set(second, "CLU-H", "H1", standing(48, 0, 100, 7)),
        frame_set(second, "CLU-H", "H9", standing(-10, -5, 100, 8)),
        frame_set(second, "CLU-A", "A1", standing(-47, -1, 100, 9)),
        frame_set(second, "CLU-A", "A5", standing(-30, 3, 60, 10), begin=40),
        frame_set(first, "BALL", "THE-BALL", the_ball(), status=[1] * 225 + [0] * 25),
        frame_set(first, "CLU-H", "H1", standing(-48, 0, 250, 1)),
        frame_set(first, "CLU-H", "H9", standing(*STRIKER, 250, 2)),
        frame_set(first, "CLU-H", "H10", standing(*WINGER, 250, 3), missing=range(20, 30)),
        frame_set(first, "CLU-A", "A1", standing(47, 1, 250, 4)),
        frame_set(first, "CLU-A", "A4", standing(35, -3, 250, 5)),
        frame_set(first, "CLU-A", "A6", the_runner()),
        frame_set(first, "CLU-H", "H20", []),
        frame_set(first, "referee", "R1", standing(0, 0, 250, 6)),
    ]
    return ('<?xml version="1.0"?>\n<PutDataRequest><Positions><MetaData><PitchSize X="100.00" Y="68.00"/></MetaData>\n'
            + "\n".join(paths) + "\n</Positions></PutDataRequest>\n")


def event(inside, half="firstHalf", seconds=0.0, place=None):
    """One event, written down so many seconds after the kick-off. place: from the corner at the bottom left."""
    where = "" if place is None else f' X-Position="{place[0]}" Y-Position="{place[1]}"'
    return f'<Event EventTime="{clock(half, seconds)}"{where}>{inside}</Event>'


PASS = '<Play Evaluation="successfullyCompleted" Recipient="H10" Team="CLU-H" Player="H9"><Pass/></Play>'
FOUL = '<Foul Fouler="H9" TeamFouler="CLU-H" Fouled="A4" TeamFouled="CLU-A"/>'
GOAL = '<ShotAtGoal Team="CLU-H" Player="H10"><SuccessfulShot/></ShotAtGoal>'


def events(*lines):
    return "<PutDataRequest>\n" + "\n".join(lines) + "\n</PutDataRequest>"


def write(folder, match, event_file):
    """The three files of a match, with the names that DFL gives them."""
    from prometheus.dfl_adapter import file_names
    for name, text in zip(file_names(match), (INFORMATION, event_file, positions())):
        (folder / name).write_text(text, encoding="utf-8")
