"""Does a team stand in another way since half-time, and how soon is that known? (Day 34)

At half-time the coach has all his players around him for a quarter of an hour. That is his best chance to change
something, and it is the only moment of a change that is known beforehand. So it has a question of its own.

normal_profile.py learns for START minutes what is normal in the second half, and only then it asks what is not the same
any more as in the first one. Nobody has to wait that long. The first half is over, and all of it is known. So here it
is asked again every minute, from minute FIRST of the second half on: are the ten places of the team somewhere else than
in the whole first half?

The answer has to be the same twice, with the ball and without it. These are different minutes of play. One of the two
is often beyond the edge by luck, but hardly ever both.

What is known once stays known, and from then on the half before does not say any more where the places of this team are
(deviation.moments). After minute START nobody asks any more: then the second half knows itself.

Who of the players stands on another place since half-time is a matter of changes.py: a step in minute 0.
"""
from prometheus.normal_profile import START, Play, how_far_places

FIRST = 5  # minutes of the second half: in fewer there is hardly any play


def another_team(split, seen):
    """After how many minutes of the second half is it known that a team stands in another way? None: it does not.

    split: {phase: metric table}, seen: {phase: rows of looks()}, both for one team
    """
    first, second = ({phase: Play(table[table["period"] == half], seen[phase][seen[phase]["period"] == half])
                      for phase, table in split.items()} for half in (1, 2))
    before = {phase: play.learn() for phase, play in first.items()}
    for minute in range(FIRST, START + 1):
        if all(play.minutes >= minute and how_far_places(play.learn(0, minute, before[phase]), before[phase], phase) > 1
               for phase, play in second.items()):
            return minute
    return None


def new_places(phases, seen):
    """The teams that stand in another way since half-time: {team: the minute in which that was known}.

    phases: from phase_tables(), seen: the rows of looks(), {(team, phase): rows}
    """
    known = {team: another_team(split, {phase: seen[team, phase] for phase in split}) for team, split in phases.items()}
    return {team: minute for team, minute in known.items() if minute is not None}
