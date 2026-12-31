"""Does a team stand in another way since half-time, and how soon is that known? (Day 34)

At half-time the coach has all his players around him for a quarter of an hour. That is his best chance to change
something, and it is the only moment of a change that is known beforehand. So it has a question of its own.

normal_profile.py learns for START minutes what is normal in the second half, and only then it asks what is not the same
any more as in the first one. Nobody has to wait that long. The first half is over, and all of it is known. So here it
is asked again every minute, from minute FIRST of the second half on: are the ten places of the team somewhere else than
in the whole first half?

The answer has to be the same twice, with the ball and without it. These are different minutes of play. One of the two
is often beyond the edge by luck, but hardly ever both.

A team that has changed in the middle of the first half has shown two faces in it. Then only the last one counts. The
average of both would be another team than the second half in any case, and half-time would seem to be the reason (Day 36).

What is known once stays known, and from then on the half before does not say any more where the places of this team are
(deviation.moments). After minute START nobody asks any more: then the second half knows itself.

Who of the players stands on another place since half-time is a matter of changes.py: a step in minute 0.
"""
from prometheus.changes import NEAR, player_moves, team_changes
from prometheus.normal_profile import START, Play, how_far_places

FIRST = 5  # minutes of the second half: in fewer there is hardly any play


def last_change(split, seen):
    """The minute of the first half since which this team plays in the same way until half-time. 0: from the kick-off on.

    Before it one of its metrics was another one, or at least two players stood on other places. One player alone does
    not make another team: the ten places would hardly show it.

    split: {phase: metric table}, seen: {phase: rows of looks()}, both for one team
    """
    first = {phase: table[table["period"] == 1] for phase, table in split.items()}
    changes = team_changes({"team": first})
    moves = player_moves({("team", phase): rows[rows["period"] == 1] for phase, rows in seen.items()}, {"team": first})
    minutes = moves["minute"]                                                       # in time order
    return max([0, *changes.loc[changes["kind"] == "team", "end"], *minutes[minutes.diff() <= NEAR]])


def another_team(split, seen):
    """After how many minutes of the second half is it known that a team stands in another way? None: it does not.

    split: {phase: metric table}, seen: {phase: rows of looks()}, both for one team
    """
    first, second = ({phase: Play(table[table["period"] == half], seen[phase][seen[phase]["period"] == half])
                      for phase, table in split.items()} for half in (1, 2))
    since = last_change(split, seen)
    before = {phase: play.learn(begin=since) for phase, play in first.items()}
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
