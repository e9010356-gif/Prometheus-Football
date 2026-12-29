"""Day 27: are the Bundesliga files read correctly?

The reader (dfl_adapter.py and dfl_events.py) was written and tested with other data: a few seconds of a real DFL file,
and the Metrica matches written in the same format. So before anything is concluded from the real matches, everything
is checked that somebody else knows, too: DFL, or the paper about this data (Bassek et al. 2025).

    python checks/check_bundesliga.py

One table with a column for every match in data/raw. "OK" or "NO" stands behind what has to be right:

  frames          as many as the paper counts
  goals           the ones in the events are the official result
  players         never more than eleven of a team at once. 12 for a moment is possible: at a substitution
  goalkeepers     who stands behind all the others (goalkeeper.py) is the goalkeeper on DFL's team sheet
  sides           who plays on the left on that sheet stands farther to the left than who plays on the right
  substitutions   as many in the positions as in the events; and who goes off while nobody comes on has seen a red card

And how well our own rules do, compared with what DFL has written down. There is no right or wrong here:

  who has the ball    how often possession.py says the same, while the game is on
  stoppages found     how much of the stopped time phases.py would find if nobody told it that the game is stopped, as
                      with a camera; and how much of the played time it would wrongly call stopped
  on a line           positions that look filled in. With whole centimeters 0.5% are nothing but rounding
  events written      how much earlier or later than it happens they are written down, first and second half
  ball at a pass      how far it is from the passer at the written time, and after the reader has moved the pass
  shots               how far they are from the moment that DFL has worked out itself, if it is in the file
"""
import warnings

import numpy as np
import pandas as pd

from prometheus import dfl_events
from prometheus.dfl_adapter import FPS, load_match, unpack, written_down
from prometheus.event_metrics import half_totals
from prometheus.goalkeeper import find_goalkeepers
from prometheus.match_context import substitutions
from prometheus.matches import BUNDESLIGA, is_here, paths
from prometheus.phases import play_state
from prometheus.possession import team_in_possession
from prometheus.schema import BALL, TEAMS, normalize_direction

IN_THE_PAPER = {"J03WOH": 137_214, "J03WOY": 142_536, "J03WPY": 146_211, "J03WQQ": 142_345, "J03WR9": 146_810}


def verdict(good):
    return "OK" if good else "NO"


def left_minus_right(match, recording):
    """How far do the players of the left side stand to the left of those of the right side? The smallest value of
    both teams and halves. DFL's positions have an L or an R in them: LV is the left back, STR the right striker."""
    side = {name: 1 if "L" in position else -1 for _, name, position in recording.players.values()
            if position and ("L" in position) != ("R" in position)}
    apart = []
    for team in TEAMS:
        rows = normalize_direction(match[(match["team"] == team) | (match["team"] == BALL)], team)
        rows = rows[(rows["team"] == team) & rows["is_visible"]]
        where = rows.groupby([rows["player_id"].astype(str).map(side), "period"])["y"].mean().unstack()
        apart += (where.loc[1] - where.loc[-1]).tolist()
    return min(apart)


def the_facts(name, match, events, recording):
    """What has to be right."""
    outfield = match[match["team"] != BALL]
    most = outfield.groupby(["team", "frame"], observed=True).size().groupby("team", observed=True)
    twelve = most.apply(lambda count: (count > 11).sum() / FPS).max()
    goals = half_totals(events)["goals"].groupby("team").sum()
    result = f"{goals['home']}:{goals['away']}"
    frames, sides = sum(recording.lengths.values()), left_minus_right(match, recording)
    changes = substitutions(match)
    comes, leaves = changes["player_id"].notna().sum(), changes["player_id"].isna().sum()
    written = sum(event[0].tag == "Substitution" for event in recording.events.iter("Event") if len(event))
    red = ((events["type"] == "card") & (events["outcome"] == "red")).sum()
    return {
        "frames": f"{frames:,} {verdict(frames == IN_THE_PAPER[name])}",
        "goals": f"{result} {verdict(result == recording.result)}",
        "players": f"{most.max().max()} at most, {twelve:.1f} s {verdict(twelve < 10)}",
        "goalkeepers": verdict((find_goalkeepers(match) == match["is_goalkeeper"]).all()),
        "sides": f"{sides:.0f} m apart {verdict(sides > 5)}",
        "substitutions": f"{comes} and {written}{', 1 sent off' * leaves} {verdict((comes, leaves) == (written, red))}",
    }


def the_rules(match, path):
    """How well our own rules do, compared with DFL."""
    dfl = written_down(path)
    owner = team_in_possession(match)
    asked = dfl["on"] & owner.notna()
    ball = match["team"] == BALL
    seen = match.assign(is_visible=match["is_visible"].where(~ball, match["x"].notna()))  # the ball is always in view
    stopped = play_state(seen) == "stopped"
    drawn = match.loc[~ball, "confidence"].between(0.001, 0.999).mean()
    return {
        "who has the ball": f"{(owner[asked] == dfl.loc[asked, 'owner']).mean():.1%} the same",
        "stoppages found": f"{stopped[~dfl['on']].mean():.0%}, wrongly {stopped[dfl['on']].mean():.1%}",
        "on a line": f"{drawn:.1%}",
    }


def the_event_clock(recording):
    """How well the events and the positions fit together."""
    table = dfl_events.raw_table(recording)
    first, second = recording.begins
    table["period"] = np.where(table["time"] < recording.clock[second] - pd.Timedelta(minutes=2), first, second)
    late, before, after, shots = [], [], [], []
    numbered = dict(enumerate(recording.events.iter("Event")))
    for period, half in table.groupby("period"):
        of_half = [one for one in recording.paths if one.period == period]
        leaves = {player: both[1] for player, both in dfl_events.contacts(of_half).items()}
        passes = half[half["type"].isin(["pass", "shot"])]
        written = (recording.begins[period]
                   + ((passes["time"] - recording.clock[period]).dt.total_seconds() * FPS).round().astype(int))
        late.append(dfl_events.lateness(leaves, written, passes["player_id"]) / FPS)
        moved = dfl_events.frames_of(half, period, recording)[passes.index]
        ball = next(one for one in of_half if one.team == BALL)
        for one in of_half:
            for number in passes.index[passes["player_id"] == one.player_id]:
                for frame, far in ((written[number], before), (moved[number], after)):
                    if one.frames[0] <= frame <= one.frames[-1]:
                        his, its = np.searchsorted(one.frames, frame), np.searchsorted(ball.frames, frame)
                        far.append(np.hypot(one.x[his] - ball.x[its], one.y[his] - ball.y[its]))
        for number in passes.index[passes["type"] == "shot"]:
            calculated = numbered[passes.loc[number, "event"]].get("CalculatedFrame")
            if calculated:
                begins = 10_000 if period == first else 100_000  # where DFL begins to count
                shots.append(moved[number] - recording.begins[period] + begins - int(calculated))
    return {
        "events written": " and ".join(f"{abs(one):.1f} s {'late' if one > 0 else 'early'}" for one in late),
        "ball at a pass": f"{np.median(before):.1f} m, moved {np.median(after):.1f} m",
        "shots": f"{np.median(np.abs(shots)) / FPS:.1f} s off" if shots else "-",
    }


def main():
    warnings.simplefilter("always")
    here = [name for name in BUNDESLIGA if is_here(name)]
    if not here:
        raise SystemExit("No Bundesliga match is here yet. This command gets them: python get_data.py bundesliga")
    columns = {}
    for name in here:
        print(f"{name}: {BUNDESLIGA[name]}", flush=True)
        path, = paths(name)
        match, events, recording = load_match(path), dfl_events.load_events(path), unpack(path)
        columns[name] = (the_facts(name, match, events, recording) | the_rules(match, path)
                         | the_event_clock(recording))
    print()
    print(pd.DataFrame(columns).to_string())
    wrong = [f"{name} {what}" for name, answers in columns.items()
             for what, answer in answers.items() if answer.endswith("NO")]
    print("\nLook at this first: " + ", ".join(wrong) if wrong else "\nEverything that has to be right is right.")


if __name__ == "__main__":
    main()
