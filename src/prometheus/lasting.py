"""Does it last? A change that stays, or some minutes that mean nothing (Day 26).

Once per minute deviation.py asks: does the team still play as usual, with the ball and without it? One "no" means
little. When nothing changes, 1 answer in 20 is a "no", too. And it often stays for some minutes, because two answers
in a row share four of their five minutes. So the answers are counted:

  1. Every "not as usual" is a point. A minute can give two: one with the ball and one without it.
  2. Only new play counts. While the game is stopped the answer stays the same, and that proves nothing.
  3. As soon as the team has a usual minute again, the count goes back to 0: that was temporary.
  4. With LASTS points it is hardly a coincidence any more: the change is lasting.

Every answer has a reason, and there are two kinds of them (deviation.WHERE and HOW). Each has a count of its own:

  "team"  the team plays in another way
  "game"  the game is played in another place, and the team is where the game is

  count_points()  the count of a team at every moment
  episodes()      every time a team was not as usual: from when to when, and whether it lasted
  reasons_for()   why, in words
"""
import pandas as pd

from prometheus.deviation import HOW, WHERE, typical
from prometheus.display import reason

# In 1 of 36 shuffled matches, in which nothing can have changed, a change of a team seems to last. With 8 points it
# would be 1 of 23, and with 10 real changes are known later (Day 27, seven matches; checks/plot_lasting.py).
LASTS = 9  # points

REASONS = {"team": [part for parts in HOW.values() for part in parts],
           "game": [part for parts in WHERE.values() for part in parts]}
WORDS = {"team": "the team plays in another way", "game": "the game is played in another place"}
PHASES = ["with", "without"]


def count_points(scores, team, kind):
    """The count of a team through the match: one row per moment of deviation(), its index is the frame.

    scores: {(team, phase): table} from deviation(), at the same moments with and without the ball
    kind:   "team" or "game"

      period, timestamp  the moment
      with, without      True when the team is not as usual there, for a reason of this kind
      points             the count so far
      episode            a number that changes whenever the count goes back to 0
      no_decision        why there is no answer, neither with the ball nor without it. Then the count waits

    It only looks back, so a live match gives the same numbers.
    """
    moments = {phase: scores[team, phase] for phase in PHASES}
    count = moments["with"][["period", "timestamp"]].copy()
    for phase, answers in moments.items():
        count[phase] = (answers["score"] > 1) & answers["what"].isin(REASONS[kind])
    silent = moments["with"]["score"].isna() & moments["without"]["score"].isna()
    usual = ~silent & ~count[PHASES].any(axis=1)
    count["episode"] = (usual | (count["period"] != count["period"].shift())).cumsum()

    points = 0
    for phase, answers in moments.items():
        newest = (answers["timestamp"] - answers["age"]).round(3)  # when the newest play behind an answer was
        counted = pd.DataFrame({"episode": count["episode"], "newest": newest})[count[phase]].duplicated()
        points = points + (count[phase] & ~counted.reindex(count.index, fill_value=False)).astype(int)
    count["points"] = points.groupby(count["episode"]).cumsum()
    count["no_decision"] = moments["with"]["no_decision"].where(silent)
    return count[["period", "timestamp", *PHASES, "points", "episode", "no_decision"]]


def episodes(scores):
    """Every time a team was not as usual: one row for each, in time order.

    scores: {(team, phase): table} from deviation(), both phases of every team that is asked for

      team, kind     whose it is, and "team" or "game"
      period         the half
      begin, end     its first and its last moment, in seconds of the period clock. The average behind the first one
                     covers the minutes before it: the change itself lies there
      points         the count at the end
      verdict        "lasting"; "temporary" when the team had a usual minute before that; or "open" when the half was
                     over (or a live match has not come further yet) before one of the two was known
      known          the moment at which it was known to be lasting
      with, without  the moment that describes it best in each phase: its frame, to look it up in the scores.
                     Empty when the team was as usual in this phase
    """
    rows = []
    for team in dict.fromkeys(team for team, _ in scores):
        for kind in REASONS:
            count = count_points(scores, team, kind)
            for number, run in count[count["points"] > 0].groupby("episode"):
                last = run[run[PHASES].any(axis=1)].iloc[-1]
                enough = run.loc[run["points"] >= LASTS, "timestamp"]
                goes_on = count.loc[count["episode"] == number + 1, "period"].eq(last["period"]).any()
                row = {"team": team, "kind": kind, "period": last["period"], "begin": run["timestamp"].iloc[0],
                       "end": last["timestamp"], "points": last["points"], "known": enough.min(),
                       "verdict": "lasting" if len(enough) else "temporary" if goes_on else "open"}
                for phase in PHASES:
                    if run[phase].any():
                        row[phase] = typical(scores[team, phase].loc[run.index[run[phase]]]).name
                rows.append(row)
    columns = ["team", "kind", "period", "begin", "end", "points", "verdict", "known", *PHASES]
    kinds = {"period": int, "points": int, "known": float, "with": "Int64", "without": "Int64"}
    return pd.DataFrame(rows, columns=columns).astype(kinds).sort_values(["period", "begin"], kind="stable",
                                                                         ignore_index=True)


def reasons_for(episode, scores):
    """The reasons for a row of episodes() in words: {"with": "The ten places: moved by 7.8 m", ...}."""
    return {phase: reason(scores[episode["team"], phase].loc[episode[phase]])
            for phase in PHASES if pd.notna(episode[phase])}
