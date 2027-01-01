"""Prometheus - entry point: one command runs the whole pipeline.

    python main.py           the first sample match
    python main.py 2         the second one
    python main.py J03WOH    a match of the German Bundesliga (get_data.py gets them)

Load the match and its events, check both, measure both teams in every frame,
tell who has the ball and when the game is stopped, compare each team with and
without the ball in open play, find its average places and who stands there,
learn what is normal for it, compare its places with the earlier matches of the
same club, tell how far from its normal it is through the match and how sure that
is, list what happens around the game (goals, substitutions, cards), and put
everything that changes into one list: when, who, from what to what, how sure that
is, and when a live match has known it, and at which times it could not see a change.
All of that is saved as one record (reports/), and the list is printed from it. The
next step, a report that can be read, will only need this file. Then follow the shape
of the teams in the seconds after the ball changes hands, and count passes, shots and
goals.
"""
import math
import sys
import time

import pandas as pd

from prometheus.change_list import FALSE_ALARMS, all_changes
from prometheus.confidence import LEVELS
from prometheus.deviation import MINUTES, common_state, deviation, farthest, whole_halves
from prometheus.display import NAMES, called, in_words, mmss
from prometheus.earlier import ANOTHER, earlier_matches, whole_match
from prometheus.event_metrics import half_totals, pressing
from prometheus.event_windows import around, average, change
from prometheus.evidence import make_record
from prometheus.half_time import new_places
from prometheus.lasting import PHASES, WORDS
from prometheus.match_context import context_events, score_state
from prometheus.matches import find, load
from prometheus.normal_profile import START, compare, match_normals, normal_range, places_apart, save_normals
from prometheus.phases import balls_won, phase_tables, play_state, turnovers
from prometheus.places import average_places, changed_places, find_places, looks, places_moved
from prometheus.possession import team_in_possession
from prometheus.record import save_record
from prometheus.schema import BALL, TEAMS, attack_direction, turn, validate, validate_events
from prometheus.shape import OWN_GOAL_X
from prometheus.sight import sight
from prometheus.team_metrics import match_metrics
from prometheus.time_windows import PHASE_COVERAGE, frames_in, window_means
from prometheus.zones import THIRDS, zone_shares, zones

SUMMARY = {  # column -> name in the printed table
    "line_height": "Back line from own goal line (m)",
    "line_opp_gap": "Back line to opponents' centre (m)",
    "def_mid_gap": "Back line to midfield (m)",
    "mid_att_gap": "Midfield to attack (m)",
    "depth": "Depth (m)",
    "width": "Width (m)",
    "stretch_index": "Stretch index (m)",
    "hull_area": "Hull area (m2)",
    "gk_depth": "Goalkeeper from own goal line (m)",
    "ball_depth": "Ball from own goal line (m)",
    "ball_distance": "Nearest player to the ball (m)",
}
PARTS = {**SUMMARY,  # what the deviation score looks at
         "centroid_x": "Centre of the team from halfway line (m)",
         "centroid_y": "Centre of the team to its left (m)",
         "places": "The ten places, how far away (m)"}
SOON = 5               # seconds: the "five-second rule" of many coaches, lose the ball and win it straight back
LATER = [2, SOON, 10]  # seconds after the ball changes hands
FOLLOWED = ["width", "line_height", "ball_depth"]
ENOUGH = 2             # minutes: an average over less than this tells more about the moment than about the team
EVENT_SUMMARY = {
    "passes": "Passes",
    "pass_accuracy": "Passes completed (%)",
    "shots": "Shots",
    "shots_on_target": "Shots on target",
    "goals": "Goals",
}


def describe(match, clubs):
    """Print who plays, how long each half is, how often the ball is visible, who the goalkeepers are, and what nobody
    measured."""
    if clubs:
        print(f"  home: {clubs['home']}, away: {clubs['away']}")
    for period, rows in match.groupby("period"):
        ball = rows[rows["team"] == BALL]  # one ball row per frame
        print(f"  period {period}: {mmss(rows['timestamp'].max())}, {len(ball):,} frames, "
              f"ball visible in {ball['is_visible'].mean():.0%} of them")
    keepers = match[match["is_goalkeeper"]]
    names = {team: keepers.loc[keepers["team"] == team, "player_id"].unique() for team in TEAMS}
    print("  goalkeepers: " + ", ".join(f"{team} {' and '.join(map(called, names[team]))}" for team in TEAMS))
    players = match[match["team"] != BALL]
    print(f"  {(players['confidence'] < 1).mean():.1%} of the player positions were not measured but filled in; "
          f"the longer gaps, {(~players['is_visible']).mean():.1%}, are not used")


def describe_play(state, owner, table):
    """Print how much of each half is really played, and who has the ball in open play."""
    for period, labels in state.groupby(table["period"]):
        minutes = labels.value_counts() / frames_in(table, 1)
        has_ball = owner[labels.index[labels == "open play"]].value_counts(normalize=True)
        print(f"  period {period}: open play {minutes.get('open play', 0):.1f} min "
              f"(home has the ball in {has_ball.get('home', 0):.0%} of it), "
              f"set pieces {minutes.get('set piece', 0):.1f} min, stopped {minutes.get('stopped', 0):.1f} min")


def phase_averages(phases):
    """One table for one team: the average of every metric with and without the ball, in each half."""
    return pd.DataFrame({f"{phase} P{period}": rows[list(SUMMARY)].mean()
                         for phase, table in phases.items()
                         for period, rows in table.groupby("period")}).rename(index=SUMMARY)


def place_table(average):
    """One table for one team: its places in each half, and who stands there most. average: per period and place."""
    columns = {}
    for period, places in average.groupby(level="period"):
        places = places.droplevel("period")
        columns[f"ahead P{period}"], columns[f"left P{period}"] = places["ahead"].round(1), places["left"].round(1)
        columns[f"stands there P{period}"] = [f"{player} {share:.0%}" for player, share
                                              in zip(places["player_id"], places["share"])]
    return pd.DataFrame(columns)


def normal_table(normals, phases, team, minutes):
    """One table for one team: what is normal in each half +/- how far an average of the last `minutes` may be from it.

    normals: from match_normals(), phases: from phase_tables()
    """
    columns = {}
    for (whose, phase, period), normal in normals.items():
        if whose == team:
            around = normal_range(normal, phase, phases[team][phase], minutes)
            columns[f"{phase} P{period}"] = [f"{normal.average[metric]:.1f} +/- {around[metric]:.1f}"
                                             for metric in SUMMARY]
    return pd.DataFrame(columns, index=list(SUMMARY.values()))


def print_earlier_matches(name, clubs, remembered):
    """Print whether each club stands as in its matches before this one, if there are any. remembered: match_normals()"""
    before = {team: earlier_matches(name, club, whole_match(remembered, team)) for team, club in clubs.items()}
    if not any(map(len, before.values())):
        return
    print("\nDoes a team stand as in its earlier matches? How far its ten places without the ball are from there on "
          f"average.\nWith {ANOTHER} m or more it is mostly another formation:")
    for team, matches in before.items():
        if len(matches):
            print(f"  {team}, {clubs[team]}")
        for one in matches.itertuples():
            print(f"    {one.match}: " + (f"not measured yet, this does it: python main.py {one.match}"
                                          if pd.isna(one.apart) else f"{one.apart:.1f} m, against {one.against}"))


def farthest_moments(scores):
    """One row for each team, phase and half: how often it is outside of its normal, and when it is farthest away.

    scores: {(team, phase): table} from deviation()
    """
    rows = {}
    for (team, phase), moments in scores.items():
        for period, half in moments.dropna(subset=["score"]).groupby("period"):
            most = half.loc[half["score"].idxmax()]
            rows[f"{team} {phase} the ball, P{period}"] = {
                "outside": f"{(half['score'] > 1).sum()} of {len(half)}", "farthest": f"{most['score']:.1f}",
                "at": mmss(most["timestamp"]), "because of": PARTS[most["what"]],
                "it is": f"{most['now']:.1f}", "normal": f"{most['normal']:.1f}"}
    return pd.DataFrame.from_dict(rows, orient="index")


def print_confidence(scores):
    """Print how sure the answers of deviation() are, and why there is none at the other moments."""
    every = pd.concat(scores.values())
    sure = every["confidence"].value_counts().reindex(list(LEVELS), fill_value=0)
    print("How sure is that? Confidence " + ", ".join(f"{name} {count}" for name, count in sure.items())
          + f"; no decision {every['no_decision'].notna().sum()} ("
          + ", ".join(f"{why} {count}" for why, count in every["no_decision"].value_counts().items()) + ")")


def clock_in_words(minute):
    """17 -> "17:00", 35.5 -> "35:30"."""
    return f"{int(minute)}:{'30' if minute % 1 else '00'}"


def facts_about(entry, about):
    """What is said about one thing in a change of a record: "places", "metric", "players" or "count" (record.py)."""
    return [fact for fact in entry["facts"] if fact["about"] == about]


def when_in_words(entry, minutes):
    """When a change was, and how sure that is: "period 2, 17:00 (possible from 16:00 to 18:00)".

    entry: one of the changes of a record, minutes: how long this half is
    """
    half, metrics = f"period {entry['period']}, ", facts_about(entry, "metric")
    moves = [move for fact in facts_about(entry, "players") for move in fact["moves"]]
    pace = metrics[0]["pace"] if metrics and not moves else None
    if entry["latest"] == 0:  # that is before the first minute, and only the second half has something before it
        return "at half-time"
    if pace == "little by little":
        begin, end = metrics[0]["begin"], metrics[0]["end"]
        return half + f"{pace} from about {begin}:00 to " + ("the end" if end >= minutes else f"{end}:00")
    if not moves and not metrics:  # only the count has seen it
        return half + f"between {clock_in_words(entry['earliest'])} and {clock_in_words(entry['latest'])}"
    if len(moves) > 1 and entry["earliest"] < entry["latest"]:
        return half + f"{entry['earliest']}:00 to {entry['latest']}:00"
    one, = (moves or metrics)[:1]
    doubt = f" (possible from {math.floor(one['earliest'])}:00 to {math.ceil(one['latest'])}:00)"
    return half + clock_in_words(one["minute"]) + (doubt if one["earliest"] < one["latest"] else "") + {
        None: "", "": ", suddenly or little by little"}.get(pace, f", {pace}")


def what_in_words(entry):
    """What has changed, one line for each part of it. The first one goes on in the line that says when it was."""
    moves = [move for fact in facts_about(entry, "players") for move in fact["moves"]]
    said = [f"{one['player']} goes {one['words']}" for one in moves]
    places = facts_about(entry, "places")
    if entry["kind"] == "players":
        if len(moves) == 1:
            return said
        lines = [f"{len(moves)} players go to another place"]
    elif entry["kind"] == "both":
        lines = [f"the teams play {'farther apart' if entry['farther'] else 'closer together'}"]
    else:
        lines = ["the team stands in another way" if places else WORDS[entry["kind"]]]
    for one in places:
        lines.append("The ten places: moved by " + ", ".join(
            f"{one[phase]['moved']:.1f} m {words}" for phase, words in (("with", "with the ball"), ("without", "without it"))
            if one[phase]))
    for one in facts_about(entry, "metric"):
        levels = [f"{in_words(one['metric'], one[phase]['was'])} -> {in_words(one['metric'], one[phase]['now'])} "
                  f"{phase} the ball" for phase in PHASES if one[phase]]
        lines.append(f"{one['name']}{', ' + one['team'] if entry['kind'] == 'both' else ''}: {', '.join(levels)}"
                     + (f"; also {', '.join(NAMES[metric] for metric in one['also'])}" if one["also"] else ""))
    same_time = entry["earliest"] == entry["latest"] or not moves
    return lines + [words if same_time else f"{one['minute']}:00 {words}" for one, words in zip(moves, said)]


def seen_in_words(there):
    """When a change would be seen. there: [from which minute, to which one], or None, as in a record. Only the second half
    has something to compare with from the first minute on"""
    if there is None:
        return "no decision"
    begin, end = there
    return f"{'half-time' if begin == 0 else clock_in_words(begin)} to {clock_in_words(end)}"


def print_sight(halves, large):
    """Print at which times a change would be in the list. halves, large: of a record"""
    names = {"team": f"a team drops back by {large['team']} m",
             "home": f"a home player goes {large['player']} m somewhere else",
             "away": f"an away player goes {large['player']} m somewhere else"}
    rows = {text: [seen_in_words(half["would_see"][what]) for half in halves] for what, text in names.items()}
    rows["everybody in view"] = [f"{half['in_view']} of {half['play']} min of play" for half in halves]
    print(pd.DataFrame.from_dict(rows, orient="index", columns=[f"period {half['period']}" for half in halves]).to_string())


def print_list(changes, minutes):
    """Print every change of the match: when it was, or may have been, the score, what is different since then, what
    else happens at the same time, whether it lasts, how sure that is, and when a live match has known it.

    changes: of a record, minutes: {period: how long it is}
    """
    for number, entry in enumerate(changes, start=1):
        first, *more = what_in_words(entry)
        whose = "both teams" if entry["kind"] == "both" else entry["team"]
        print(f"{number:3}. {whose}, {when_in_words(entry, minutes[entry['period']])}, "
              f"at {entry['score']['home']}-{entry['score']['away']}: {first}")
        if entry["unseen_since"] is not None:
            more.append("or before that: in the first half nobody could have seen it"
                        + (f" after {entry['unseen_since']}:00" if entry["unseen_since"] else ""))
        if entry["same_time"]:
            more.append(f"at the same time: {'; '.join(entry['same_time'])}")
        for one in facts_about(entry, "count"):
            more.append(f"{one['team'] + ' is ' if entry['kind'] == 'both' else ''}not as usual from "
                        f"{mmss(60 * one['begin'])} to {mmss(60 * one['end'])}, {one['points']} points: "
                        + ("it lasts" if one["lasts"] else "but the half is over"))
        half = f"period {entry['period']}, " if entry["latest"] == 0 else ""
        more.append(f"confidence {entry['confidence']}, known at {half}{clock_in_words(entry['known'])}")
        print("".join(f"       {line}\n" for line in more), end="")
    if not changes:
        print("  nothing")


def half_time_changes(phases, seen, remembered, score):
    """One row for each team and phase: how far its second half is from the first one, and because of what.

    remembered: from match_normals(), score: from score_state()
    The last column is the same distance, but only for the time in which the team is ahead (or level, or behind,
    whatever both halves have most of). With less than ENOUGH minutes of play in one of the two there is no answer.
    """
    rows = {}
    for (team, phase), players in seen.items():
        table, state = phases[team][phase], score[f"{team}_state"]
        first, second = (remembered[team, phase, period] for period in (1, 2))
        distance, what = farthest(compare(second, first, phase))
        if what is None:
            rows[f"{team} {phase} the ball"] = {"distance": "-"}
            continue
        was, now = ((0, places_apart(second, first).mean()) if what == "places"
                    else (first.average[what], second.average[what]))
        common = common_state(table, state)
        same = whole_halves(table, players, state == common)
        enough = min(half.seconds for half in same.values()) >= 60 * ENOUGH
        rows[f"{team} {phase} the ball"] = {
            "distance": f"{distance:.1f}", "because of": PARTS[what], "P1": f"{was:.1f}", "P2": f"{now:.1f}",
            "at the same score": f"{farthest(compare(same[2], same[1], phase))[0]:.1f} ({common})" if enough else "-"}
    return pd.DataFrame.from_dict(rows, orient="index", columns=["distance", "because of", "P1", "P2",
                                                                 "at the same score"]).fillna("")


def reaction(table, balls):
    """How a team follows after the ball changes hands: the average at that moment, and the change since then.

    balls: the rows of turnovers() to look at. Each of them is compared with its own start, and
    only counts while the ball does not change hands again and the game goes on.
    """
    columns = ["that moment"] + [f"{seconds} s later" for seconds in LATER]
    if not len(balls):
        return pd.DataFrame("-", index=[SUMMARY[metric] for metric in FOLLOWED], columns=columns)
    windows = around(table, balls, FOLLOWED, 0, LATER[-1], balls["lasts"])
    start, since = average(windows).loc[0], average(change(windows)).loc[LATER]
    rows = {SUMMARY[metric]: [f"{start[metric]:.1f}"] + [f"{value:+.1f}" for value in since[metric]]
            for metric in FOLLOWED}
    rows["Balls that still count"] = [f"{count:.0f}" for count in (start["events"], *since["events"])]
    return pd.DataFrame.from_dict(rows, orient="index", columns=columns)


def pressure_by_score(table, score, state, phases):
    """One row per score, in time order: how long it lasts, and how near each team is to the ball of the opponents.

    With less than ENOUGH minutes without the ball there is no answer.
    """
    at, minute = [table["period"], score["home"], score["away"]], frames_in(table, 1)
    columns = {"lasts (min)": table.groupby(at).size() / minute,
               "open play (min)": (state == "open play").groupby(at).sum() / minute}
    for team, split in phases.items():
        distance = split["without"]["ball_distance"].groupby(at)
        columns[f"{team} (m)"] = distance.mean().where(distance.count() >= ENOUGH * minute)
    summary = pd.DataFrame(columns)
    summary.index = [f"{home}-{away} in period {period}" for period, home, away in summary.index]
    return summary


def event_totals(events):
    """One table for both teams: passes, shots and goals in each half."""
    summary = half_totals(events)[list(EVENT_SUMMARY)].round().astype(int).T.rename(index=EVENT_SUMMARY)
    summary.columns = [f"{team} P{period}" for team, period in summary.columns]
    return summary


def main(name):
    start = time.perf_counter()
    print(f"Loading {name}...", flush=True)
    _, match, events, clubs, exact = load(name)
    validate(match)
    print(f"Common data format OK: {len(match):,} rows")
    describe(match, clubs)
    validate_events(events)
    print(f"Common event format OK: {len(events):,} events")

    print("\nMeasuring both teams in every frame...", flush=True)
    tables = match_metrics(match)
    owner = team_in_possession(match)
    state = play_state(match)
    phases = phase_tables(tables, owner, state)
    score = score_state(events, tables["home"])
    direction = {team: attack_direction(match, team) for team in TEAMS}
    views = {team: turn(match, direction[team]) for team in TEAMS}
    seen = {(team, phase): looks(views[team], table, team)
            for team, split in phases.items() for phase, table in split.items()}

    print("How much of the match is played, from the positions alone:")
    describe_play(state, owner, tables["home"])

    print("\nOpen play, average with and without the ball in each half (P1, P2), each team in its own view:")
    for team in phases:
        print(phase_averages(phases[team]).round(1).rename_axis(columns=team).to_string())

    print("\nBack line without the ball, average of the last 5 minutes:")
    for team in phases:
        table = phases[team]["without"]
        line = window_means(table, ["line_height"], 5, PHASE_COVERAGE)["line_height"].dropna()
        for word, frame in (("highest", line.idxmax()), ("deepest", line.idxmin())) if len(line) else ():
            moment = table.loc[frame]
            print(f"  {team} {word}: {line[frame]:.1f} m from own goal line "
                  f"at period {int(moment['period'])}, {mmss(moment['timestamp'])}")

    print("\nAverage places without the ball in open play, in meters from the centre of the team (ahead of it, "
          "to its left),\nand who stands there most, first half (P1) and second half (P2):")
    elsewhere = {}  # the players who stand on another place in the second half
    for team in phases:
        moved = {}
        for phase in phases[team]:
            rows = seen[team, phase]
            stands = find_places(rows, rows["period"])
            average, both = average_places(stands, ["period"]), rows["period"].nunique() == 2
            moved[phase] = places_moved(average, 1, 2).mean() if both else math.nan
            if phase == "without":
                print(place_table(average).rename_axis(index=None, columns=team).to_string())
                elsewhere[team] = changed_places(stands, "period", 1, 2).index if both else ()
        print("  from P1 to P2 the ten places move by {without} on average, with the ball by {with}".format_map(
            {phase: "- (no answer)" if math.isnan(meters) else f"{meters:.1f} m" for phase, meters in moved.items()}))

    places = new_places(phases, seen)
    normals, remembered = match_normals(phases, seen, places)
    print(f"\nWhat is normal: learned from the first {START} minutes of each half, and the second half also remembers "
          "the first one.\n+/- = the normal range: when nothing changes, 19 of 20 averages of the last 5 minutes "
          "are within it:")
    for team in phases:
        print(normal_table(normals, phases, team, 5).rename_axis(columns=team).to_string())
    save_normals(f"profiles/{name}.json", name, remembered, clubs)
    print(f"Saved for later matches of these teams: profiles/{name}.json")
    print_earlier_matches(name, clubs, remembered)

    scores = {(team, phase): deviation(phases[team][phase], players, phase, new_places=places.get(team))
              for (team, phase), players in seen.items()}
    print(f"\nDoes a team still play as usual? Its last {MINUTES} minutes against its normal, once per minute. "
          "1 = the edge:\nwhen nothing changes, 19 of 20 moments are nearer than that. The first half has to learn "
          f"first, until {START + MINUTES}:00.")
    print(farthest_moments(scores).to_string())
    print_confidence(scores)

    print("\nWhat changes? Everything in one list: when, who, from what to what, and how sure that is. Known = the "
          "minute of the same\nhalf in which a live match says so for the first time. When nothing changes, 1 list "
          f"in {FALSE_ALARMS['any']} says something anyway:")
    context, won = context_events(match, events, state), balls_won(match, owner, state)
    record = make_record(name, clubs, all_changes(phases, seen, scores, context, places), sight(phases, seen), context,
                         phases, seen, scores, normals, remembered, events, won)
    save_record(f"reports/{name}.json", record)
    print_list(record["changes"], {half["period"]: half["minutes"] for half in record["halves"]})
    print("\nWhat could it see? A change is only in this list when there is enough to see before it and after it. At these "
          "times\nit would be in it in 9 of 10 matches. At all other times there is no decision:")
    print_sight(record["halves"], record["large_change"])
    print(f"Saved for the report, every change with the evidence for it: reports/{name}.json")

    print("\nWhat is different after half-time: the whole second half against the whole first one, 1 = the edge\n"
          f"(- = less than {ENOUGH} min of play at the same score, no answer):")
    print(half_time_changes(phases, seen, remembered, score).to_string())
    print("Players who stand on another place then, without the ball: "
          + "; ".join(f"{team} {', '.join(map(called, players)) or '-'}" for team, players in elsewhere.items()))

    print("\nWhere the ball is while a team has it in open play, % of the time (the team attacks to the right):")
    ball = match[match["team"] == BALL].set_index("frame")
    for team in phases:
        has_it = ball.loc[phases[team]["with"]["ball_depth"].dropna().index]
        shares = zone_shares(turn(has_it, direction[team]))
        print(shares.round().astype("Int64").rename_axis(index=None, columns=team).to_string(na_rep="-"))

    print("\nBalls won in open play:")
    for team in phases:
        place = turn(won[won["team"] == team], direction[team])
        thirds = zones(place)["third"].value_counts()
        print(f"  {team}: {len(place)} ({', '.join(f'{third} {thirds[third]}' for third in THIRDS)}), "
              + (f"on average {(place['x'] - OWN_GOAL_X).mean():.1f} m from own goal line" if len(place) else "-"))

    changes = turnovers(match, owner, state)
    print("\nThe ball changes hands in open play (a team had it for 3 s or longer, then the opponents get it):")
    for team in phases:
        lost = changes[changes["lost_by"] == team]
        soon = lost.loc[lost["lasts"] <= SOON, "then"].value_counts()
        back, stopped = soon.get("won back", 0), soon.get("stopped", 0)
        pressure = around(tables[team], lost, ["ball_distance"], 0, SOON, lost["lasts"]).groupby(level="event").mean()
        print(f"  {team} loses it {len(lost)} times; in the next {SOON} s it wins {back} back "
              f"({back / max(len(lost), 1):.0%}), {stopped} times the game is stopped, "
              f"nearest player to the ball {pressure['ball_distance'].mean():.1f} m")
    print("How the teams follow, average while the ball does not change hands again:")
    for team in phases:
        for what, side in (("loses", "lost_by"), ("wins", "won_by")):
            follows = reaction(tables[team], changes[changes[side] == team])
            print(follows.rename_axis(columns=f"{team} {what} the ball").to_string())

    print("\nPassing, shots and goals per half:")
    print(event_totals(events).to_string())

    print("\nPressing, first half -> second half, measured in two ways (both: smaller = harder):"
          + ("" if exact else "\n(PPDA has to know who had the ball 0.4 s before a tackle. The times of these events are "
                              "not that exact: no answer)"))
    for team in phases:
        ppda = pressing(turn(events, direction[team]), tables[team], owner, team)["ppda"]
        nearest = phases[team]["without"].groupby("period")["ball_distance"].mean()
        print(f"  {team}: opponents' passes per defensive action (PPDA) "
              + (f"{ppda.iloc[0]:.1f} -> {ppda.iloc[-1]:.1f}" if exact else "-")
              + f", nearest player to the ball {nearest.iloc[0]:.1f} -> {nearest.iloc[-1]:.1f} m")

    print("\nWhat happens around the game, with the score after it:")
    for event in record["events"]:
        print(f"  {event['score']['home']}-{event['score']['away']} at period {event['period']}, {event['clock']}: "
              f"{event['what']}")

    lasts = score["home_state"].value_counts() / frames_in(tables["home"], 1)
    print("Home is " + ", ".join(f"{word} for {lasts.get(word, 0):.1f} min" for word in ("ahead", "level", "behind")))

    print("\nNearest player to the ball while the opponents have it, at each score "
          f"(- = less than {ENOUGH} min of that, no answer):")
    print(pressure_by_score(tables["home"], score, state, phases).round(1).to_string(na_rep="-"))

    print(f"\nDone in {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    try:
        wanted = find(sys.argv[1] if len(sys.argv) > 1 else "1")
    except (ValueError, FileNotFoundError) as problem:
        sys.exit(str(problem))
    main(wanted)
