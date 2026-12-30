"""Day 30: when does a team change, and what? The changes of real matches.

    python checks/plot_changes.py            the first sample match
    python checks/plot_changes.py J03WPY     any other match (matches.py), or several

Printed: how many players go to another place (changes.py), and with how many of these moves something happens within a
minute: a goal, a substitution, a red card or the end of a long stoppage. The rule knows nothing about any of these. How
many would it be if the moves were somewhere else in the same half?

Figure 1 (day30_moves.png): the players who go to another place. Top: where they stood, and where they stand then.
Bottom: what the system sees of it, one value per minute, and the line with the step.

    python checks/plot_changes.py 40

also asks how good the rule is, with 40 matches of each kind made of every match that is in data/raw (plot_lasting.py
has tested the count in the same way):

  - the match is shuffled, so that nothing can have changed. How often is there a change? At the end of the half, and
    when a live match asks after every minute.
  - then something changes at a known minute: one team begins to play in another way, or one player goes to another
    place. How often is that found, and how soon?

Figure 2 (day30_known_changes.png): small changes of a team, found by the count of lasting.py and by changes.py; and how
far a player has to go until it is seen. With 40 this takes about four minutes for every match. Changes that come little
by little have a check of their own: plot_slow.py.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from plot_lasting import CHANGES, FROM, from_then_on, in_another_way, measure, what_to_do

from prometheus.changes import (KINDS, metric_changes, metric_series, place_steps, player_moves, player_series,
                                remembered, team_changes)
from prometheus.display import called, move_in_words
from prometheus.drawing import draw_places, save, show
from prometheus.lasting import PHASES
from prometheus.match_context import context_events
from prometheus.matches import load
from prometheus.phases import play_state
from prometheus.places import FROM_CENTRE
from prometheus.possession import team_in_possession
from prometheus.schema import TEAMS, attack_direction
from prometheus.shuffle import shuffled, shuffled_minutes
from prometheus.steps import SHORTEST

SEED = 30
EVENTS = ("goal", "substitution", "red_card", "player_off", "long_stoppage")
MOST = 4                     # moves in figure 1: the clearest ones
CENTRE = -8                  # where on the pitch the centre of the team is drawn, in meters
AFTER = (5, 10, 17)          # minutes after a known change
NEAR = 5                     # minutes: a step that is farther from a known change is another one
FAR = (4, 6, 8, 10, 12, 16)  # meters that a player goes
PLAYS = 40                   # minutes of the first half: only players who are there for so long
# How many known changes the count calls lasting within 17 minutes, in %: plot_lasting.py 40, with all seven matches
COUNTED = {"the whole team plays 5 m deeper": 96, "the back four plays 4 m deeper": 82,
           "the whole team plays 3 m deeper": 35, "one forward drops 12 m into midfield": 13}
WITH, WITHOUT, FOUND, COUNT = "#3f9bbf", "#08306b", "#d95f02", "#b0b0b0"


def tables(series, minute=np.inf):
    """The two arguments of changes.py, {team: {phase: table}} and {(team, phase): rows}, up to this minute."""
    phases, seen = {}, {}
    for (team, phase), (table, rows) in series.items():
        phases.setdefault(team, {})[phase] = table[table["timestamp"] <= 60 * minute]
        seen[team, phase] = rows[rows["timestamp"] <= 60 * minute]
    return phases, seen


def within_a_minute(moves, context, lengths):
    """For every move: does something happen within a minute of it, and how likely would that be at any other time?"""
    known, chance = [], []
    for one in moves.itertuples():
        when = context.loc[context["kind"].isin(EVENTS) & (context["period"] == one.period), "timestamp"] / 60
        begins = np.arange(3, lengths[one.period] - 3 - (one.latest - one.earliest))
        there = [((when >= begin - 1) & (when <= begin + one.latest - one.earliest + 1)).any() for begin in begins]
        known.append(((when >= one.earliest - 1) & (when <= one.latest + 1)).any())
        chance.append(np.mean(there))
    return known, chance


# ---------------------------------------------------------------- how good is the rule?

def changes_in(series):
    """Who changes in this match, at the end of a half and at any time: two sets of "team", "game" and "player"."""
    at_the_end, live = set(), set()
    for team in TEAMS:
        split, rows = ({phase: series[team, phase][part] for phase in PHASES} for part in (0, 1))
        before = {}
        for period, clock in split["with"].groupby("period")["timestamp"]:
            minutes = int(np.ceil(clock.max() / 60))
            metrics, players = metric_series(split, period), player_series(rows, period, minutes)
            for end in range(SHORTEST + 1, minutes + 1):
                now = {kind for kind in KINDS if (kind not in live or end == minutes)
                       and any(metric_changes(metric, *(part[:end] for part in metrics[metric]), before.get(metric))
                               for metric in KINDS[kind])}
                if "player" not in live or end == minutes:
                    if any(len(place_steps(values[:end], play[:end])) for values, play in players.values()):
                        now.add("player")
                live |= now
            at_the_end |= now
            before = {metric: remembered(*one) for metric, one in metrics.items()}
    return at_the_end, live


def false_changes(series, times, rng):
    """In shuffled matches nothing can have changed. Who does in them? {how they are shuffled: changes_in()}"""
    return {"every spell with the ball alone":
            [changes_in({key: shuffled(*one, rng) for key, one in series.items()}) for _ in range(times)],
            "blocks of 2 minutes, both teams together":
            [changes_in(shuffled_minutes(series, rng)) for _ in range(times)]}


def when_found(steps_until, begin):
    """Is a change after `begin` minutes found? One answer for each of AFTER. Then, when the half is over: how far off
    its moment is, and is the true one between `earliest` and `latest`? NaN: it is not found.

    steps_until: minute -> the changes that are known by then
    """
    answers = []
    for after in (*AFTER, np.inf):
        steps = steps_until(begin + after)
        off = (steps["minute"] - begin).abs()
        answers.append((off <= NEAR).any())
    if not answers.pop():
        return [*answers, np.nan, np.nan]
    nearest = steps.loc[off.idxmin()]
    return [*answers, off.min(), nearest["earliest"] <= begin <= nearest["latest"]]


def known_changes(match, owner, state, series, times, rng):
    """One team begins to play in another way: {name: rows of when_found()}, one row for every match."""
    direction, found = {team: attack_direction(match, team) for team in TEAMS}, {name: [] for name in CHANGES}
    for team in TEAMS:
        usual = {key: one for key, one in series.items() if key[0] == team}
        for name, meters in CHANGES.items():
            changed = measure(in_another_way(match, team, direction[team], meters), owner, state, [team])
            for key, (table, _) in changed.items():  # the ball stays where it was, so this one does not count
                table["ball_distance"] = usual[key][0]["ball_distance"]
            for _ in range(times // 2):
                begin = rng.integers(FROM[0], FROM[1] + 1)
                half = from_then_on(usual, changed, begin, 100, rng)

                def steps_until(minute):
                    return team_changes(tables(half, minute)[0]).query("kind == 'team'")

                found[name].append(when_found(steps_until, begin))
    return found


def known_moves(series, times, rng):
    """One player goes so many meters somewhere else: {meters: rows of when_found()}, one row for every match."""
    found = {meters: [] for meters in FAR}
    for number in range(times):
        team = TEAMS[number % 2]
        half = {phase: shuffled(*series[team, phase], rng)[1] for phase in PHASES}
        minutes = int(np.ceil(max(rows.loc[rows["period"] == 1, "timestamp"].max() for rows in half.values()) / 60))
        players = [(values, play) for values, play in player_series(half, 1, minutes).values()
                   if (play > 0).any(axis=1).sum() >= PLAYS]
        values, play = players[rng.integers(len(players))]
        begin, angle = rng.integers(FROM[0], FROM[1] + 1), rng.uniform(0, 2 * np.pi)
        for meters in FAR:
            moved = values.copy()
            moved[begin:] += meters * np.array([np.cos(angle), np.sin(angle)] * 2)

            def steps_until(minute):
                end = int(min(minute, minutes))
                return place_steps(moved[:end], play[:end])

            found[meters].append(when_found(steps_until, begin))
    return found


def print_tests(false, known, moved):
    print("\nNothing can have changed. Who does anyway, at the end of a half, and when a live match asks after every "
          "minute?")
    names = {"a team plays in another way": {"team"}, "the game is played in another place": {"game"},
             "a player goes to another place": {"player"}, "any of them": {"team", "game", "player"}}
    for how, seen in false.items():
        print(f"  {how}, {len(seen)} matches:")
        for name, who in names.items():
            print(f"    {name:36}" + "".join(f"{sum(bool(who & one) for one in when):5}" for when in zip(*seen)))
    print(f"Something changes at a known minute. Found after {', '.join(map(str, AFTER))} minutes, and at the end of "
          "the half. Its moment\nis then so far off (half of them, 9 of 10), and so often the true one is among the "
          "possible ones:")
    for name, rows in [*known.items(), *((f"a player goes {meters} m somewhere else", rows)
                                         for meters, rows in moved.items())]:
        *soon, off, inside = np.array(rows, dtype=float).T
        there = ~np.isnan(off)
        exact = (f"   {np.median(off[there]):.0f} and {np.quantile(off[there], 0.9):.0f} min, "
                 f"{inside[there].mean():.0%}") if there.any() else ""
        print(f"  {name:38}" + "".join(f"{one.mean():6.0%}" for one in (*soon, there)) + exact)


# ---------------------------------------------------------------- the figures

def stands_then(seen, move):
    """Where his teammates and he stand after a move, without the ball: name -> (ahead, left). When somebody is replaced
    later, only the one who plays longer."""
    rows = seen[move.team, "without"]
    late = rows[(rows["period"] == move.period) & (rows["timestamp"] > 60 * move.minute)]
    ten = late["player_id"].value_counts().index[:10]
    return late[late["player_id"].isin(ten)].groupby("player_id")[FROM_CENTRE].mean()


def draw_move(axes, seen, moves, move, minutes, club):
    """One move of a player. moves: all of them, for the teammates who go somewhere else at the same time."""
    pitch, ax = axes
    his_team = moves[(moves["team"] == move.team) & (moves["period"] == move.period)]
    others = his_team[(his_team["minute"] - move.minute).abs() <= 3]
    spots = stands_then(seen, move)
    for one in others.itertuples():
        spots.loc[one.player_id] = one.now_ahead, one.now_left
    places = pd.DataFrame({"x": spots["ahead"] + CENTRE, "y": spots["left"]})
    arrows = [((one.was_ahead + CENTRE, one.was_left), (one.now_ahead + CENTRE, one.now_left))
              for one in others.itertuples()]
    draw_places(pitch, places, move.team, list(others["player_id"]), arrows)
    pitch.set(xlim=(-42, 32), xticks=[], yticks=[], xlabel="", ylabel="")
    pitch.set_title(f"{club}, period {move.period}, {move.minute}:00\n{called(move.player_id)} goes "
                    f"{move_in_words(move)}", loc="left", fontsize=12.5)

    side = int(abs(move.now_left - move.was_left) > abs(move.now_ahead - move.was_ahead))  # 0: ahead, 1: to the left
    values, play = player_series({phase: seen[move.team, phase] for phase in PHASES}, move.period, minutes)[
        move.player_id]
    borders = [0, *his_team.loc[his_team["player_id"] == move.player_id, "minute"], minutes]
    for column, phase, color in ((side, PHASES[0], WITH), (2 + side, PHASES[1], WITHOUT)):
        own, weight = values[:, column], play[:, column]
        ax.scatter(np.arange(minutes) + 0.5, own, s=10 + 150 * weight, color=color, alpha=0.65, linewidth=0, zorder=2,
                   label=f"{phase} the ball")
        for a, b in zip(borders, borders[1:]):
            if weight[a:b].sum():
                level = np.nansum(own[a:b] * weight[a:b]) / weight[a:b].sum()
                ax.plot([a, b], [level, level], color=color, linewidth=3, zorder=3)
    ax.axvspan(move.earliest, move.latest, color=FOUND, alpha=0.18, linewidth=0, zorder=0)
    ax.axvline(move.minute, color=FOUND, linewidth=2.5, zorder=1)
    ax.set(xlim=(0, minutes), xlabel="Period clock (min)")
    ax.set_ylabel(("ahead of" if side == 0 else "to the left of") + " the centre of the team (m)", fontsize=11)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)


def draw_moves(seen, moves, lengths, clubs):
    """Figure 1: the clearest moves of a match, in time order."""
    chosen = moves.loc[sorted(moves["strength"].nlargest(MOST).index)]
    fig, axes = plt.subplots(2, len(chosen), figsize=(max(5.4 * len(chosen), 10) + 0.6, 8.9), layout="constrained",
                             squeeze=False, height_ratios=[1.35, 1])
    for column, move in zip(axes.T, chosen.itertuples()):
        draw_move(column, seen, moves, move, lengths[move.period], clubs.get(move.team, move.team))
    handles, labels = axes[1, 0].get_legend_handles_labels()
    handles += [plt.Line2D([], [], color=FOUND, linewidth=2.5)]
    fig.legend(handles=handles, labels=[f"{label}, one dot per minute" for label in labels] + ["when he moves"],
               loc="outside lower center", ncols=3, fontsize=12)
    fig.suptitle("Who goes to another place, and when?\nFound from the positions alone, without knowing about "
                 "substitutions or goals", fontsize=15)
    return fig


def draw_known_changes(known, moved):
    """Figure 2: which known changes of a team are found, by the count and by the steps, and which moves of a player."""
    fig, (ax, far) = plt.subplots(1, 2, figsize=(16, 5.6), layout="constrained", width_ratios=[1.35, 1])
    names, late = list(known), len(AFTER) - 1
    place = np.arange(len(names))
    for shift, shares, color, label in ((-0.2, [COUNTED[name] for name in names], COUNT,
                                         "by the count of 9 answers \"not as usual\" (lasting.py)"),
                                        (0.2, [100 * np.mean([row[late] for row in known[name]]) for name in names],
                                         WITHOUT, "by the line through every metric (changes.py)")):
        bars = ax.barh(place + shift, shares, height=0.36, color=color, label=label)
        ax.bar_label(bars, fmt="%.0f%%", padding=5, fontsize=12.5)
    ax.set_yticks(place, names, fontsize=12.5)
    ax.invert_yaxis()
    ax.set(xlim=(0, 108), xlabel=f"found within {AFTER[late]} minutes (% of the matches)")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=11.5, loc="upper center", bbox_to_anchor=(0.4, -0.14), ncols=2)
    ax.set_title("One team begins to play in another way", loc="left", fontsize=13.5)

    for number, (after, color) in enumerate(zip(AFTER, ("#9ecae1", WITH, WITHOUT))):
        shares = [100 * np.mean([row[number] for row in rows]) for rows in moved.values()]
        far.plot(list(moved), shares, "o-", color=color, linewidth=2.5, markersize=8, clip_on=False, zorder=3,
                 label=f"after {after} minutes")
    far.set(xlabel="how far he goes (m)", ylabel="found (% of the matches)", ylim=(0, 100), xticks=list(moved))
    far.grid(alpha=0.3)
    far.legend(fontsize=11.5, loc="upper left")
    far.set_title("One player goes to another place in his team", loc="left", fontsize=13.5)
    for one in (ax, far):
        one.spines[["top", "right"]].set_visible(False)
    return fig


if __name__ == "__main__":
    names, times = what_to_do(sys.argv[1:])
    if not sys.argv[1:]:
        names = names[:1]
    tests, there, by_chance = ({}, {}, {}), [], []
    for name in names:
        print(f"\n{name}: measuring both teams...", flush=True)
        _, match, events, clubs, _ = load(name)
        owner, state = team_in_possession(match), play_state(match)
        series = measure(match, owner, state)
        phases, seen = tables(series)
        moves, changes = player_moves(seen, phases), team_changes(phases)
        lengths = {period: int(np.ceil(clock.max() / 60)) for period, clock in
                   phases["home"]["with"].groupby("period")["timestamp"]}
        context = context_events(match, events, state)
        near, chance = within_a_minute(moves, context, lengths)
        there, by_chance = there + near, by_chance + chance
        print(f"  {len(moves)} times a player goes to another place, {len(changes)} times a team changes in a metric")
        if len(moves):
            save(draw_moves(seen, moves, lengths, clubs),
                 f"day30_moves{'' if name == 'Sample_Game_1' else '_' + name}.png")
        if times:
            rng = np.random.default_rng(SEED)
            for all_matches, one in zip(tests, (false_changes(series, times, rng), known_changes(
                    match, owner, state, series, times, rng), known_moves(series, times, rng))):
                for key, rows in one.items():
                    all_matches.setdefault(key, []).extend(rows)
    if there:
        print(f"\nWithin a minute of {sum(there)} of these {len(there)} moves there is a goal, a substitution, a red "
              "card or the end of a long\nstoppage. If they were anywhere else in the same halves, it would be "
              f"{sum(by_chance):.1f}.")
    if times:
        print_tests(*tests)
        save(draw_known_changes(*tests[1:]), "day30_known_changes.png")
    show()
