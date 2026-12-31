"""Day 33: does a change come alone? What else happens when a player goes to another place?

    python checks/plot_company.py            every open match that is in data/raw
    python checks/plot_company.py J03WPY     one of them, or several (matches.py)

Printed: how many of the moves that are clear without any help come in the minute of a goal, a substitution of the same
team, a red card or the end of a long stoppage (match_context.chances), and how many it would be if they were anywhere
else in the same halves. Then the moves that are only found because of their company. What changes at half-time is left
out here: that is a chance of its own (plot_list.py).

Figure 1 (day33_company.png): when players go to another place. And three times a teammate who moves with somebody else.

    python checks/plot_company.py 40

also asks what the company changes, with 40 matches of each kind made of every match that is in data/raw. They are
shuffled (shuffle.py), so that nothing can have changed in them, and asked after every minute like a live match:

  - how often does a player seem to go to another place, with the rule and without it?
  - beside a player who really moves: how many teammates seem to move by luck?
  - then somebody moves at a known time. At an event of this match, or at any time. How soon is it known?

Figure 2 (day33_sooner.png): the answers to the last question. With 40 this takes about three minutes for every match.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from plot_changes import CENTRE, stands_then, tables
from plot_lasting import measure, what_to_do

from prometheus.changes import (NEAR, PLAYER_PRICE, TEAMMATE_PRICE, average_of, moves_in_half, place_steps,
                                player_moves, player_series, since_last_step)
from prometheus.display import called, move_in_words
from prometheus.drawing import draw_places, save, show
from prometheus.lasting import PHASES
from prometheus.match_context import chances, circumstances, context_events
from prometheus.matches import BUNDESLIGA, METRICA, is_here, load
from prometheus.phases import play_state
from prometheus.possession import team_in_possession
from prometheus.schema import OPPONENT, TEAMS
from prometheus.shuffle import shuffled, shuffled_minutes
from prometheus.steps import SHORTEST

SEED = 33
ALONE = {what: PLAYER_PRICE for what in ("event", "beside", "half_time")}  # moves_in_half() as if nothing else mattered
FAR = 12                # meters: so far one player goes in the test
SWAP = (8, 25)          # meters between two players who swap their places
EARLY, LATE = 8, 12     # a known move has so many minutes before it, and so many after it
AFTER = 20              # minutes after it: how long to wait for an answer
CLOSE = 5               # minutes: a step that is farther from it is another one
SHOWN = 10              # minutes to each side of an event in figure 1
EXAMPLES = {("J03WPY", "home", 2, 44): "5 goes up front, and 31 drops back into his place",
            ("Sample_Game_2", "away", 2, 18): "19 and 26 swap the wings",
            ("Sample_Game_1", "away", 1, 40): "17 and 18 change sides, and 16 and 22 move with them"}
OLD, LIGHT, DARK, BESIDE = "#a0a0a0", "#3f9bbf", "#08306b", "#ff9d2e"


def halves_of(series):
    """Every half of both teams: (team, period, how many minutes it has, player_series(), what it remembers)."""
    for team in TEAMS:
        rows, before = {phase: series[team, phase][1] for phase in PHASES}, {}
        for period, clock in series[team, "with"][0].groupby("period")["timestamp"]:
            minutes = int(np.ceil(clock.max() / 60))
            players = player_series(rows, period, minutes)
            yield team, period, minutes, players, before
            before = since_last_step(players, moves_in_half(players, before=before, **ALONE))


def until(players, minute):
    """What a live match knows of player_series() after this minute."""
    return {player: (values[:minute], play[:minute]) for player, (values, play) in players.items()}


# ---------------------------------------------------------------- the real matches

def minutes_from(events, minute):
    """How many whole minutes after the nearest of these events a move comes. Minus: before it. None: no event.

    events: from chances(). Each of them stands there with the whole minutes before and after it
    """
    away = min((minute - event for event in events), key=abs, default=None)
    return away if away is None else int(away)


def around_events(moves, lengths, events_of):
    """For every move, how far it is from an event, and the same for all minutes at which it could have been.

    events_of: (team, period) -> the minutes from chances()
    """
    there, anywhere = [], []
    for one in moves.itertuples():
        events = events_of(one.team, one.period)
        there.append(minutes_from(events, one.minute))
        possible = [minutes_from(events, minute) for minute in range(SHORTEST, lengths[one.period] - SHORTEST + 1)]
        anywhere.append(pd.Series(possible, dtype=object).value_counts(normalize=True))
    return there, anywhere


def print_company(alone, moves, context):
    """The moves that are only found because of their company."""
    known = set(alone[["team", "player_id", "period"]].itertuples(index=False, name=None))
    for one in moves.itertuples():
        if (one.team, one.player_id, one.period) not in known:
            score, here = circumstances(context, one.period, one.minute)
            clear = alone[(alone["team"] == one.team) & (alone["period"] == one.period)
                          & ((alone["minute"] - one.minute).abs() <= NEAR)]["player_id"]
            beside = f"beside {' and '.join(map(called, clear))}" if len(clear) else f"in this minute: {'; '.join(here)}"
            print(f"  {one.team}, period {one.period}, {one.minute}:00, at {score}: {called(one.player_id)} goes "
                  f"{move_in_words(one)} ({beside})")


# ---------------------------------------------------------------- what does it change?

def false_moves(series, context, times, rng):
    """In shuffled matches nobody can have moved. {how they are shuffled: [does somebody seem to, at any time and at the
    end of the match? Everybody alone, and with the rule]}"""
    seen = {}
    for how, shuffle in (("every spell with the ball alone", lambda: {key: shuffled(*one, rng) for key, one in
                                                                      series.items()}),
                         ("blocks of 2 minutes, both teams together", lambda: shuffled_minutes(series, rng))):
        seen[how] = []
        for _ in range(times):
            row = np.zeros((2, 2), dtype=bool)  # alone or with the rule, at any time or at the end
            for team, period, minutes, players, before in halves_of(shuffle()):
                events = chances(context, team, period)
                for minute in range(SHORTEST, minutes + 1):
                    at_the_end, now = int(minute == minutes), until(players, minute)
                    # Company never makes a step dearer. So when nobody moves with the rule, nobody does alone.
                    if (not row[:, 0].all() or at_the_end) and moves_in_half(now, events, before=before):
                        row[1, [0, at_the_end]] = True
                        if moves_in_half(now, before=before, **ALONE):
                            row[0, [0, at_the_end]] = True
            seen[how].append(row.ravel())
    return seen


def beside_by_luck(series, moves, times, rng):
    """How many teammates seem to move with the ones who really do, when the match of the teammates is shuffled?"""
    count = 0
    for _ in range(times):
        for team, period, _, players, before in halves_of({key: shuffled(*one, rng) for key, one in series.items()}):
            clear = moves[(moves["team"] == team) & (moves["period"] == period)]
            company = {minute + near for minute in clear["minute"] for near in range(-NEAR, NEAR + 1)}
            for player, one in players.items():
                if company and player not in set(clear["player_id"]):
                    steps = place_steps(*one, offers=[(TEAMMATE_PRICE, company)], before=before.get(player))["minute"]
                    count += bool(company & set(steps))
    return count / times


def soon(players, who, begin, events, before, rule):
    """After how many minutes are all of these players known to have moved? NaN: not within AFTER."""
    for minute in range(int(np.ceil(begin)) + 1, int(begin + AFTER) + 1):
        moves = moves_in_half(until(players, minute), events, before=before, **rule)
        if all(player in moves and (abs(moves[player]["minute"] - begin) <= CLOSE).any() for player in who):
            return minute - begin
    return np.nan


def known_moves(series, context, lengths, times, rng):
    """Somebody moves at a known time: {(what, when): [soon() when everybody is alone, soon() with the rule]}."""
    found = {}
    for number in range(times):
        team = TEAMS[number % 2]
        dealt = {(team, phase): shuffled(*series[team, phase], rng) for phase in PHASES}
        for when in ("at an event", "at any time"):
            events_of = context[context["kind"].isin(["goal", "red_card", "long_stoppage"])
                                | ((context["kind"] == "substitution") & (context["team"] == team))]
            times_of = [(one.period, one.timestamp / 60) for one in events_of.itertuples()
                        if EARLY <= one.timestamp / 60 <= lengths[one.period] - LATE]
            period, begin = (times_of[rng.integers(len(times_of))] if when == "at an event" and times_of else
                             (half := int(rng.integers(1, 3)), rng.uniform(EARLY, lengths[half] - LATE)))
            if when == "at an event" and not times_of:
                continue
            rows = {phase: dealt[team, phase][1] for phase in PHASES}
            players = player_series(rows, period, lengths[period])
            before = player_series(rows, 1, lengths[1]) if period == 2 else {}
            minutes = {player: (play > 0).any(axis=1).sum() for player, (_, play) in players.items()}
            there = [player for player in players if minutes[player] >= max(minutes.values()) - 3]  # all the time
            place = {player: average_of(np.nan_to_num(values), play) for player, (values, play) in players.items()}
            late = np.clip(np.arange(1, lengths[period] + 1) - begin, 0, 1)[:, None]  # how much of a minute is after it

            def moved(ways):
                return players | {player: (players[player][0] + late * way, players[player][1])
                                  for player, way in ways.items()}

            angle, one = rng.uniform(0, 2 * np.pi), there[rng.integers(len(there))]
            pairs = [(a, b) for a in there for b in there if a < b
                     and SWAP[0] <= np.hypot(*(place[a] - place[b])[2:]) <= SWAP[1]]
            a, b = pairs[rng.integers(len(pairs))]
            tests = {f"one player goes {FAR} m somewhere else": {one: FAR * np.array([np.cos(angle), np.sin(angle)] * 2)},
                     "two players swap their places": {a: place[b] - place[a], b: place[a] - place[b]}}
            for what, ways in tests.items():
                now, events = moved(ways), chances(context, team, period)
                found.setdefault((what, when), []).append(
                    [soon(now, ways, begin, events, before, rule) for rule in (ALONE, {})])
    return found


def print_tests(false, luck, clear, found):
    print("\nNobody can have moved. Who seems to, when a live match asks after every minute, and at the end?")
    for how, rows in false.items():
        live_alone, end_alone, live, end = np.sum(rows, axis=0)
        print(f"  {how}, {len(rows)} matches: everybody alone {live_alone} and {end_alone}, with company {live} and {end}")
    print(f"Beside the {clear} players who really move {luck:.2f} teammates would seem to move by luck")
    print("Somebody moves at a known time. All of it is known within 5, 7, 10 and 15 minutes, in %:")
    for (what, when), rows in found.items():
        for rule, minutes in zip(("everybody alone", "with company"), np.transpose(rows)):
            print(f"  {what}, {when} ({len(minutes)}), {rule:15}"
                  + "".join(f"{100 * np.mean(minutes <= after):5.0f}" for after in (5, 7, 10, 15)))


# ---------------------------------------------------------------- the figures

def draw_when(ax, there, anywhere):
    """How many moves come so many minutes after an event, and how many it would be by luck."""
    minutes = np.arange(-SHOWN, SHOWN + 1)
    count = np.array([there.count(minute) for minute in minutes])
    luck = np.array([sum(one.get(minute, 0) for one in anywhere) for minute in minutes])
    ax.bar(minutes, count, width=0.86, color=np.where(minutes == 0, BESIDE, LIGHT), zorder=2)
    ax.plot(minutes, luck, color="black", linewidth=2, linestyle=(0, (4, 2)), zorder=3,
            label="if they came at any time")
    ax.annotate(f"{count[SHOWN]} of {len(there)} in the\nsame minute", (0, count[SHOWN]), xytext=(24, -14),
                textcoords="offset points", fontsize=13, fontweight="bold", va="center")
    if len(there) > count.sum():
        ax.text(0.99, 0.5, f"{len(there) - count.sum()} more are\nfarther away", transform=ax.transAxes, ha="right",
                fontsize=12, color="dimgray")
    ax.set(xlim=(-SHOWN - 0.6, SHOWN + 0.6), ylim=(0, count.max() + 1.2), xticks=[-10, -5, 0, 5, 10],
           xticklabels=["10 min\nbefore", "5", "event", "5", "10 min\nafter"], ylabel="players who go to another place")
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", fontsize=11.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("When does a player go to another place?\nMinutes from the nearest goal, own substitution, red card or "
                 "long stoppage", loc="left", fontsize=13)


def draw_together(ax, seen, alone, moves, team, period, minute, club, what):
    """The players of a team who go to another place around this minute. Yellow: clear alone. Orange: only beside him."""
    here = moves[(moves["team"] == team) & (moves["period"] == period) & ((moves["minute"] - minute).abs() <= NEAR)]
    known = set(alone.loc[(alone["team"] == team) & (alone["period"] == period), "player_id"])
    last = here.loc[here["minute"].idxmax()]
    spots = stands_then(seen, last)
    for one in here.itertuples():
        spots.loc[one.player_id] = one.now_ahead, one.now_left
    places = pd.DataFrame({"x": spots["ahead"] + CENTRE, "y": spots["left"]})
    arrows = [((one.was_ahead + CENTRE, one.was_left), (one.now_ahead + CENTRE, one.now_left))
              for one in here.itertuples()]
    draw_places(ax, places, team, [player for player in here["player_id"] if player in known], arrows)
    for one in here.itertuples():
        if one.player_id not in known:
            ax.scatter(one.now_ahead + CENTRE, one.now_left, s=430, color=BESIDE, edgecolors="black", zorder=5.5)
    ax.set(xlim=(-42, 32), xticks=[], yticks=[], xlabel="", ylabel="")
    ax.set_title(f"{club}, period {period}, {minute}:00\n{what}", loc="left", fontsize=13)


def draw_company(there, anywhere, examples):
    """Figure 1. examples: the arguments of draw_together() for each."""
    columns = min(1 + len(examples), 2)
    rows = int(np.ceil((1 + len(examples)) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(7.2 * columns, 5.3 * rows + 0.6), layout="constrained",
                             squeeze=False)
    draw_when(axes[0, 0], there, anywhere)
    for ax, one in zip(axes.flat[1:], examples):
        draw_together(ax, *one)
    for ax in axes.flat[1 + len(examples):]:
        ax.axis("off")
    if examples:
        dot = dict(linestyle="", marker="o", markersize=13, markeredgecolor="black")
        fig.legend(handles=[plt.Line2D([], [], color="gold", label="clear without any help", **dot),
                            plt.Line2D([], [], color=BESIDE, label="found because a teammate moves too", **dot)],
                   loc="outside lower center", ncols=2, fontsize=13)
    fig.suptitle("A player seldom goes to another place alone", fontsize=16)
    return fig


def draw_sooner(found):
    """Figure 2: how soon a move is known, when everybody is alone and with the rule."""
    shown = [(what, when) for what, when in found if not (what.startswith("one") and when == "at any time")]
    fig, axes = plt.subplots(1, len(shown), figsize=(6.2 * len(shown), 5.4), layout="constrained", sharey=True)
    minutes = np.arange(AFTER + 1)
    for ax, (what, when) in zip(axes, sorted(shown)):
        alone, together = ([100 * np.mean(known <= minute) for minute in minutes]
                           for known in np.transpose(found[what, when]))
        ax.fill_between(minutes, alone, together, step="post", color=LIGHT, alpha=0.18, linewidth=0)
        ax.step(minutes, alone, where="post", color=OLD, linewidth=3, clip_on=False, label="when everybody is asked alone")
        ax.step(minutes, together, where="post", color=DARK, linewidth=3, clip_on=False, label="when company counts")
        ax.set(xlim=(0, AFTER), ylim=(0, 100), xticks=range(0, AFTER + 1, 5), xlabel="minutes since then")
        ax.set_title(f"{what[0].upper()}{what[1:]},\n" + ("in the minute of a goal, an own substitution ..."
                                                          if when == "at an event" else when), loc="left", fontsize=13.5)
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("known in a live match (% of the matches)")
    axes[0].legend(loc="upper left", fontsize=12)
    fig.suptitle(f"How soon does the system know that somebody plays in another place? {len(next(iter(found.values())))} "
                 "shuffled matches for every line", fontsize=15)
    return fig


if __name__ == "__main__":
    names, times = what_to_do(sys.argv[1:])
    if not any(word for word in sys.argv[1:] if not word.isdigit() or int(word) < 3):
        names = [name for name in [*METRICA, *BUNDESLIGA] if is_here(name)]
    there, anywhere, theirs, by_luck, examples, false, luck, found = [], [], 0, 0, {}, {}, 0, {}
    for name in names:
        print(f"{name}: measuring both teams...", flush=True)
        _, match, events, clubs, _ = load(name)
        state = play_state(match)
        series, context = measure(match, team_in_possession(match), state), context_events(match, events, state)
        phases, seen = tables(series)
        lengths = {period: int(np.ceil(clock.max() / 60)) for period, clock in
                   phases["home"]["with"].groupby("period")["timestamp"]}
        alone, moves = (found[found["minute"] > 0].reset_index(drop=True) for found in
                        (player_moves(seen, phases, **ALONE), player_moves(seen, phases, context)))
        for all_matches, one in zip((there, anywhere), around_events(
                alone, lengths, lambda team, period: chances(context, team, period))):
            all_matches += one
        comes_on = context[context["kind"] == "substitution"]
        near, possible = around_events(alone, lengths, lambda team, period: chances(comes_on, OPPONENT[team], period))
        theirs, by_luck = theirs + near.count(0), by_luck + sum(one.get(0, 0) for one in possible)
        print_company(alone, moves, context)
        for example, what in EXAMPLES.items():
            if example[0] == name:
                examples[example] = (seen, alone, moves, *example[1:],
                                     clubs.get(example[1], f"{name.replace('_', ' ')}, {example[1]} team"), what)
        if times:
            rng = np.random.default_rng(SEED)
            for how, rows in false_moves(series, context, times, rng).items():
                false.setdefault(how, []).extend(rows)
            luck += beside_by_luck(series, alone, times, rng)
            for what, rows in known_moves(series, context, lengths, times, rng).items():
                found.setdefault(what, []).extend(rows)
    if there:
        print(f"\n{len(there)} moves are clear alone. {there.count(0)} of them come in the minute of an event; anywhere "
              f"else in the same halves it would be {sum(one.get(0, 0) for one in anywhere):.1f}.\nIn the minute of a "
              f"substitution of the opponents it is {theirs}, and anywhere else {by_luck:.1f}")
        save(draw_company(there, anywhere, [examples[one] for one in EXAMPLES if one in examples]), "day33_company.png")
    if times:
        print_tests(false, luck, len(there), found)
        save(draw_sooner(found), "day33_sooner.png")
    show()
