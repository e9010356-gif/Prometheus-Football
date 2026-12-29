"""Day 26: does it last? When is a change more than some minutes that mean nothing?

    python checks/plot_lasting.py            both sample matches, when the second one is in data/raw
    python checks/plot_lasting.py J03WPY     any other match (matches.py)

Printed: every time a team was not as usual, how many points it got (lasting.py), and whether it lasted.

Figure 1 (day26_lasting.png): the count of both teams through the whole match, under what happens around the game.

    python checks/plot_lasting.py 40

also asks how good the rule is, with 40 matches of each kind made of every match that is in data/raw, and draws the
answer:

  - the match is shuffled, so that nothing can have changed. How often does something seem to last? This is how LASTS
    was chosen. A stricter test shuffles whole minutes of both teams, so that waves of pressure stay in one piece.
  - then one team begins to play in another way, at a known minute. How often is that found, and how soon?

Figure 2 (day26_known_changes.png): how soon a known change is called lasting. With 40 this takes about a quarter of
an hour for every match.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prometheus.deviation import deviation
from prometheus.display import mmss
from prometheus.drawing import count_legend, draw_count, draw_lanes, save, show
from prometheus.lasting import LASTS, WORDS, episodes, reasons_for
from prometheus.match_context import context_events
from prometheus.matches import BUNDESLIGA, METRICA, find, is_here, load
from prometheus.phases import phase_tables, play_state
from prometheus.places import looks
from prometheus.possession import team_in_possession
from prometheus.schema import BALL, TEAMS, attack_direction, turn
from prometheus.shuffle import shuffled, shuffled_minutes
from prometheus.team_metrics import match_metrics

SEED = 26
TITLES = {"Sample_Game_1": "The away team changes its places at 40:03, but the half is over before that is proven",
          "Sample_Game_2": "Nothing lasts",
          "J03WPY": "Nürnberg leads 1-0 and closes up for the last quarter of an hour",
          "J03WQQ": "Düsseldorf leads 1-0 and closes up for the last quarter of an hour"}

# What one team does in another way: how far its players go up the pitch, from the deepest (1) to the highest one (10).
CHANGES = {
    "the whole team plays 5 m deeper": dict.fromkeys(range(1, 12), -5),
    "the back four plays 4 m deeper": dict.fromkeys(range(1, 5), -4),
    "the whole team plays 3 m deeper": dict.fromkeys(range(1, 12), -3),
    "one forward drops 12 m into midfield": {10: -12, 11: -12},
}
SHORT, FOR = "the whole team plays 5 m deeper", 5  # and this one also for 5 minutes only
NOTHING = "nothing changes"
FROM = (20, 30)  # minutes of the first half: a known change begins somewhere in between
AFTER = 17       # minutes: so long the shorter one of the two first halves goes on after that


def measure(match, owner, state, teams=TEAMS):
    """The metric tables of these teams with and without the ball, and their players once per second."""
    phases = phase_tables(match_metrics(match), owner, state)
    return {(team, phase): (table, looks(turn(match, attack_direction(match, team)), table, team))
            for team in teams for phase, table in phases[team].items()}


def score(series):
    """The deviation score of every team with and without the ball, once per minute."""
    return {(team, phase): deviation(table, rows, phase) for (team, phase), (table, rows) in series.items()}


def print_episodes(scores):
    """Every time a team was not as usual, those with the most points first."""
    found = episodes(scores)
    for _, one in found.sort_values("points", ascending=False, kind="stable").iterrows():
        if one["points"] > 1:
            print(f"  {one['points']:2} points, {one['verdict']}: {one['team']}, period {one['period']}, "
                  f"{mmss(one['begin'])} to {mmss(one['end'])}. {WORDS[one['kind']].capitalize()}"
                  + "".join(f"\n       {phase} the ball: {text}" for phase, text in reasons_for(one, scores).items()))
    print(f"  and {(found['points'] == 1).sum()} times a single point")


# ---------------------------------------------------------------- how good is the rule?

def lasting_changes(series):
    """How many changes of a team seem to last in this match, with LASTS points and with one more or less."""
    points = episodes(score(series)).query("kind == 'team'")["points"]
    return [(points >= needed).sum() for needed in (LASTS - 1, LASTS, LASTS + 1)]


def print_false_alarms(series, times, rng):
    """In shuffled matches nothing can have changed. How often does something seem to last?"""
    print(f"  A change of a team that seems to last, in {times} shuffled matches with {LASTS - 1}, {LASTS} and "
          f"{LASTS + 1} points:")
    for name, shuffle in (("every spell with the ball alone", lambda: {key: shuffled(*one, rng) for key, one in
                                                                      series.items()}),
                          ("blocks of 2 minutes, both teams together", lambda: shuffled_minutes(series, rng))):
        seen = np.sum([lasting_changes(shuffle()) for _ in range(times)], axis=0)
        print(f"    {name}: {', '.join(map(str, seen))}", flush=True)


def in_another_way(match, team, direction, meters):
    """The same match, but this team plays in another way all the time. meters: a value of CHANGES."""
    side = match["period"].map(direction)
    outfield = (match["team"] == team) & ~match["is_goalkeeper"]
    rank = (match["x"] * side)[outfield].groupby(match["frame"][outfield]).rank(method="first")
    return match.assign(x=match["x"] + side * rank.map(meters).reindex(match.index).fillna(0))


def from_then_on(usual, changed, begin, end, rng):
    """A first half in which nothing changes until minute `begin`; from there to `end` the team plays in another way.

    usual, changed: the same series of tables and rows, twice. Both are shuffled, in the same order.
    """
    def first_half(rows, new):
        inside = (rows["timestamp"] > 60 * begin) & (rows["timestamp"] <= 60 * end)
        return rows[(rows["period"] == 1) & (inside == new)]

    half = {}
    for key in usual:
        seed = rng.integers(2 ** 32)
        before, after = (shuffled(*series[key], np.random.default_rng(seed)) for series in (usual, changed))
        table, rows = (pd.concat([first_half(old, False), first_half(new, True)]) for old, new in zip(before, after))
        half[key] = table.sort_index(), rows.sort_values("frame", kind="stable", ignore_index=True)
    return half


def minutes_until_known(match, owner, state, series, times, rng):
    """How long after a known change it is called lasting: {name: minutes}, NaN = not within AFTER minutes."""
    direction = {team: attack_direction(match, team) for team in TEAMS}
    names = [*CHANGES, f"{SHORT}, but only for {FOR} minutes", NOTHING]
    found = {name: [] for name in names}
    for team in TEAMS:
        usual = {key: tables for key, tables in series.items() if key[0] == team}
        for name in names:
            changed = usual
            if name != NOTHING:
                meters = CHANGES[name.split(", but")[0]]
                changed = measure(in_another_way(match, team, direction[team], meters), owner, state, [team])
                for key, (table, _) in changed.items():  # the ball stays where it was, so this one does not count
                    table["ball_distance"] = usual[key][0]["ball_distance"]
            for _ in range(times // 2):
                begin = rng.integers(FROM[0], FROM[1] + 1)
                end = begin + FOR if "only" in name else 100
                seen = episodes(score(from_then_on(usual, changed, begin, end, rng))).query("kind == 'team'")
                after = seen["known"] / 60 - begin
                after = after[(after > 0) & (after <= AFTER)]
                found[name].append(after.min() if len(after) else np.nan)
        print(f"    {team} done", flush=True)
    return found


def print_known_changes(found):
    print("  How often a known change is called lasting, and after how many minutes (median):")
    for name, minutes in found.items():
        known = np.array(minutes)[~np.isnan(minutes)]
        print(f"    {name:62} {len(known) / len(minutes):4.0%}" + (f"  {np.median(known):2.0f}" if len(known) else ""))


# ---------------------------------------------------------------- the figures

def draw_match(scores, clock, context, state, title, clubs):
    """Figure 1: what happens around the game, and the count of both teams."""
    fig, axes = plt.subplots(3, 2, figsize=(16, 8.4), sharex=True, layout="constrained", height_ratios=[0.6, 1.5, 1.5])
    until = max(50, np.ceil(clock["timestamp"].max() / 60))
    for column, period in zip(axes.T, (1, 2)):
        draw_lanes(column[0], clock, context, state, period)
        around = context[context["period"] == period]
        for ax, team in zip(column[1:], TEAMS):
            draw_count(ax, scores, team, period, until)
            for minute in around.loc[around["kind"] == "goal", "timestamp"] / 60:
                ax.axvline(minute, color="black", linewidth=1, zorder=1)
            for minute in around.loc[(around["kind"] == "substitution") & (around["team"] == team), "timestamp"] / 60:
                ax.axvline(minute, color="gray", linewidth=1.2, linestyle=":", zorder=1)
            if period == 1:
                ax.set_title(clubs.get(team, team), loc="left", fontsize=14, fontweight="bold")
        column[-1].set_xlabel("Period clock (min)", fontsize=12)
    events, _ = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles=count_legend() + events, loc="outside lower center", ncols=len(count_legend()), fontsize=11)
    fig.suptitle(f"{title}\nonce per minute, with the ball and without it: is the team as usual? Every \"no\" is a "
                 "brick, and a usual minute takes them all away", fontsize=14)
    return fig


def draw_known_changes(found, times):
    """Figure 2: one line per known change, how many of them are called lasting within so many minutes."""
    fig, ax = plt.subplots(figsize=(12, 6.6), layout="constrained")
    colors = ["#08306b", "#2171b5", "#3f9bbf", "#7a5195", "#d95f02", "#707070"]
    minutes = np.arange(AFTER + 1)
    ends = []
    for (name, known), color in zip(found.items(), colors):
        share = np.array([100 * np.mean(np.array(known) <= minute) for minute in minutes])
        ax.step(minutes, share, where="post", color=color, linewidth=3, clip_on=False,
                linestyle="--" if "only" in name else "-")
        ends.append([share[-1], name, color])
    ends.sort(key=lambda end: end[0])
    height = -np.inf
    for share, name, color in ends:  # the names next to the ends of the lines, but never on top of each other
        height = max(share, height + 5.5)
        ax.text(AFTER + 0.3, height, f"{name}: {share:.0f}%", color=color, fontsize=12.5, va="center",
                fontweight="bold")
    ax.set(xlim=(0, AFTER), ylim=(0, 100), xlabel="minutes since the team plays in another way",
           ylabel="% of the matches in which the system says: it lasts")
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"How soon does the system know that a change lasts? {times} matches for each line", fontsize=15)
    return fig


def what_to_do(words):
    """The words behind the command: (names of matches, how many matches of each kind to test the rule)."""
    numbers = [int(word) for word in words if word.isdigit() and int(word) > 2]  # 1 and 2 are the sample matches
    names = [find(word) for word in words if not (word.isdigit() and int(word) > 2)]
    everything = [name for name in [*METRICA, *(BUNDESLIGA if numbers else [])] if is_here(name)]
    return names or everything or [find("1")], *(numbers or [0])


if __name__ == "__main__":
    names, times = what_to_do(sys.argv[1:])
    known, rng = {}, np.random.default_rng(SEED)
    for name in names:
        print(f"\n{name}: computing the score of both teams...", flush=True)
        _, match, events, clubs, _ = load(name)
        owner, state = team_in_possession(match), play_state(match)
        series = measure(match, owner, state)
        scores = score(series)
        print_episodes(scores)
        if times:
            print_false_alarms(series, times, rng)
            for change, minutes in minutes_until_known(match, owner, state, series, times, rng).items():
                known[change] = known.get(change, []) + minutes
        clock = match[match["team"] == BALL].set_index("frame")[["period", "timestamp"]]
        title = TITLES.get(name, " - ".join(clubs.values()))
        save(draw_match(scores, clock, context_events(match, events, state), state, title, clubs),
             f"day26_lasting{'' if name == 'Sample_Game_1' else '_' + name}.png")
    if times:
        print()
        print_known_changes(known)
        save(draw_known_changes(known, len(known[NOTHING])), "day26_known_changes.png")
    show()
