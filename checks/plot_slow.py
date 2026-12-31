"""Day 31: does a team change suddenly, or little by little?

    python checks/plot_slow.py            every open match that is in data/raw
    python checks/plot_slow.py J03WPY     one of them, or several (matches.py)

Printed: every change of a team (changes.py): how good the best step is, how good the best slow change, and which of the
two it was, if that can be told at all.

Figure 1 (day31_slow.png): these changes minute by minute, and the line that is found.

    python checks/plot_slow.py 40

also asks how good that is, with 40 matches of each kind made of every match that is in data/raw. They are shuffled
(shuffle.py), and in one half a team changes from a known minute on. It is asked after 10, 15 and 20 minutes, like in a
live match, and at the end of the half:

  - how often is a slow change found? By the count of lasting.py, by a line that only makes steps (Day 30), by one that
    may slope, too (this is changes.py), and by the two classic rules for slow changes: CUSUM and EWMA
  - does the system say rightly whether it was a sudden change or a slow one?

CUSUM and EWMA are only here to compare. They are written as short as they are, and their limits are set so that they
see a change where there is none about as often as the line does. That is counted, too.

Figure 2 (day31_known_changes.png): the answers. With 40 this takes about five minutes for every match.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from plot_lasting import in_another_way, measure, score, what_to_do

from prometheus.changes import (BETWEEN, KINDS, PRICE, both_levels, in_front_of, metric_changes, metric_series,
                                own_distances, own_strays, same_picture, since_last_change, team_changes)
from prometheus.display import NAMES
from prometheus.drawing import save, show
from prometheus.lasting import PHASES, episodes
from prometheus.match_context import context_events
from prometheus.matches import BUNDESLIGA, METRICA, is_here, load
from prometheus.normal_profile import METRICS, MINUTE_NOISE, START, so_far
from prometheus.phases import play_state
from prometheus.places import ENOUGH, FROM_CENTRE
from prometheus.possession import team_in_possession
from prometheus.schema import TEAMS, attack_direction
from prometheus.shuffle import shuffled, shuffled_minutes
from prometheus.steps import SLOW, as_columns, every_change, find_steps

SEED = 31
WITH, WITHOUT, FOUND = "#3f9bbf", "#08306b", "#d95f02"
WORDS = {"suddenly": "#7a5195", "little by little": FOUND, "": "#c8c8c8"}  # what the system says, and its colour
FROM = (15, 20)          # minutes of a half: a known change begins somewhere in between
AFTER = (10, 15, 20)     # minutes after that
TEAM = [*KINDS["team"], BETWEEN]  # the metrics that tell how a team plays
USUAL = np.array([[MINUTE_NOISE[phase][metric] for phase in PHASES] for metric in TEAM])

# What one team does in another way, and how much of it per minute (None: all of it at once).
KNOWN = {
    "the whole team drops, 0.3 m per minute": (dict.fromkeys(range(1, 12), -6), 0.3 / 6),
    "the whole team drops, 0.2 m per minute": (dict.fromkeys(range(1, 12), -6), 0.2 / 6),
    "the team closes up, 1% per minute": (0.2, 0.01 / 0.2),
    "the whole team drops by 3 m at once": (dict.fromkeys(range(1, 12), -3), None),
    "the back four drops by 4 m at once": (dict.fromkeys(range(1, 5), -4), None),
}
COUNT, STEPS, LINE = "the count of lasting.py", "a line with steps", "a line with steps and slopes"
RULES = {COUNT: "#b0b0b0", STEPS: "#9ecae1", "CUSUM": "#a1d99b", "EWMA": "#41ab5d", LINE: WITHOUT}
CUSUM_LIMIT, EWMA_LIMIT = 7.6, 25.0
EQUAL = ["CUSUM", "EWMA", LINE]  # with these limits the three see something where nothing is about equally often


# ---------------------------------------------------------------- the two classic rules, in usual distances

def from_normal(values, play, before):
    """How far every minute is from what was normal until then: (minutes x phases, how much play that normal is worth).

    The normal is learned like in normal_profile.py: from the first START minutes, and in the second half also from the
    first one. In the first half it is not known before that (NaN).
    values, play: one metric in usual distances, the first minutes of a half; before: what it remembers, or None
    """
    own, strays = own_distances(values, play), own_strays(values, play)
    average, counts = (0, 0) if before is None else (before[0][0] / strays, before[1][0])
    own, play = as_columns(own, play)
    learned = np.minimum(np.arange(len(own)), START)
    seconds = so_far(play)[learned] + counts
    with np.errstate(invalid="ignore"):  # 0 / 0: nothing known yet
        normal = (so_far(own * play)[learned] + average * counts) / seconds
    normal[60 * seconds < ENOUGH] = np.nan
    if before is None:
        normal[:START] = np.nan
    return own - normal, seconds


def cusum(values, play, before=None, usual=1.5):
    """Page (1954): one money box for "more than normal" and one for "less". What a minute is beyond `usual` goes in,
    a usual minute takes something out, and an empty box stays empty. How full is the fuller one?"""
    far, _ = from_normal(values, play, before)
    more = less = 0
    for minute, weight in zip(np.nan_to_num(far), np.where(np.isnan(far), 0, play)):  # each with and without the ball
        more = max(0, more + (weight * (minute - usual)).sum())
        less = max(0, less + (weight * (-minute - usual)).sum())
    return max(more, less)


def ewma(values, play, before=None, memory=2):
    """Roberts (1959): an average that forgets. A minute counts for less and less, for a third after `memory` minutes of
    play. How clear is it that this average is not the normal one, with the ball and without it together?"""
    far, seconds = from_normal(values, play, before)
    weight = np.where(np.isnan(far), 0, play)
    pull = weight * np.exp(-(weight.sum(axis=0) - np.cumsum(weight, axis=0)) / memory)
    with np.errstate(divide="ignore", invalid="ignore"):  # nothing was played
        average = (pull * np.nan_to_num(far)).sum(axis=0) / pull.sum(axis=0)
        spread = np.nansum(pull ** 2 / weight, axis=0) / pull.sum(axis=0) ** 2 + 1 / seconds[-1]
        clear = np.nan_to_num(average ** 2 / spread)
    return max(clear[average > 0].sum(), clear[average < 0].sum())


def steps_only(values, play, before=None):
    """The line of Day 30: it only makes steps, and every half begins with nothing."""
    return find_steps(own_distances(values, play), play, PRICE)["strength"].max()


FINDS = {
    STEPS: lambda *one: steps_only(*one) > PRICE,
    "CUSUM": lambda *one: cusum(*one) > CUSUM_LIMIT,
    "EWMA": lambda *one: ewma(*one) > EWMA_LIMIT,
    LINE: lambda *one: len(metric_changes("width", *in_meters(*one))) > 0,
}


def in_meters(values, play, before):
    """metric_changes() wants a metric in its own unit. In usual distances all are alike, so let it be the width. Only what
    can be compared is left here, so the view is the same in every minute."""
    usual = USUAL[TEAM.index("width")]
    return values * usual, play, np.ones((*play.shape, 2)), None if before is None else (before[0] * usual, before[1], 1)


def halves(split):
    """Every half of a team: {period: [(values, play, before) of each of TEAM, in usual distances]}."""
    result, before = {}, None
    for period in split["with"]["period"].unique():
        series, result[period] = metric_series(split, period), []
        for metric, usual in zip(TEAM, USUAL):
            values, play, view = series[metric]
            memory = before and in_front_of(view, before[metric])
            result[period].append((values / usual, same_picture(play, view),
                                   None if memory is None else (memory[0] / usual, memory[1])))
        before = half_before(series, before)
    return result


def half_before(series, before=None):
    """What the next half remembers of every metric, as in team_changes(). series: from metric_series()"""
    return since_last_change(series, {metric: metric_changes(metric, *one, (before or {}).get(metric))
                                      for metric, one in series.items()})


def false_alarms(series, times, rng):
    """In how many shuffled matches does a rule see a change of a team, when it is asked every five minutes?"""
    seen = {how: dict.fromkeys(EQUAL, 0) for how in ("every spell alone", "blocks of 2 minutes")}
    for how, count in seen.items():
        for _ in range(times):
            dealt = (shuffled_minutes(series, rng) if how.startswith("blocks") else
                     {key: shuffled(*one, rng) for key, one in series.items()})
            asked = [(values[:minute], play[:minute], before) for team in TEAMS
                     for half in halves({phase: dealt[team, phase][0] for phase in PHASES}).values()
                     for values, play, before in half for minute in range(10, len(values) + 5, 5)]
            for rule in EQUAL:
                count[rule] += any(FINDS[rule](*one) for one in asked)
    return seen


# ---------------------------------------------------------------- known changes

def closer(match, team, share):
    """The same match, but this team is so much narrower all the time: everybody is nearer to its middle line."""
    outfield = (match["team"] == team) & ~match["is_goalkeeper"]
    y = match["y"][outfield]
    middle = y.where(match["is_visible"][outfield]).groupby(match["frame"][outfield]).transform("mean")
    return match.assign(y=match["y"].where(~outfield, (middle + (1 - share) * (y - middle)).reindex(match.index)))


def from_minute(usual, changed, begin, per_minute, period, rng):
    """A shuffled match in which a team changes in one half after minute `begin`: so much of the way per minute.

    usual, changed: the same tables and rows, twice. In between there is a mixture of both: when a team drops half as
    far, every metric has moved half as much.
    """
    dealt = {}
    for key in usual:
        seed = rng.integers(2 ** 32)
        (table, rows), (other, there) = (shuffled(*one[key], np.random.default_rng(seed)) for one in (usual, changed))
        for old, new, columns in ((table, other, METRICS), (rows, there, FROM_CENTRE)):
            late = (old["timestamp"] / 60 - begin).where(old["period"] == period, 0).clip(lower=0)
            way = (late > 0).astype(float) if per_minute is None else late * per_minute
            old[columns] += (new[columns] - old[columns]).mul(way, axis=0)
        dealt[key] = table, rows
    return dealt


def known_changes(match, owner, state, series, times, rng):
    """{name: one row for every match}: is it found after each of AFTER, by each of RULES, and what does the system say
    at the end of the half: "suddenly", "little by little", "" or None (not found)?"""
    direction, found = {team: attack_direction(match, team) for team in TEAMS}, {name: [] for name in KNOWN}
    for team in TEAMS:
        usual = {key: one for key, one in series.items() if key[0] == team}
        for name, (what, per_minute) in KNOWN.items():
            changed = measure(in_another_way(match, team, direction[team], what) if isinstance(what, dict) else
                              closer(match, team, what), owner, state, [team])
            for key, (table, _) in changed.items():  # the ball stays where it was, so this one does not count
                table["ball_distance"] = usual[key][0]["ball_distance"]
            for number in range(times // 2):
                period, begin = 1 + number % 2, rng.integers(FROM[0], FROM[1] + 1)
                dealt = from_minute(usual, changed, begin, per_minute, period, rng)
                half = halves({phase: dealt[team, phase][0] for phase in PHASES})[period]
                row = {rule: [any(finds(values[:begin + after], play[:begin + after], before)
                                  for values, play, before in half) for after in AFTER]
                       for rule, finds in FINDS.items()}
                known = episodes(score(dealt)).query("kind == 'team' and period == @period")["known"] / 60 - begin
                row[COUNT] = [bool(((known > 0) & (known <= after)).any()) for after in AFTER]
                there = [one for metric, series_of in zip(TEAM, half)
                         for one, *_ in metric_changes("width", *in_meters(*series_of))]
                row["says"] = max(there, key=lambda one: one.strength).pace if there else None
                found[name].append(row)
    return found


def print_tests(alarms, times, found):
    print(f"\nNothing can have changed. In so many of {len(alarms) * times} matches a rule sees something anyway, asked "
          "every five minutes:")
    for how in alarms[0]:
        print(f"  {how}: " + ", ".join(f"{rule} {sum(one[how][rule] for one in alarms)}" for rule in EQUAL))
    print(f"\nA team changes from a known minute on, {len(next(iter(found.values())))} matches for every line. Found "
          f"after {', '.join(map(str, AFTER))} minutes, in %:")
    for name, rows in found.items():
        print(f"  {name}")
        for rule in RULES:
            print(f"    {rule:29}" + "".join(f"{100 * share:5.0f}" for share in np.mean([row[rule] for row in rows],
                                                                                        axis=0)))
        says = pd.Series([row["says"] for row in rows]).dropna()
        print("    at the end of the half the system says: " + ", ".join(
            f"{word or 'nobody can tell'} {(says == word).mean():.0%}" for word in WORDS) + f" (found: {len(says)})")


# ---------------------------------------------------------------- the figures

def compare_both(change, series):
    """How good is the best step for a change of a team, and how good the best slow one?"""
    values, play, before = series
    own = np.vstack([before[0] / own_strays(values, play), own_distances(values, play)]) if before else own_distances(
        values, play)
    begin, end, nearer = every_change(*as_columns(own, np.vstack([before[1], play]) if before else play),
                                      first=1 if before else 3)
    return nearer[begin == end].max(), nearer[end - begin >= SLOW].max()


def draw_change(ax, change, split, context, club):
    """One change of a team, minute by minute: its best metric, the line that is found, and what happens around it."""
    values, play, view = metric_series(split, change.period)[change.metric]
    before = in_front_of(view, half_before(metric_series(split, 1))[change.metric]) if change.period == 2 else None
    minutes, clock = len(values), np.arange(len(values)) + 0.5
    ax.axvspan(change.earliest, change.latest, color=FOUND, alpha=0.13, linewidth=0, zorder=0)
    rows, weight, in_front = (values, play, 0) if before is None else (
        np.vstack([before[0], values]), np.vstack([before[1], play]), 1)
    was, now = both_levels(rows, weight, change.begin + in_front, change.end + in_front)
    for column, (phase, color) in enumerate(zip(PHASES, (WITH, WITHOUT))):
        ax.scatter(clock, values[:, column], s=10 + 150 * play[:, column], color=color, alpha=0.6, linewidth=0,
                   label=f"{phase} the ball, one dot per minute")
        if before is not None:
            ax.plot([-4.5, -1], [before[0][0, column]] * 2, color=color, linewidth=3, linestyle=(0, (1.2, 0.8)))
        ax.plot([0, change.begin, change.end, minutes], [was[column], was[column], now[column], now[column]],
                color=color, linewidth=3.2, zorder=3)
    if before is not None:
        ax.text(-2.75, 1.0, "first\nhalf", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=10)
        ax.axvline(-0.5, color="gray", linewidth=0.8)
    low, high = np.nanquantile(values[play > 0.05], [0.02, 0.98])
    ax.set(xlim=(-5 if before is not None else 0, minutes), ylim=(low - 0.12 * (high - low), high + 0.3 * (high - low)),
           xlabel="Period clock (min)", ylabel=f"{NAMES[change.metric]} (m)")
    there = context[context["period"] == change.period]
    for kind, marker, color in (("substitution", "v", "black"), ("red_card", "s", "red"), ("goal", "o", "black")):
        own = there[(there["kind"] == kind) & ((there["team"] == change.team) | (kind == "goal"))]
        ax.scatter(own["timestamp"] / 60, np.full(len(own), 0.97), transform=ax.get_xaxis_transform(), marker=marker,
                   s=60, color=color, zorder=4, clip_on=False)
    when = (f"little by little from about {change.begin}:00 to {change.end}:00" if change.pace == "little by little"
            else f"{change.pace or 'suddenly or little by little, nobody can tell'}")
    ax.set_title(f"{club}, period {change.period}\n{when}", loc="left", fontsize=12.5)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)


def draw_changes(chosen):
    """Figure 1: every change of a team in these matches. chosen: the arguments of draw_change() for each."""
    columns = min(len(chosen), 2)
    rows = int(np.ceil(len(chosen) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(8 * columns, 4.1 * rows + 1.2), layout="constrained",
                             squeeze=False)
    for ax, one in zip(axes.flat, chosen):
        draw_change(ax, *one)
    for ax in axes.flat[len(chosen):]:
        ax.axis("off")
    handles, _ = axes[0, 0].get_legend_handles_labels()
    dot = dict(linestyle="", markersize=8)
    handles += [plt.Rectangle((0, 0), 1, 1, color=FOUND, alpha=0.2, linewidth=0, label="where its middle may be"),
                plt.Line2D([], [], marker="v", color="black", label="substitution of this team", **dot),
                plt.Line2D([], [], marker="s", color="red", label="red card", **dot),
                plt.Line2D([], [], marker="o", color="black", label="goal", **dot)]
    fig.legend(handles=handles, loc="outside lower center", ncols=3, fontsize=11.5)
    fig.suptitle("Suddenly, or little by little? The line may make a step, or slope from one level to the other",
                 fontsize=15)
    return fig


def draw_known_changes(found):
    """Figure 2: how often a slow change is found by every rule, and what the system says about slow and sudden ones."""
    fig, (ax, says) = plt.subplots(1, 2, figsize=(16, 6.2), layout="constrained", width_ratios=[1.2, 1])
    slow = [name for name, (_, per_minute) in KNOWN.items() if per_minute]
    height = 0.8 / len(RULES)
    for number, (rule, color) in enumerate(RULES.items()):
        shares = [100 * np.mean([row[rule][-1] for row in found[name]]) for name in slow]
        bars = ax.barh(np.arange(len(slow)) + (number - 2) * height, shares, height=0.92 * height, color=color,
                       label=rule)
        ax.bar_label(bars, fmt="%.0f%%", padding=4, fontsize=11)
    ax.set_yticks(range(len(slow)), [name.replace(", ", "\n") for name in slow], fontsize=12)
    ax.set(xlim=(0, 108), xlabel=f"found within {AFTER[-1]} minutes (% of the matches)")
    ax.legend(fontsize=11, loc="upper center", bbox_to_anchor=(0.4, -0.12), ncols=3)
    ax.set_title("One team changes little by little", loc="left", fontsize=13.5)

    left = np.zeros(len(KNOWN))
    for word, color in WORDS.items():
        shares = np.array([100 * np.mean([one == word for one in (row["says"] for row in rows) if one is not None])
                           for rows in found.values()])
        bars = says.barh(np.arange(len(KNOWN)), shares, left=left, color=color, height=0.62,
                         label=word or "nobody can tell")
        says.bar_label(bars, [f"{share:.0f}%" if share >= 6 else "" for share in shares], label_type="center",
                       fontsize=11.5, color="black" if word == "" else "white")
        left += shares
    says.set_yticks(range(len(KNOWN)), [name.replace(", ", "\n").replace(" at once", "\nat once") for name in KNOWN],
                    fontsize=12)
    says.set(xlim=(0, 100), xlabel="% of the changes that are found at the end of the half")
    says.legend(fontsize=11, loc="upper center", bbox_to_anchor=(0.4, -0.12), ncols=3)
    says.set_title("What does the system say: how did it change?", loc="left", fontsize=13.5)
    for one in (ax, says):
        one.invert_yaxis()
        one.grid(axis="x", alpha=0.3)
        one.set_axisbelow(True)
        one.spines[["top", "right"]].set_visible(False)
    fig.suptitle("How soon is a slow change known, and can it be told from a sudden one? "
                 f"{len(next(iter(found.values())))} shuffled matches for every line", fontsize=15)
    return fig


if __name__ == "__main__":
    names, times = what_to_do(sys.argv[1:])
    if not any(word for word in sys.argv[1:] if not word.isdigit() or int(word) < 3):
        names = [name for name in [*METRICA, *BUNDESLIGA] if is_here(name)]
    chosen, alarms, known = [], [], {}
    for name in names:
        print(f"{name}: measuring both teams...", flush=True)
        _, match, events, clubs, _ = load(name)
        owner, state = team_in_possession(match), play_state(match)
        series = measure(match, owner, state)
        phases = {team: {phase: series[team, phase][0] for phase in PHASES} for team in TEAMS}
        context = context_events(match, events, state)
        for one in team_changes(phases).query("kind != 'game'").itertuples():
            step, slope = compare_both(one, halves(phases[one.team])[one.period][TEAM.index(one.metric)])
            print(f"  {clubs.get(one.team, one.team)}, period {one.period}, {NAMES[one.metric]}: the best step "
                  f"{step:.1f}, the best slow change {slope:.1f} -> {one.pace or 'nobody can tell'}")
            chosen.append((one, phases[one.team], context, clubs.get(one.team, one.team)))
        if times:
            rng = np.random.default_rng(SEED)
            alarms.append(false_alarms(series, times, rng))
            for change, rows in known_changes(match, owner, state, series, times, rng).items():
                known.setdefault(change, []).extend(rows)
    if chosen:
        save(draw_changes(chosen), "day31_slow.png")
    else:
        print("No team changes in a metric")
    if times:
        print_tests(alarms, times, known)
        save(draw_known_changes(known), "day31_known_changes.png")
    show()
