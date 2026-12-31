"""Day 34: everything that changes in a match, in one list and in one picture.

    python checks/plot_list.py            the first sample match
    python checks/plot_list.py J03WPY     any other match (matches.py), or several

Figure 1 (day34_list.png): the list of main.py next to the clock of the match. One line for every change: when it was,
or may have been, who does what, and when a live match has known it.

    python checks/plot_list.py 40

also asks how good the list is, with 40 matches of each kind made of every match that is in data/raw. They are shuffled
(shuffle.py), so that nothing can have changed in them:

  - how often does the list say something anyway, when the match is over?
  - then something changes exactly at half-time. How soon does a live match know it? Until Day 34 it took 15 minutes.

Figure 2 (day34_half_time.png): the answers to the last question. With 40 this takes about four minutes for every match.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from plot_changes import tables
from plot_lasting import measure, what_to_do

from prometheus.change_list import all_changes
from prometheus.changes import NEAR, moves_in_half, player_series, since_last_step
from prometheus.deviation import deviation
from prometheus.display import NAMES, in_words, number, place_in_words
from prometheus.drawing import COLORS, save, show
from prometheus.half_time import another_team, new_places
from prometheus.lasting import PHASES
from prometheus.match_context import context_events
from prometheus.matches import load
from prometheus.normal_profile import START, Play, how_far_places
from prometheus.phases import play_state
from prometheus.places import FROM_CENTRE
from prometheus.possession import team_in_possession
from prometheus.schema import TEAMS
from prometheus.shuffle import shuffled, shuffled_minutes
from prometheus.steps import SHORTEST

SEED = 34
BREAK = 4             # minutes of white between both halves in figure 1
PALE = 0.55           # so much white is mixed into a colour when the confidence is medium
UNTIL = 20            # minutes of the second half in which a change at half-time is asked for
KNOWN = {             # what changes at half-time: so many meters for so many players. None: two swap their places
    "Two players swap their places": None,
    "One player goes 12 m somewhere else": (12,),
    "A new formation: one player goes 10 m,\nand three teammates go 5 m": (10, 5, 5, 5)}
SWAP = (8, 25)        # meters between two players who swap their places
BEFORE, TEAM, NOW = "#b0b0b0", "#3f9bbf", "#08306b"
WHOSE = COLORS | {"both": "#7a5195"}  # the colour of an entry of figure 1


def the_list(series, context):
    """The entries of a match. series: from plot_lasting.measure()"""
    phases, seen = tables(series)
    places = new_places(phases, seen)
    scores = {(team, phase): deviation(table, rows, phase, new_places=places.get(team))
              for (team, phase), (table, rows) in series.items()}
    return all_changes(phases, seen, scores, context, places)


# ---------------------------------------------------------------- figure 1

def who(player):
    """'8 M. Karbownik' -> '8 Karbownik', '5 R. van Drongelen' -> '5 van Drongelen', 'Player12' -> '12'."""
    names, last = str(player).split()[1:], []
    while names and (not last or names[-1].islower()):
        last.insert(0, names.pop())
    return " ".join([number(player), *last])


def said(entry):
    """What an entry says, as short as possible: one line for every part of it."""
    lines = []
    if entry.kind == "both":
        lines.append(f"The teams play {'farther apart' if entry.farther else 'closer together'}")
    if entry.places is not None:
        lines.append("The team stands in another way")
    for one in entry.metrics:
        phase = "without" if one["now_without"] == one["now_without"] else "with"
        lines.append(f"{NAMES[one['metric']]}{', ' + one['team'] if entry.kind == 'both' else ''}: "
                     f"{in_words(one['metric'], one[f'was_{phase}'])} → "
                     f"{in_words(one['metric'], one[f'now_{phase}'])} {phase} the ball")
    for one in entry.moves:
        was, now = place_in_words(one["was_ahead"], one["was_left"]), place_in_words(one["now_ahead"], one["now_left"])
        where = f"{was} → {now}" if was != now else f"{one['meters']:.0f} m, {was}"
        lines.append(f"{who(one['player_id'])}: {where}")
    return lines or ["The team plays in another way" if entry.kind == "team" else "The game is played in another place"]


def paler(color, white):
    """The same colour with so much white in it."""
    return tuple(white + (1 - white) * part for part in plt.matplotlib.colors.to_rgb(color))


def draw_list(entries, context, lengths, clubs, title):
    """Figure 1. lengths: {period: how many minutes it has}"""
    begin = {1: 0, 2: np.ceil(lengths[1]) + BREAK}
    end = begin[2] + lengths[2]
    texts = [said(entry) for entry in entries]
    heights = [0.62 + 0.42 * len(lines) for lines in texts]
    fig, ax = plt.subplots(figsize=(16, 2.2 + 0.62 * sum(heights)), layout="constrained")

    for period in (1, 2):                                            # the clock, and what happens around the game
        ax.axvspan(begin[period], begin[period] + lengths[period], color="#f4f4f4", linewidth=0, zorder=0)
    goals = context[context["kind"] == "goal"]
    for goal in goals.itertuples():
        minute = begin[goal.period] + goal.timestamp / 60
        ax.axvline(minute, color="#9a9a9a", linewidth=1, zorder=1)
        ax.annotate(f"{goal.home}-{goal.away}", (minute, 1), xycoords=("data", "axes fraction"), xytext=(0, 4),
                    textcoords="offset points", ha="center", fontsize=13, color="#404040")
    top = 0.7
    for kind, marker, size in (("substitution", "^", 10), ("red_card", "s", 10)):
        for one in context[context["kind"] == kind].itertuples():
            ax.plot(begin[one.period] + one.timestamp / 60, top + (0.32 if one.team == "home" else 0), marker,
                    color="darkred" if kind == "red_card" else COLORS[one.team], markeredgecolor="black",
                    markersize=size, zorder=3)

    row = 0.0
    for place, (entry, lines, height) in enumerate(zip(entries, texts, heights), start=1):
        row -= height / 2
        if place > 1:
            ax.axhline(row + height / 2, color="#dcdcdc", linewidth=1, zorder=1)
        color = paler(WHOSE[entry.team], 0 if entry.confidence == "high" else PALE)
        minute, first, last, known = (begin[entry.period] + min(when, lengths[entry.period]) for when in
                                      (entry.minute, entry.earliest, entry.latest, entry.known))
        ax.plot([first, last], [row, row], color=color, linewidth=9, solid_capstyle="round", alpha=0.45, zorder=2)
        ax.plot([minute, known], [row, row], color="#707070", linewidth=1.2, linestyle=(0, (2, 2)), zorder=2)
        ax.plot(known, row, "|", color="black", markersize=15, markeredgewidth=2.4, zorder=4)
        ax.plot(minute, row, "o", color=color, markeredgecolor="black", markersize=14, zorder=5)
        right = max(known, last) < 0.52 * end
        ax.text(max(known, last) + 1.2 if right else first - 1.4, row, "\n".join(lines), va="center",
                ha="left" if right else "right", fontsize=13.5, linespacing=1.35, zorder=6,
                bbox=dict(facecolor="white", alpha=0.75, linewidth=0, pad=1.5))
        row -= height / 2
    ticks = [(period, minute) for period in (1, 2) for minute in (0, 15, 30, 45)]
    ax.set_xticks([begin[period] + minute for period, minute in ticks], [minute for _, minute in ticks], fontsize=13)
    ax.set(xlim=(-0.5, end + 0.5), ylim=(row - 0.15, top + 0.75), yticks=[])
    ax.set_xlabel("minutes of the first half" + " " * 75 + "minutes of the second half", fontsize=13)
    ax.spines[:].set_visible(False)
    dot = dict(linestyle="", marker="o", markersize=12, markeredgecolor="black")
    shown = [team for team in WHOSE if team != "both" or any(entry.team == "both" for entry in entries)]
    handles = [*(plt.Line2D([], [], color=WHOSE[team], label=clubs.get(team, team if team != "both" else "both teams"),
                            **dot) for team in shown),
               plt.Line2D([], [], color=paler("gray", PALE), label="paler: medium confidence", **dot),
               plt.Line2D([], [], color="gray", linewidth=9, alpha=0.45, label="when it may have been"),
               plt.Line2D([], [], color="black", linestyle="", marker="|", markersize=14, markeredgewidth=2.4,
                          label="a live match knows it"),
               plt.Line2D([], [], color="lightgray", linestyle="", marker="^", markersize=10, markeredgecolor="black",
                          label="substitution")]
    if (context["kind"] == "red_card").any():
        handles.append(plt.Line2D([], [], color="darkred", linestyle="", marker="s", markersize=10,
                                  markeredgecolor="black", label="red card"))
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles), fontsize=12)
    fig.suptitle(title, fontsize=17)
    return fig


# ---------------------------------------------------------------- how good is the list?

def false_entries(series, context, times, rng):
    """In shuffled matches nothing can have changed. {how they are shuffled: [what the list says anyway]}"""
    return {"every spell with the ball alone": [the_list({key: shuffled(*one, rng) for key, one in series.items()},
                                                         context) for _ in range(times)],
            "blocks of 2 minutes, both teams together": [the_list(shuffled_minutes(series, rng), context)
                                                         for _ in range(times)]}


def somewhere_else(rows, ways):
    """The rows of looks(), but in the second half these players stand somewhere else. ways: {player: (ahead, left)}

    Everything is measured from the centre of the team, and that moves a little with them.
    """
    way = np.zeros((len(rows), 2))
    for player, meters in ways.items():
        way[(rows["player_id"] == player) & (rows["period"] == 2)] = meters
    way = pd.DataFrame(way, index=rows.index)
    return rows.assign(**dict(zip(FROM_CENTRE, (rows[FROM_CENTRE].to_numpy()
                                                + (way - way.groupby(rows["frame"]).transform("mean")).to_numpy()).T)))


def when_known(split, seen, movers):
    """After how many minutes of the second half is it known? Three answers, NaN = not within UNTIL minutes:

    as it was until Day 34 (the places, asked only once, after START minutes); that the team stands in another way; and
    that players of `movers` have moved: the first of them, and the last one
    """
    first, second = ({phase: Play(table[table["period"] == half], seen[phase][seen[phase]["period"] == half])
                      for phase, table in split.items()} for half in (1, 2))
    before = {phase: play.learn() for phase, play in first.items()}
    old = all(how_far_places(play.learn(0, START, before[phase]), before[phase], phase) > 1
              for phase, play in second.items())
    team, players = another_team(split, seen), {}
    lasts = split["with"].groupby("period")["timestamp"].max() / 60
    halves = [player_series(seen, half, int(np.ceil(lasts[half]))) for half in (1, 2)]
    remembers = since_last_step(halves[0], moves_in_half(halves[0]))
    for minute in range(SHORTEST, UNTIL + 1):
        steps = moves_in_half({player: tuple(part[:minute] for part in one) for player, one in halves[1].items()},
                              before=remembers, together=[0] if team is not None and team <= minute else ())
        for player in movers:
            if player in steps and steps[player]["minute"].iloc[0] <= NEAR:
                players.setdefault(player, minute)
    found = [players.get(player, np.nan) for player in movers]
    return (START if old else np.nan, np.nan if team is None else team,
            np.nanmin(found) if players else np.nan, max(found) if len(players) == len(movers) else np.nan)


def known_changes(series, times, rng):
    """Something changes at half-time in shuffled matches: {what: rows of when_known()}, one row for every match."""
    found = {what: [] for what in KNOWN}
    for turn in range(times):
        team = TEAMS[turn % 2]
        dealt = {phase: shuffled(*series[team, phase], rng) for phase in PHASES}
        split, seen = ({phase: one[part] for phase, one in dealt.items()} for part in (0, 1))
        both = pd.concat(seen.values()).groupby(["period", "player_id"])[FROM_CENTRE].agg(["mean", "size"])
        times_there = both[("ahead", "size")].unstack("period").min(axis=1)
        there = times_there.index[times_there > 0.8 * times_there.max()]                  # who plays in both halves
        place = both.xs("mean", axis=1, level=1).loc[1].loc[there]
        for what, meters in KNOWN.items():
            if meters is None:
                pairs = [(a, b) for a in there for b in there
                         if a < b and SWAP[0] <= np.hypot(*(place.loc[a] - place.loc[b])) <= SWAP[1]]
                a, b = pairs[rng.integers(len(pairs))]
                ways = {a: (place.loc[b] - place.loc[a]).to_numpy(), b: (place.loc[a] - place.loc[b]).to_numpy()}
            else:
                angles = rng.uniform(0, 2 * np.pi, len(meters))
                ways = {player: far * np.array([np.cos(angle), np.sin(angle)])
                        for player, far, angle in zip(rng.choice(there, len(meters), replace=False), meters, angles)}
            found[what].append(when_known(split, {phase: somewhere_else(rows, ways) for phase, rows in seen.items()},
                                          list(ways)))
    return found


def print_tests(false, found):
    print("\nNothing can have changed. What does the list say anyway, when the match is over?")
    for how, lists in false.items():
        entries = [entry for one in lists for entry in one]
        kinds = ", ".join(f"{kind} {sum(entry.kind == kind for entry in entries)}" for kind in ("team", "players", "game"))
        print(f"  {how}, {len(lists)} matches: {sum(map(bool, lists))} with an entry ({kinds}), "
              f"{sum(any(entry.confidence == 'high' for entry in one) for one in lists)} with high confidence")
    print("Something changes at half-time. Known after 5, 6, 8, 10 and 15 minutes, in %:")
    for what, rows in found.items():
        print("  " + what.replace("\n", " "))
        for name, minutes in zip(("asked only once, after 15 min", "the team stands in another way",
                                  "one of these players moves", "all of them do"), np.transpose(rows)):
            print(f"    {name:32}" + "".join(f"{100 * np.mean(minutes <= after):5.0f}" for after in (5, 6, 8, 10, 15)))


def draw_half_time(found):
    """Figure 2: how soon a change at half-time is known."""
    fig, axes = plt.subplots(1, len(found), figsize=(6 * len(found), 5.6), layout="constrained", sharey=True)
    minutes = np.arange(UNTIL + 1)
    for ax, (what, rows) in zip(axes, found.items()):
        old, team, one, every = ([100 * np.mean(known <= minute) for minute in minutes] for known in np.transpose(rows))
        first = [100 * np.mean(np.fmin(*np.transpose(rows)[[1, 2]]) <= minute) for minute in minutes]
        ax.fill_between(minutes, old, first, step="post", color=TEAM, alpha=0.16, linewidth=0)
        ax.step(minutes, old, where="post", color=BEFORE, linewidth=3, clip_on=False,
                label="asked only once, after 15 min")
        ax.step(minutes, first, where="post", color=NOW, linewidth=3, clip_on=False, label="that something has changed")
        if len(np.unique(first)) and KNOWN[what] != (12,):
            ax.step(minutes, every, where="post", color=TEAM, linewidth=3, clip_on=False, linestyle="--",
                    label="everybody who has moved")
        ax.set(xlim=(0, UNTIL), ylim=(0, 100), xticks=range(0, UNTIL + 1, 5), xlabel="minutes of the second half")
        ax.set_title(what if "\n" in what else what + "\n", loc="left", fontsize=13.5)
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("known in a live match (% of the matches)")
    axes[-1].legend(loc="upper left", fontsize=12)
    fig.suptitle("Something changes at half-time. How soon does the system know it? "
                 f"{len(next(iter(found.values())))} shuffled matches for every line", fontsize=15)
    return fig


if __name__ == "__main__":
    names, times = what_to_do(sys.argv[1:])
    if not sys.argv[1:]:
        names = names[:1]
    false, found, rng = {}, {}, np.random.default_rng(SEED)
    for name in names:
        print(f"{name}: measuring both teams...", flush=True)
        _, match, events, clubs, _ = load(name)
        state = play_state(match)
        series, context = measure(match, team_in_possession(match), state), context_events(match, events, state)
        lengths = (series["home", "with"][0].groupby("period")["timestamp"].max() / 60).to_dict()
        entries = the_list(series, context)
        print(f"  {len(entries)} changes, {sum(entry.confidence == 'high' for entry in entries)} with high confidence")
        if entries:
            goals = context[["home", "away"]].iloc[-1]
            who_plays = f"{clubs['home']} – {clubs['away']}" if clubs else name.replace("_", " ")
            save(draw_list(entries, context, lengths, clubs,
                           f"{who_plays} {goals['home']}–{goals['away']}: every change that the system has found"),
                 f"day34_list{'' if name == 'Sample_Game_1' else '_' + name}.png")
        if times:
            for how, lists in false_entries(series, context, times, rng).items():
                false.setdefault(how, []).extend(lists)
            for what, rows in known_changes(series, times, rng).items():
                found.setdefault(what, []).extend(rows)
    if times:
        print_tests(false, found)
        save(draw_half_time(found), "day34_half_time.png")
    show()
