"""The evidence in pictures: the four charts of a record, drawn from the record alone (Day 39).

Every fact of a record brings the chart that proves it (record.py). Here they are drawn. Nobody needs the positions of the
match for that, nothing is decided any more, and nobody has to choose a picture: the fact says which one it is.

  over_time     a metric in every minute of the half, and its level before the change and after it
  on_the_pitch  the team before somebody goes to another place, and after it
  ten_places    the ten places of a team in both halves
  score         how unusual a team is in every minute, and which of these answers count

Whoever looks at them has little time. So one rule holds in all four: grey is how far it goes up and down when nothing
changes, and a colour is what there is. One only has to see whether the colour leaves the grey.

  draw()      one picture, a figure of matplotlib: what is said, when that was, the chart, and who has published the data
  pictures()  every fact of a record with the name of its picture: "1a" says what the first change is, "1b" more about it
"""
import math
import textwrap
from string import ascii_lowercase

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Rectangle

from prometheus.display import in_words, number
from prometheus.drawing import COLORS, NO_DECISION, draw_pitch
from prometheus.record import that_count
from prometheus.words import clock_in_words, facts_about, or_before_in_words, what_in_words, when_in_words

# All sizes are in inches. So the pictures look alike, however much is in them.
WIDE, EDGE = 10.5, 0.3
LEFT, RIGHT = 2.05, 0.9  # beside a chart over the clock: what it shows, and the last values
LANE, GAP = 0.26, 0.3    # one lane of the strip at the top, and the white between two charts
INK, SOFT, FINE = "#191919", "#666666", "#e7e7e7"
USUAL = "#dcdcdc"        # grey: the usual ups and downs
AS_USUAL = "#9a9a9a"     # an answer that is in there
ONLY_THE_BALL = dict(color=INK, linewidth=1.5, linestyle=(0, (4, 3)))
LOOK_HERE, WHEN = "gold", "#d95f02"
CENTRE = -7              # meters: where on the pitch the centre of a team is drawn. Everything is measured from there
VIEW = {"xlim": (-38, 24), "ylim": (-30, 30)}  # the part of the pitch around it
BEFORE = 4.4             # minutes of room in front of a half for what it remembers of the one before
SHORT = 5                # seconds: a minute with less play than this does not decide how high a chart is
HALVES = {1: "first half", 2: "second half"}
PHASES = {"without": "without the ball", "with": "with the ball"}  # without it a team is easier to read, so that is first


# ---------------------------------------------------------------- what is said

def club(record, team):
    """The name of a team, or "Home team" when nobody knows it."""
    return record["clubs"][team] if record["clubs"] else f"{team.capitalize()} team"


def half_of(record, change):
    """The half of a change, as the record knows it: how long it is, and more."""
    return next(half for half in record["halves"] if half["period"] == change["period"])


def said(record, change, fact):
    """What a picture says: the headline, what does not fit into it, and when it was. The last two are lists of lines."""
    whose, about, half = club(record, fact["team"]), fact["about"], HALVES[change["period"]]
    alone, more = change | {"facts": [fact]}, []
    if about == "metric":
        first, *more = [" → ".join(in_words(fact["metric"], fact[phase][name]) for name in ("was", "now")) + f" {words}"
                        for phase, words in PHASES.items() if fact[phase]]
        title = f"{whose}: {fact['name'].lower()} {first}"
    elif about == "players":
        times = [move["minute"] for move in fact["moves"]]
        alone |= {"kind": "players", "earliest": min(times), "latest": max(times)}
        what, *more = what_in_words(alone)
        title = f"{whose}: {what}"
    elif about == "places":
        title, more = f"{whose} stands in another way since half-time", what_in_words(alone)[1:]
    else:
        title = f"{whose} is not as usual from {clock_in_words(fact['begin'])} to {clock_in_words(fact['end'])}"
        more = [f"{fact['points']} answers \"not as usual\". " + (
            f"With {fact['needed']} it lasts" if fact["lasts"] else
            f"It would last with {fact['needed']}, but the half is over")]
    when = half if about == "count" else when_in_words(alone, half_of(record, change)["minutes"], half)
    when = [f"{when[0].upper()}{when[1:]}, at {change['score']['home']}–{change['score']['away']}, "
            f"confidence {change['confidence']}", *or_before_in_words(change)]
    if change["same_time"]:
        when += textwrap.wrap(f"At the same time: {'; '.join(change['same_time'])}", 125)
    return title, more, when


def fit(text, wide):
    """Make the letters of a text smaller when it is wider than so many inches."""
    text.set_fontsize(text.get_fontsize() / max(text.get_window_extent().width / text.figure.dpi / wide, 1))


def a_sheet(record, change, fact, body, marks, note=""):
    """A picture without its chart: what is said, room for a chart of so many inches, what the marks mean, whose data it is.

    Returns the figure, and a function that puts axes into that room: (left, top, width, height) from its upper left corner
    """
    title, more, when = said(record, change, fact)
    lines = [(record["title"], 10.5, SOFT, 0.24), (title, 16, INK, 0.38), *((line, 12, INK, 0.25) for line in more),
             *((line, 11, SOFT, 0.23) for line in when)]  # (text, its size, its colour, how far it is to the next one)
    top = EDGE - 0.08
    head = top + sum(step for *_, step in lines) + 0.2
    high = head + body + 0.9
    fig = plt.figure(figsize=(WIDE, high), facecolor="white")
    for text, size, color, step in lines:
        fit(fig.text(EDGE / WIDE, 1 - top / high, text, fontsize=size, color=color, va="top",
                     fontweight="bold" if text == title else "normal"), WIDE - 2 * EDGE)
        top += step
    fig.legend(handles=marks, loc="lower left", bbox_to_anchor=((EDGE - 0.12) / WIDE, 0.32 / high), ncols=len(marks),
               frameon=False, fontsize=10.5, handlelength=1.5, handletextpad=0.6, columnspacing=1.6, labelcolor=INK)
    foot = "   ".join(filter(None, [note, record["source"] and f"Data: {record['source']}"]))
    fit(fig.text(EDGE / WIDE, 0.17 / high, foot, fontsize=7.5, color="#8a8a8a"), WIDE - 2 * EDGE)

    def place(left, top, width, height):
        return fig.add_axes((left / WIDE, 1 - (head + top + height) / high, width / WIDE, height / high))

    return fig, place


def a_dot(color, label, size=10, **more):
    """A round mark and its words, for the list of the marks."""
    return Line2D([], [], linestyle="", marker="o", markersize=size, color=color, label=label, **more)


# ---------------------------------------------------------------- over the clock

def what_happens(ax, record, period, when=None):
    """The strip over a chart: goals, substitutions and red cards in this half, one lane for each team.

    when: (from minute, to minute, the best one or None) of the change. Then it has a lane, too
    """
    lanes, marks = {"home": 2, "away": 1}, {"goal": "o", "substitution": "^", "red_card": "s"}
    for event in record["events"]:
        if event["period"] == period and event["kind"] in marks:
            at, score = (event["minute"], lanes[event["team"]]), event["score"]
            ax.plot(*at, marks[event["kind"]], color="darkred" if event["kind"] == "red_card" else COLORS[event["team"]],
                    markeredgecolor="black", markeredgewidth=0.8, markersize=9, zorder=3, clip_on=False)
            if event["kind"] == "goal":
                ax.annotate(f"{score['home']}–{score['away']}", at, xytext=(8, 0), textcoords="offset points", va="center",
                            fontsize=10, color=INK, zorder=4)
    names = {lane: club(record, team) for team, lane in lanes.items()}
    if when:
        names[0], (begin, end, best) = "When it was", when
        ax.plot([begin, end], [0, 0], color=WHEN, linewidth=6, alpha=0.4, solid_capstyle="round", zorder=2)
        if best is not None:
            ax.plot(best, 0, "o", color=WHEN, markersize=9, zorder=3, clip_on=False)
    ax.set_yticks([*names], [*names.values()], fontsize=10.5, color=INK)
    for name in ax.get_yticklabels():
        fit(name, LEFT - EDGE - 0.1)
    ax.set(ylim=(min(names) - 0.5, 2.5), xticks=[])
    ax.grid(axis="y", color=FINE)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)


def over_the_clock(record, change, fact, name, high, marks, when=None):
    """A picture with one chart for each phase of a fact, all of them over the clock of the half, and the strip on top.

    name: what the charts show, high: how high one of them is. Returns the figure, and {phase: axes}
    """
    phases = [phase for phase in PHASES if fact[phase]]
    strip, wide = LANE * (3 if when else 2), WIDE - LEFT - RIGHT
    fig, place = a_sheet(record, change, fact, strip + (GAP + high) * len(phases) + 0.45, marks)
    what_happens(place(LEFT, 0, wide, strip), record, change["period"], when)
    axes = {phase: place(LEFT, strip + GAP + (GAP + high) * row, wide, high) for row, phase in enumerate(phases)}
    for phase, ax in axes.items():
        ax.set_ylabel("\n".join(line for words in (name, PHASES[phase]) for line in textwrap.wrap(words, 17)), rotation=0,
                      ha="left", va="center", fontsize=11, color=INK)
        ax.yaxis.set_label_coords((EDGE - LEFT) / wide, 0.5)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#c2c2c2")
    ax.set_xlabel(f"minutes of the {HALVES[change['period']]}", fontsize=10.5, color=SOFT)
    return fig, axes


def same_clock(fig, begin, end):
    """All charts of a picture show the same minutes, and only the last one names them."""
    strip, *charts = fig.axes
    strip.set_xlim(begin, end)
    for ax in charts:
        ax.set(xlim=(begin, end), xticks=range(0, math.ceil(end), 10))
        ax.tick_params(colors=SOFT, labelsize=10, length=0, labelbottom=ax is charts[-1])


def over_time(record, change, fact):
    """A metric has left its level. One dot is one minute, and a larger one has more play behind it."""
    said_of, color = [fact[phase] for phase in PHASES if fact[phase]], COLORS[fact["team"]]
    marks = [a_dot(color, "one minute (larger = more play)", 8, alpha=0.5, markeredgewidth=0),
             Line2D([], [], color=color, linewidth=3.5, label="its level")]
    if any(one["usual"] is not None for one in said_of):
        marks.append(Patch(facecolor=USUAL, label="the usual ups and downs"))
    if any(one["expected"] is not None for one in said_of):
        marks.append(Line2D([], [], label="if only the ball had moved", **ONLY_THE_BALL))
    when = (fact["begin"], fact["end"], None) if fact["pace"] == "little by little" else (
        fact["earliest"], fact["latest"], fact["minute"])
    fig, axes = over_the_clock(record, change, fact, f"{fact['name']} ({fact['unit']})", 2.1, marks, when)
    for phase, ax in axes.items():
        two_levels(ax, fact, phase, color)
    remembers = any(fact["chart"][phase]["before"] for phase in axes)
    same_clock(fig, -BEFORE if remembers else 0, len(fact["chart"]["with"]["values"]))
    if remembers:
        ax.set_xticks([-BEFORE / 2, *ax.get_xticks()], ["first\nhalf", *(f"{tick:.0f}" for tick in ax.get_xticks())])
    return fig


def two_levels(ax, fact, phase, color):
    """One chart of over_time(): every minute, the two levels, how far they may be apart, and what the ball explains."""
    said_of, own, begin, end = fact[phase], fact["chart"][phase], fact["begin"], fact["end"]
    was, now, usual, expected = (said_of[name] for name in ("was", "now", "usual", "expected"))
    first, last = fact["chart"]["behind"]
    values, play = np.array(own["values"], dtype=float), np.array(own["play"])
    minute = np.arange(len(play)) + 0.5
    behind = (minute > first) & (minute < last)
    levels = [was, now, *values[behind & (play >= SHORT)]]
    ax.scatter(minute, values, s=6 + 2.5 * play, color=color, alpha=np.where(behind, 0.5, 0.15), linewidth=0, zorder=2)
    for a, b in ((0, first), (last, len(play))):  # other minutes belong to another change of this metric
        if a < b:
            ax.text((a + b) / 2, 0.98, "another\nchange", transform=ax.get_xaxis_transform(), ha="center", va="top",
                    fontsize=10, color=SOFT)
    start = first
    if own["before"]:
        start = -BEFORE
        ax.scatter(start / 2, own["before"]["value"], s=6 + 2.5 * own["before"]["play"], color=color, alpha=0.5, linewidth=0,
                   zorder=2)
        levels.append(own["before"]["value"])
    ax.plot([start, begin, end, last], [was, was, now, now], color=color, linewidth=3.5, zorder=4, solid_capstyle="butt")
    if usual is not None:
        ax.add_patch(Rectangle((begin, was - usual), last - begin, 2 * usual, facecolor=USUAL, zorder=1))
        levels += [was - usual, was + usual]
    if expected is not None:
        ax.plot([end, last], [expected, expected], zorder=3, **ONLY_THE_BALL)
        levels.append(expected)
    low, high = min(levels), max(levels)
    ax.set_ylim(low - 0.08 * (high - low), high + 0.08 * (high - low))
    ax.grid(color=FINE, linewidth=0.8)
    ax.set_axisbelow(True)

    def write(value, at, offset, **more):
        ax.annotate(in_words(fact["metric"], value), at, xytext=offset, textcoords="offset points", va="center", zorder=5,
                    annotation_clip=False, **more)

    bold = dict(fontsize=12.5, fontweight="bold", color=INK)
    write(was, (max(start, 0) if begin > BEFORE else start, was), (3, 11), **bold,
          bbox=dict(facecolor="white", alpha=0.75, linewidth=0, pad=1))
    write(now, (last, now), (7, 0), **bold)
    if expected is not None:  # not on top of the other number
        away = max(abs(expected - now), 0.15 * (high - low))
        write(expected, (last, now + math.copysign(away, expected - now)), (7, 0), fontsize=10.5, color=SOFT)


def score(record, change, fact):
    """A team is not as usual, again and again. One column is one answer, and it looks back at the last five minutes."""
    team, period, color = fact["team"], change["period"], COLORS[fact["team"]]
    pale, points = tuple(0.65 + 0.35 * part for part in to_rgb(color)), that_count(fact, change, record["as_usual"])
    marks = [Patch(facecolor=color, label=f"not as usual: these {fact['points']} count"),
             Patch(facecolor=pale, label="not as usual"), Patch(facecolor=AS_USUAL, label="as usual"),
             Patch(facecolor=USUAL, label="the usual ups and downs"), Patch(label="no decision", **NO_DECISION)]
    fig, axes = over_the_clock(record, change, fact, "How unusual", 1.6, marks)
    for phase, ax in axes.items():
        own, = (one for one in record["as_usual"] if one["team"] == team and one["phase"] == phase)
        answers = [(minute, value) for half, minute, value in zip(own["period"], own["minute"], own["score"])
                   if half == period]
        ax.axhspan(0, 1, color=USUAL, linewidth=0, zorder=0)
        ax.axvspan(0, answers[0][0] - 0.5 if answers else 0, zorder=1, **NO_DECISION)  # nobody is asked before that
        for minute, value in answers:
            if value is None:
                ax.axvspan(minute - 0.5, minute + 0.5, zorder=1, **NO_DECISION)
            else:
                ax.bar(minute, value, 0.8, zorder=2,
                       color=AS_USUAL if value <= 1 else color if minute in points[phase] else pale)
        why = fact[phase]
        what = f"moved by {why['now']:.1f} m" if why["what"] == "places" else ", normally ".join(
            in_words(why["what"], why[name]) for name in ("now", "normal"))
        ax.set_title(f"{why['name']}: {what}", loc="right", fontsize=11, color=INK, pad=4)
        ax.set(ylim=(0, max([2, *(1.05 * value for _, value in answers if value)])), yticks=[0, 1])
    same_clock(fig, 0, math.ceil(half_of(record, change)["minutes"]))
    return fig


# ---------------------------------------------------------------- on the pitch

def a_team(ax, spots, team, look_here=()):
    """Where the players of a team stand: [(player, (meters ahead of the centre of the team, meters to the left of it))]."""
    draw_pitch(ax)
    for player, (ahead, left) in spots:
        above = 0.1 * (player in look_here)
        ax.scatter(ahead + CENTRE, left, s=330, color=LOOK_HERE if above else COLORS[team], edgecolors="black",
                   zorder=5 + above, clip_on=False)  # nobody gets lost beside the picture
        ax.text(ahead + CENTRE, left, number(player), ha="center", va="center_baseline", fontsize=12, fontweight="bold",
                color="black", zorder=5.05 + above)
    ax.set(xticks=[], yticks=[], xlabel="", ylabel="", **VIEW)
    ax.spines[:].set_visible(False)


def maps(record, change, fact, rows, marks):
    """A picture with maps of a team: for each of these phases one from before the change, and one from after it."""
    wide = (WIDE - 2 * EDGE - 0.25) / 2
    high = wide * np.ptp(VIEW["ylim"]) / np.ptp(VIEW["xlim"])
    fig, place = a_sheet(record, change, fact, (0.3 + high) * len(rows) + 0.15 * (len(rows) - 1), marks, note=(
        "Average places, measured from the centre of the team. It attacks to the right."))
    return fig, {(phase, name): place(EDGE + column * (wide + 0.25), 0.3 + row * (high + 0.45), wide, high)
                 for row, phase in enumerate(rows) for column, name in enumerate(("was", "now"))}


def on_the_pitch(record, change, fact):
    """Somebody goes to another place. Yellow: who does. The arrow begins at his old place."""
    team, moves, players = fact["team"], fact["moves"], fact["chart"]["players"]
    phases = [phase for phase in PHASES if any(move["phase"] == phase for move in moves)]
    marks = [a_dot(LOOK_HERE, "goes to another place", markeredgecolor="black"),
             a_dot(COLORS[team], "teammate", markeredgecolor="black"),
             a_dot(USUAL, "where he could be if he had not moved", 13, markeredgewidth=0)]
    fig, axes = maps(record, change, fact, phases, marks)
    for (phase, name), ax in axes.items():
        here = [move for move in moves if move["phase"] == phase]
        a_team(ax, [(one["player"], one[name][phase]) for one in players if one[name] and one[name][phase]], team,
               [move["player"] for move in here])
        ax.set_title(f"{'Before' if name == 'was' else 'After'}, {PHASES[phase]}", loc="left", fontsize=12, color=INK)
        for move in here if name == "now" else ():
            was, now = ((ahead + CENTRE, left) for ahead, left in (move["was"], move["now"]))
            if move["usual"] is not None:
                ax.add_patch(Circle(was, move["usual"], facecolor=USUAL, alpha=0.7, linewidth=0, zorder=3))
            ax.annotate("", xy=now, xytext=was, zorder=4, arrowprops=dict(arrowstyle="-|>", color="white", linewidth=2.2,
                                                                          shrinkA=0, shrinkB=10))
    return fig


def ten_places(record, change, fact):
    """A team stands in another way since half-time. Every line begins where the same place was in the first half."""
    team, color = fact["team"], COLORS[fact["team"]]
    movers = [move["player"] for other in facts_about(change, "players") for move in other["moves"]]
    marks = [a_dot(color, "who is there most", markeredgecolor="black")]
    if movers:
        marks.append(a_dot(LOOK_HERE, "who goes to another place", markeredgecolor="black"))
    marks.append(a_dot(USUAL, "where this place could be if nothing had changed", 13, markeredgewidth=0))
    fig, axes = maps(record, change, fact, [phase for phase in PHASES if fact[phase]], marks)
    for (phase, name), ax in axes.items():
        was, now = (fact["chart"][phase][which] for which in ("was", "now"))
        a_team(ax, [(one["player"], one["at"]) for one in (was if name == "was" else now)], team, movers)
        words = f"{HALVES[change['period'] - (name == 'was')].capitalize()}, {PHASES[phase]}"
        if name == "now":
            words += f": {fact[phase]['moved']:.1f} m away (usual: up to {fact[phase]['usual']:.1f})"
            for old, new in zip(was, now):
                (x, y), (to_x, to_y) = old["at"], new["at"]
                ax.add_patch(Circle((x + CENTRE, y), fact[phase]["usual"], facecolor=USUAL, alpha=0.5, linewidth=0,
                                    zorder=3))
                ax.plot([x + CENTRE, to_x + CENTRE], [y, to_y], color="white", linewidth=2.2, zorder=4)
        ax.set_title(words, loc="left", fontsize=12, color=INK)
    return fig


# ---------------------------------------------------------------- all of them

CHARTS = {"over_time": over_time, "on_the_pitch": on_the_pitch, "ten_places": ten_places, "score": score}


def draw(record, change, fact):
    """One picture: the chart of a fact. change: one of record["changes"], fact: one of its facts."""
    return CHARTS[fact["chart"]["kind"]](record, change, fact)


def pictures(record):
    """Every fact of a record: [(name of its picture, change, fact)]. The number is the one in the list of main.py."""
    return [(f"{place}{letter}", change, fact) for place, change in enumerate(record["changes"], start=1)
            for letter, fact in zip(ascii_lowercase, change["facts"])]
