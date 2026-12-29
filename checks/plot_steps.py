"""Day 29: when did it change? The steps of made-up halves, in which the answer is known.

    python checks/plot_steps.py

It needs no match. Every half is made up: 47 minutes in which a team has the ball for some seconds at a time, about as
often and as long as in the sample matches. Every spell with the ball strays from the level of the team, and how far is
a matter of luck. The unit is the one of the engine: 1 = as far as the average of one minute of play usually strays
(normal_profile.MINUTE_NOISE), for example 2.3 m of width without the ball.

Printed:
  - does find_steps() (steps.py) find the same steps as the library ruptures? (pip install -e ".[dev]")
  - when nothing changes, how often is there a step anyway?
  - with one step in the middle: how often is it found, how far off is its moment, and does the answer say so?
  - what happens with one value per second instead of one per minute?

Figure 1 (day29_steps.png): six halves, what is true and what is found.
Figure 2 (day29_how_exact.png): how large a change has to be, for one metric and for four that change together.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import chdtrc

from prometheus.display import mmss
from prometheus.drawing import save, show
from prometheus.normal_profile import MINUTE_NOISE
from prometheus.steps import SHORTEST, find_steps

SEED = 29
MINUTES = 47
SPELL, PAUSE = 9.5, 24       # seconds with the ball, and until the team has it again, on average
MIDDLE = 25                  # the minute of the step
SIZES = [0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6]
TOGETHER = 4                 # metrics that change together
HALVES = 400                 # for every line of the table
VALUE, TRUE, FOUND = "#9a9a9a", "black", "#d95f02"
ONE, FOUR = "#3f9bbf", "#08306b"


# ---------------------------------------------------------------- made-up halves

def a_half(rng, level=lambda minute: 0 * minute, metrics=1):
    """One phase of a half, second by second: the clock (min) of every second that is played, and its values.

    level: what is normal for the team at every moment; the spells stray around it
    """
    most = 60 * MINUTES  # more spells than there can be
    lasts, pauses = rng.exponential(SPELL, most), rng.exponential(PAUSE, most)
    begins = np.cumsum(lasts + pauses) - lasts
    second = np.arange(60 * MINUTES) + 0.5
    spell = np.searchsorted(begins, second, side="right") - 1
    plays = (spell >= 0) & (second < (begins + lasts)[spell])
    # A spell strays farther than a minute of play, in which there are several of them.
    strays = rng.normal(0, np.sqrt(60 / (2 * SPELL)), (most, metrics))
    clock = second[plays] / 60
    return clock, level(clock)[:, None] + strays[spell[plays]]


def per_minute(clock, values):
    """The average of every minute, and how many minutes of play are behind it."""
    minute = clock.astype(int)
    seconds = np.bincount(minute, minlength=MINUTES)
    totals = np.column_stack([np.bincount(minute, column, minlength=MINUTES) for column in values.T])
    with np.errstate(invalid="ignore"):  # 0 / 0: nothing was played
        return totals / seconds[:, None], seconds / 60


def a_step(size, begin=MIDDLE, end=np.inf):
    return lambda minute: np.where((minute >= begin) & (minute < end), size, 0)


def little_by_little(size, begin):
    return lambda minute: size * np.clip((minute - begin) / (MINUTES - begin), 0, 1)


def every_second(clock, values):
    """The steps when every second counts as a new throw of the dice, with the usual price for that, 2 ln(n)."""
    strays = (values - values.mean()) / values.std()
    return find_steps(strays, np.ones(len(clock)), luck=chdtrc(1, 2 * np.log(len(clock))), shortest=2)


# ---------------------------------------------------------------- how good is it?

def the_same_as_ruptures(rng, times):
    """In how many made-up halves does ruptures find the same steps? None: it is not installed."""
    try:
        import ruptures
    except ImportError:
        return None
    price, same = 8, 0
    for _ in range(times):
        size, begin = rng.uniform(0, 5), rng.integers(5, MINUTES - 5)
        values, _ = per_minute(*a_half(rng, a_step(size, begin)))
        values = np.nan_to_num(values)  # every minute counts the same here: ruptures does not know better
        theirs = ruptures.Pelt(model="l2", min_size=SHORTEST, jump=1).fit(values).predict(pen=price)
        ours = find_steps(values, np.ones(MINUTES), luck=chdtrc(1, price))["minute"]
        same += theirs == [*ours, MINUTES]
    return same


def false_steps(rng, metrics, times=1000):
    """The share of halves with a step, although nothing changes."""
    return np.mean([len(find_steps(*per_minute(*a_half(rng, metrics=metrics)))) > 0 for _ in range(times)])


def one_step(rng, size, metrics):
    """HALVES halves with a step in the middle: how often it is found, and how exact its moment is."""
    nearest = []
    for _ in range(HALVES):
        steps = find_steps(*per_minute(*a_half(rng, a_step(size), metrics)))
        if len(steps):
            nearest.append(steps.loc[(steps["minute"] - MIDDLE).abs().idxmin()])
    nearest = pd.DataFrame(nearest)
    off = (nearest["minute"] - MIDDLE).abs()
    inside = (nearest["earliest"] <= MIDDLE) & (nearest["latest"] >= MIDDLE)
    return {"found (%)": 100 * len(nearest) / HALVES, "typically off by (min)": off.median(),
            "9 of 10 by at most": off.quantile(0.9), "earliest to latest (min)":
            (nearest["latest"] - nearest["earliest"]).median(), "true one inside (%)": 100 * inside.mean()}


# ---------------------------------------------------------------- the figures

def the_middle_one(rng, level, times=99):
    """Of many halves like this the one that is most like the others: neither lucky nor unlucky.

    They are put in order by their steps, how many there are and how sure their moments are. With no steps at all it is
    the number of steps that one value per second would give.
    """
    def order(half):
        steps = find_steps(*per_minute(*half))
        return len(steps), (steps["latest"] - steps["earliest"]).sum() or len(every_second(*half))

    return sorted((a_half(rng, level) for _ in range(times)), key=order)[times // 2]


def in_words(steps):
    """What is found, for the title of a picture."""
    if len(steps) == 1:
        step, = steps.itertuples()
        return f"at {mmss(60 * step.minute)} (possible from {mmss(60 * step.earliest)} to {mmss(60 * step.latest)})"
    return " and ".join(f"at {mmss(60 * minute)}" for minute in steps["minute"]) or "no step"


def draw_half(ax, half, level, title):
    """One made-up half, once per minute: the values, what is true, and the line that is found."""
    values, play = per_minute(*half)
    steps, minute = find_steps(values, play), np.arange(MINUTES)
    ax.scatter(minute + 0.5, values, s=12 + 170 * play, color=VALUE, alpha=0.75, linewidth=0, zorder=2)
    for step in steps.itertuples():
        ax.axvspan(step.earliest, step.latest, color=FOUND, alpha=0.16, linewidth=0, zorder=0)
    draw_line(ax, minute + 0.5, values[:, 0], play, steps["minute"])
    clock = np.linspace(0, MINUTES, 60 * MINUTES)
    ax.plot(clock, level(clock), color=TRUE, linewidth=1.6, linestyle=(0, (5, 3)), zorder=4)
    ax.set_title(f"{title}\nfound: {in_words(steps)}", loc="left", fontsize=12.5)


def draw_line(ax, clock, values, play, borders):
    """The line with its steps: between two of them the average of all values, each as often as its play."""
    edges = [0, *borders, len(clock)]
    levels = [np.average(np.nan_to_num(values[a:b]), weights=play[a:b]) for a, b in zip(edges, edges[1:])]
    ends = [0, *(clock[border] - 0.5 * (clock[1] - clock[0]) for border in borders), MINUTES]
    ax.stairs(levels, ends, baseline=None, color=FOUND, linewidth=3.2, zorder=3)


def draw_halves(rng):
    """Figure 1: six halves."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.6), sharex=True, sharey=True, layout="constrained")
    (nothing, large, small), (back, slow, seconds) = axes

    usual = the_middle_one(rng, a_step(0))
    draw_half(nothing, usual, a_step(0), "Nothing changes")
    for ax, level, title in ((large, a_step(4), "A large step at 25:00"),
                             (small, a_step(2), "Half as large"),
                             (back, a_step(4, 20, 28), "There at 20:00 and back at 28:00"),
                             (slow, little_by_little(4, 15), "Little by little from 15:00 on, no sudden step at all")):
        draw_half(ax, the_middle_one(rng, level), level, title)

    clock, values = usual
    steps = every_second(clock, values)
    seconds.scatter(clock, values, s=5, color=VALUE, alpha=0.6, linewidth=0, zorder=2)
    edges = [0, *steps["minute"], len(clock)]
    seconds.stairs([values[a:b].mean() for a, b in zip(edges, edges[1:])], [0, *clock[steps["minute"]], MINUTES],
                   baseline=None, color=FOUND, linewidth=2, zorder=3)
    seconds.axhline(0, color=TRUE, linewidth=1.6, linestyle=(0, (5, 3)), zorder=4)
    seconds.set_title(f"The first half again, with one value per second\nfound: {len(steps)} steps, all of them wrong",
                      loc="left", fontsize=12.5)

    for ax in axes.flat:
        ax.set(xlim=(0, MINUTES), ylim=(-5, 8.5))
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("Period clock (min)", fontsize=11.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("1 = as far as a minute of play strays", fontsize=11.5)
    legend = [plt.Line2D([], [], marker="o", linestyle="", color=VALUE, markersize=9,
                         label="one minute (the larger, the more play)"),
              plt.Line2D([], [], color=TRUE, linewidth=1.6, linestyle=(0, (5, 3)), label="what is true"),
              plt.Line2D([], [], color=FOUND, linewidth=3.2, label="what is found"),
              plt.Rectangle((0, 0), 1, 1, color=FOUND, alpha=0.16, linewidth=0, label="the step may be anywhere here")]
    fig.legend(handles=legend, loc="outside lower center", ncols=4, fontsize=11.5)
    fig.suptitle("When does the level change? Six made-up halves, in which the answer is known", fontsize=15)
    return fig


def draw_how_exact(tables):
    """Figure 2: how often a step is found, and how far off its moment is, by its size."""
    fig, (found, off) = plt.subplots(1, 2, figsize=(14, 5.6), layout="constrained")
    for (metrics, table), color in zip(tables.items(), (ONE, FOUR)):
        name = "one metric" if metrics == 1 else f"{metrics} metrics that change together"
        style = dict(color=color, linewidth=3, marker="o", markersize=8, label=name)
        found.plot(table.index, table["found (%)"], **style)
        often = table[table["found (%)"] >= 50]  # what is hardly ever found has no moment worth a line
        off.plot(often.index, often["9 of 10 by at most"], **style)
    found.set(ylim=(0, 103), ylabel="% of the halves")
    found.set_title("How often is the step found?", loc="left", fontsize=13)
    off.set(ylim=(0, 14), ylabel="minutes")
    off.set_title("How far off is its moment? 9 of 10 are nearer", loc="left", fontsize=13)
    for ax in (found, off):
        ax.set_xlim(0, max(SIZES) + 0.2)
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=11.5, frameon=False, loc="lower right" if ax is found else "upper right")
    fig.supxlabel("size of the step: 1 = as far as a minute of play strays, for example "
                  f"{MINUTE_NOISE['without']['width']} m of width without the ball", fontsize=12)
    fig.suptitle(f"A step after {MIDDLE} of {MINUTES} minutes: a large one is found to the minute, a small one only "
                 "when several metrics show it", fontsize=14)
    return fig


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    same = the_same_as_ruptures(rng, 300)
    print("ruptures is not installed: no comparison" if same is None else
          f"The same steps as the library ruptures in {same} of 300 made-up halves")

    print("Nothing changes: a step anyway in "
          + " and in ".join(f"{false_steps(rng, metrics):.0%} of the halves with {metrics} metric{'s'[:metrics - 1]}"
                            for metrics in (1, TOGETHER)))
    counts = [len(every_second(*a_half(rng))) for _ in range(50)]
    print(f"The same with one value per second: {np.mean(counts):.0f} steps in every half, none of them true")

    noise = MINUTE_NOISE["without"]
    print(f"\nOne step after {MIDDLE} of {MINUTES} minutes, {HALVES} halves for each line. A step of 1 is, for "
          f"example, {noise['width']} m of width\nor {noise['line_opp_gap']} m from the back line to the opponents, "
          "both without the ball:")
    tables = {}
    for metrics in (1, TOGETHER):
        table = pd.DataFrame({size: one_step(rng, size, metrics) for size in SIZES}).T
        tables[metrics] = table
        print(table.round().astype(int).rename_axis(
            columns="one metric" if metrics == 1 else f"{metrics} metrics together").to_string(), flush=True)

    save(draw_halves(rng), "day29_steps.png")
    save(draw_how_exact(tables), "day29_how_exact.png")
    show()
