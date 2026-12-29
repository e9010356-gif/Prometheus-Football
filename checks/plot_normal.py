"""Day 22: what is normal for a team, and how far from it is far?

Printed checks, for both sample matches when the second one is in data/raw: how often is the average of the
last minutes within its normal range? How long should a half learn, and does it help the second half to
remember the first one? Does this match say the same as MINUTE_NOISE, and what if every half had to find out
for itself how much it strays? How far are the ten places from the normal ones later on?

Figure 1 (day22_normal_range.png): the away team without the ball over the whole match, three metrics with
their normal ranges. Its width stays inside nearly all the time, the other two leave it.

Figure 2 (day22_normal_places.png): both teams without the ball. The ten normal places of each half, and where
they are in the later minutes of that half.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle
from matplotlib.patheffects import withStroke

from prometheus.display import number
from prometheus.drawing import COLORS, draw_pitch, mark_goals, save, show
from prometheus.event_metrics import score_timeline
from prometheus.metrica_adapter import AWAY_PATH, FPS, HOME_PATH, load_match
from prometheus.metrica_events import EVENTS_PATH, load_events, second_sample
from prometheus.normal_profile import (METRICS, MINUTE_NOISE, RANGE, START, learn, match_normals, minute_noise, mix,
                                       normal_over_time, usual_distance)
from prometheus.phases import phase_tables, play_state
from prometheus.places import ENOUGH, FROM_CENTRE, average_places, find_places, looks
from prometheus.possession import team_in_possession
from prometheus.schema import TEAMS, normalize_direction
from prometheus.team_metrics import match_metrics
from prometheus.time_windows import PHASE_COVERAGE, window_means, window_seconds

MINUTES = 5                                 # the average that is judged in both figures
CIRCLE = {"with": 7.7, "without": 6.2}      # meters: 95% of the places of both sample matches are nearer to the normal
TEAM, PHASE = "away", "without"             # figure 1
PANELS = {"width": "Width (m)", "line_height": "Back line from\nown goal line (m)",
          "ball_distance": "Nearest player\nto the ball (m)"}


def measure(match):
    """The metric tables of both teams with and without the ball, and their players once per second."""
    phases = phase_tables(match_metrics(match), team_in_possession(match), play_state(match))
    seen = {(team, phase): looks(normalize_direction(match, team), table, team)
            for team, split in phases.items() for phase, table in split.items()}
    return phases, seen


def tables_of(phases):
    """[(phase, table)] of both teams."""
    return [(phase, table) for split in phases.values() for phase, table in split.items()]


# ---------------------------------------------------------------- the checks

def away_from_normal(table, phase, minutes):
    """The average of the last minutes minus the normal, in usual distances. One row per frame."""
    normal = normal_over_time(table, minutes)
    usually = usual_distance(phase, window_seconds(table, minutes), normal["seconds"])
    return (window_means(table, METRICS, minutes, PHASE_COVERAGE) - normal[METRICS]) / usually


def share_inside(distances):
    """How often are the values not more than RANGE usual distances away? Moments without an answer do not count."""
    values = np.concatenate([table.to_numpy().ravel() for table in distances])
    return (np.abs(values[~np.isnan(values)]) <= RANGE).mean()


def typical_noise(tables, wanted):
    """The minute_noise() of a phase, typical value of all halves in these tables."""
    halves = [half for phase, table in tables if phase == wanted for _, half in table.groupby("period")]
    return np.exp(np.log(pd.DataFrame([minute_noise(half) for half in halves])).mean())


def print_ranges(tables, other=None):
    """The normal range has to hold about 95% of the averages, if nothing ever changed.

    other: the tables of another match. With its noise the result has to be the same.
    """
    rows = {}
    for minutes in (1, 3, 5, 10):
        away = [(phase, table, away_from_normal(table, phase, minutes)) for phase, table in tables]
        shares = {"MINUTE_NOISE": share_inside([distances for *_, distances in away])}
        # What if every half had to find out from its first minutes how much it strays?
        shares[f"the noise of its own first {START} minutes"] = share_inside(
            [distances.loc[half.index] * pd.Series(MINUTE_NOISE[phase])
             / minute_noise(half[half["timestamp"] <= 60 * START])
             for phase, table, distances in away for _, half in table.groupby("period")])
        if other:
            shares["the noise of the other match"] = share_inside(
                [distances * pd.Series(MINUTE_NOISE[phase]) / typical_noise(other, phase)
                 for phase, _, distances in away])
        rows[f"{minutes} min"] = {way: f"{share:.1%}" for way, share in shares.items()}
    print("  How often is the average of the last minutes within its normal range, with")
    print(pd.DataFrame(rows).to_string())


def apart(one, other, phase):
    """How far two averages are apart, all metrics together: 1 = the usual distance of one minute of play."""
    return np.sqrt((((one - other) / pd.Series(MINUTE_NOISE[phase])) ** 2).mean())


def together(distances):
    """One number for many distances: the root mean square."""
    return np.sqrt(np.nanmean(np.square(distances)))


def print_learning(tables):
    """How far is what we know after some minutes from the rest of the half?"""
    def split(half, minute):
        """The half until this minute, and the average of the rest."""
        return half[half["timestamp"] <= 60 * minute], half.loc[half["timestamp"] > 60 * minute, METRICS].mean()

    alone, ways = {}, {}
    for minute in (3, 5, 10, 15, 20, 25):
        parts = [(phase, *split(half, minute)) for phase, table in tables for _, half in table.groupby("period")]
        alone[f"{minute} min"] = [together([apart(learn(first).average, rest, phase) for phase, first, rest in parts])]
    for minute in (2, 5, 10, 15):
        found = {"only its own play so far": [], "only the first half": [], "both (mix)": []}
        for phase, table in tables:
            first = learn(table[table["period"] == 1])
            so_far, rest = split(table[table["period"] == 2], minute)
            own = learn(so_far)
            for way, normal in zip(found, (own, first, mix(first, own))):
                found[way].append(apart(normal.average, rest, phase))
        ways[f"{minute} min"] = {way: together(distances) for way, distances in found.items()}
    print("  How far is what we know from the rest of the half? (1 = the usual distance of one minute of play)")
    print(pd.DataFrame(alone, index=["a half that has seen its first"]).round(2).to_string())
    print(pd.DataFrame(ways).rename_axis(columns="the second half after").round(2).to_string())


def print_noise(tables):
    """Does this match say the same as MINUTE_NOISE, and how sure is a single half?"""
    measured = pd.DataFrame({(phase, name): values for phase, used in MINUTE_NOISE.items()
                             for name, values in (("used", pd.Series(used)), ("here", typical_noise(tables, phase)))})
    print("  MINUTE_NOISE (used), and what this match says (here)")
    print(measured.round(2).to_string())
    halves = [(pd.Series(MINUTE_NOISE[phase]), half) for phase, table in tables for _, half in table.groupby("period")]
    whole = np.log(pd.DataFrame([minute_noise(half) / used for used, half in halves]))
    start = np.log(pd.DataFrame([minute_noise(half[half["timestamp"] <= 60 * START]) / used for used, half in halves]))
    print(f"  one half alone is {together(whole):.0%} away from it, its first {START} minutes {together(start):.0%} "
          f"(on average they say {np.exp(start.to_numpy().mean()):.0%} of it)")


def later_places(rows, normal, period):
    """The ten places in every MINUTES minutes of a half after its normal was learned: [(minute, places)].

    rows: from looks(). Every map starts from the normal places, so place 3 is the same place in both.
    """
    half, found = rows[rows["period"] == period], []
    minute = half["timestamp"] / 60
    for begin in np.arange(START, minute.max() - MINUTES / 2, MINUTES):  # the last one may be shorter
        part = half[(minute > begin) & (minute <= begin + MINUTES)]
        if part["frame"].nunique() >= ENOUGH:
            found.append((begin, average_places(find_places(part, known=normal.places))))
    return found


def distance(places, others):
    """How far every place is from the same place in another map, in meters."""
    return np.hypot(*(places[FROM_CENTRE] - others[FROM_CENTRE]).to_numpy(dtype=float).T)


def print_places(seen, normals):
    """How far is one of the ten places from its normal later on, and when are they farthest away, all together?"""
    print(f"  How far are the ten places from the normal ones in the later {MINUTES}-minute averages?")
    for wanted, circle in CIRCLE.items():
        away = {(team, period, minute): distance(places, normal.places)
                for (team, phase, period), normal in normals.items() if phase == wanted
                for minute, places in later_places(seen[team, phase], normal, period)}
        single = np.concatenate(list(away.values()))
        team, period, minute = max(away, key=lambda key: away[key].mean())
        print(f"    {wanted} the ball: one place {np.median(single):.1f} m (median), "
              f"{(single <= circle).mean():.0%} within {circle} m; most of all {team} in period {period}, minutes "
              f"{minute:.0f} to {minute + MINUTES:.0f}: {away[team, period, minute].mean():.1f} m on average")


def print_checks(name, phases, seen, normals, other=None):
    print(f"\n{name}:")
    print_ranges(tables_of(phases), other)
    print_learning(tables_of(phases))
    print_noise(tables_of(phases))
    print_places(seen, normals)


# ---------------------------------------------------------------- figure 1

def draw_ranges(phases, goals):
    """The average of the last minutes and its normal range over the whole match, one row for each metric."""
    table, color = phases[TEAM][PHASE], COLORS[TEAM]
    normal, now = normal_over_time(table, MINUTES), window_means(table, list(PANELS), MINUTES, PHASE_COVERAGE)
    around = RANGE * usual_distance(PHASE, window_seconds(table, MINUTES), normal["seconds"])

    fig, axes = plt.subplots(len(PANELS), 2, figsize=(16, 9.6), sharex="col", sharey="row", layout="constrained")
    for row, (metric, label) in zip(axes, PANELS.items()):
        lines = pd.DataFrame({"now": now[metric], "normal": normal[metric], "low": normal[metric] - around[metric],
                              "high": normal[metric] + around[metric]})
        lines = lines.where(now[metric].notna())  # no average, no range
        for ax, (period, half) in zip(row, lines.groupby(table["period"])):
            known = half.dropna()
            inside = known["now"].between(known["low"], known["high"]).mean()
            half = half[::FPS]  # one point per second is enough for the picture
            minute = table.loc[half.index, "timestamp"] / 60
            ax.fill_between(minute, half["low"], half["high"], color="#dcdcdc", linewidth=0, label="normal range")
            ax.plot(minute, half["normal"], color="#707070", linewidth=1.2, linestyle="--", label="normal")
            ax.plot(minute, half["now"], color=color, linewidth=2.2, label=f"average of the last {MINUTES} minutes")
            for edge, beyond in (("high", half["now"] > half["high"]), ("low", half["now"] < half["low"])):
                ax.fill_between(minute, half[edge], half["now"], where=beyond, color=color, alpha=0.5, linewidth=0,
                                interpolate=True)
            ax.set_title(f"inside {inside:.0%} of the time", loc="right", fontsize=11, color="#505050")
            ax.grid(alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
        row[0].set_ylabel(label, fontsize=12)
    for column, period, title in zip(axes.T, (1, 2), ("First half", "Second half")):
        column[0].set_title(title, fontsize=13)
        column[-1].set_xlabel("Period clock (min)", fontsize=11)
        mark_goals(column, goals, period, color="#404040", zorder=1)
    fig.legend(*axes[0, 1].get_legend_handles_labels(), loc="outside lower center", ncols=3, fontsize=12)
    fig.suptitle(f"The {TEAM} team {PHASE} the ball: does it still play as usual?\n"
                 "the first half has to learn first what is normal, the second half begins with what the first one "
                 "has taught", fontsize=15)
    return fig


# ---------------------------------------------------------------- figure 2

def draw_normal_places(ax, rows, normal, period, team):
    """The normal places of a team in one half, and where they are later. Yellow, with the minute: outside."""
    draw_pitch(ax)
    centre, circle = normal.average[["centroid_x", "centroid_y"]].to_numpy(), CIRCLE[PHASE]
    spots, outside = (normal.places[FROM_CENTRE] + centre).to_numpy(), []
    for spot, player in zip(spots, normal.places["player_id"]):
        ax.add_patch(Circle(spot, circle, facecolor="white", alpha=0.16, linewidth=0, zorder=2))
        ax.add_patch(Circle(spot, circle, fill=False, edgecolor="white", linewidth=1, zorder=3))
        ax.text(*spot, number(player), ha="center", va="center_baseline", fontsize=17, fontweight="bold",
                color="white", zorder=7, path_effects=[withStroke(linewidth=3, foreground="black")])
    for minute, places in later_places(rows, normal, period):
        far = distance(places, normal.places) > circle
        now = (places[FROM_CENTRE] + centre).to_numpy()
        ax.scatter(*now[~far].T, s=50, color=COLORS[team], edgecolors="black", linewidths=0.8, zorder=5)
        outside += [(minute, start, end) for start, end in zip(spots[far], now[far])]
    for minute, start, end in outside:
        ax.plot(*zip(start, end), color="gold", linewidth=1.3, zorder=4)
        ax.scatter(*end, s=70, color="gold", edgecolors="black", linewidths=0.8, zorder=6)
        # The minute stands above its dot, and below it when another yellow dot is right above.
        below = any(np.hypot(*(end - other)) < 3 and other[1] > end[1] for _, _, other in outside)
        ax.annotate(f"{minute:.0f}'", end, xytext=(5, -15 if below else 5), textcoords="offset points", color="gold",
                    fontsize=11, fontweight="bold", zorder=8,
                    path_effects=[withStroke(linewidth=2.5, foreground="black")])
    ax.set_xlim(-42, 24)
    ax.set_ylim(-28, 28)
    ax.set(xticks=[], yticks=[], xlabel="", ylabel="")
    ax.set_title(f"{team}, {'first' if period == 1 else 'second'} half: {len(outside)} outside", fontsize=13)


if __name__ == "__main__":
    print("Loading the match, computing every metric for both teams...", flush=True)
    match = load_match(HOME_PATH, AWAY_PATH)
    phases, seen = measure(match)
    normals, _ = match_normals(phases, seen)
    second = second_sample()
    others = measure(second[0]) if second else None

    print_checks("Sample_Game_1", phases, seen, normals, other=tables_of(others[0]) if others else None)
    if others:
        print_checks("Sample_Game_2", *others, match_normals(*others)[0], other=tables_of(phases))
    print()

    save(draw_ranges(phases, score_timeline(load_events(EVENTS_PATH, match))), "day22_normal_range.png")

    fig, axes = plt.subplots(2, 2, figsize=(14, 12.9), layout="constrained")
    for row, team in zip(axes, TEAMS):
        for ax, period in zip(row, (1, 2)):
            draw_normal_places(ax, seen[team, PHASE], normals[team, PHASE, period], period, team)
    fig.suptitle(f"The ten normal places {PHASE} the ball, and where they are in the later {MINUTES}-minute averages\n"
                 f"circle = {CIRCLE[PHASE]} m, 19 of 20 dots of two matches are inside; yellow = outside, with the "
                 "minute in which its average begins", fontsize=14)
    save(fig, "day22_normal_places.png")
    show()
