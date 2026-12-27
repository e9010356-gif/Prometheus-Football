"""Day 23: how far is a team from its normal, and is the score right?

Printed checks, for both sample matches when the second one is in data/raw. In a shuffled match nothing can have
changed: how often is the score above 1 there, and is a place as far from its normal as usual_stray() says? Would the
average of all distances find the change of the away team before half-time, too? What is different after half-time?

Figure 1 (day23_score.png): two teams without the ball at the end of the first half, one as usual and one not. All
distances from the normal, and the ten places on the pitch.

Figure 2 (day23_half_time.png): the second half against the first one, both teams with and without the ball, and
where the away team stands in both halves.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from prometheus.deviation import MINUTES, PARTS, common_state, deviation, farthest, moments, whole_halves
from prometheus.display import mmss, number
from prometheus.drawing import COLORS, draw_change, draw_pitch, save, show
from prometheus.match_context import score_state, substitutions
from prometheus.metrica_adapter import AWAY_PATH, HOME_PATH, load_match
from prometheus.metrica_events import EVENTS_PATH, load_events, second_sample
from prometheus.normal_profile import LIMIT, METRICS, RANGE, compare, places_apart, usual_stray
from prometheus.phases import phase_tables, play_state
from prometheus.places import ENOUGH, FROM_CENTRE, find_places, looks
from prometheus.possession import team_in_possession
from prometheus.schema import TEAMS, normalize_direction
from prometheus.shape import BACK_LINE
from prometheus.shuffle import shuffled
from prometheus.team_metrics import match_metrics

SEED = 23
SHUFFLES = 10  # shuffled matches; with a moment every 5 minutes they give about 600 moments for each real match
NAMES = {
    "line_height": "Back line from own goal", "line_opp_gap": "Back line to opponents",
    "def_mid_gap": "Back line to midfield", "mid_att_gap": "Midfield to attack", "depth": "Depth", "width": "Width",
    "stretch_index": "Stretch index", "hull_area": "Hull area", "centroid_x": "Block height",
    "centroid_y": "Flank (to the left)", "gk_depth": "Goalkeeper from own goal", "ball_depth": "Ball from own goal",
    "ball_distance": "Nearest player to the ball", "places": "The ten places"}


def measure(match):
    """The metric tables of both teams with and without the ball, and their players once per second."""
    phases = phase_tables(match_metrics(match), team_in_possession(match), play_state(match))
    return {(team, phase): (table, looks(normalize_direction(match, team), table, team))
            for team, split in phases.items() for phase, table in split.items()}


# ---------------------------------------------------------------- matches in which nothing changes

def in_shuffled_matches(series):
    """SHUFFLES shuffled matches: the scores of all moments, how far each place is from its normal (m), and the
    scores of their second halves against the first ones."""
    rng = np.random.default_rng(SEED)
    scores, places, halves = [], [], []
    for (_, phase), (table, rows) in series.items():
        for _ in range(SHUFFLES):
            cards = shuffled(table, rows, rng)
            for *_, now, normal in moments(*cards, phase, every=5):
                if normal is not None and now.seconds >= ENOUGH:
                    distance, far = compare(now, normal, phase), places_apart(now, normal)
                    scores.append({**distance, "score": farthest(distance)[0]})
                    usual = usual_stray(far.index, phase, now.seconds, normal.seconds)
                    who = np.where(far.index <= BACK_LINE, "the back four", "everybody else")
                    places.append(pd.DataFrame({"phase": phase, "who": who, "here": far, "usual": usual}))
            both = whole_halves(*cards)
            halves.append(farthest(compare(both[2], both[1], phase))[0])
    return pd.DataFrame(scores), pd.concat(places), np.array(halves)


def average_of_all(scores):
    """The other way to make one number out of all distances: their average (root mean square)."""
    return np.sqrt((scores[PARTS] ** 2).mean(axis=1))


def print_shuffled(scores, places, halves):
    alone = (scores[METRICS].abs() > RANGE / LIMIT).any(axis=1)
    print(f"  In {SHUFFLES} shuffled matches ({len(scores)} moments) nothing has changed, but")
    print(f"    the score is above 1 in {(scores['score'] > 1).mean():.1%} of the moments (the aim is 5%), and in "
          f"{(halves > 1).sum()} of {len(halves)} second halves against the first one")
    print(f"    at least one metric is outside of its own normal range in {alone.mean():.0%} of the moments")
    squares = (places[["here", "usual"]] ** 2).groupby([places["phase"], places["who"]], sort=False).mean()
    print("  How far one of the ten places is from its normal there (here), and what usual_stray() says (usual), in m")
    print(np.sqrt(squares).round(1).unstack("phase").swaplevel(axis=1)[["with", "without"]]
          .rename_axis(index=None, columns=[None, None]).to_string())


# ---------------------------------------------------------------- the real match

def print_real(series, shuffled_scores):
    """How often is the score above 1, and would the average of all distances see the same?"""
    edge = average_of_all(shuffled_scores).quantile(0.95)  # 1 in 20, like the score
    every = {key: deviation(*tables, key[1]).dropna(subset=["score"]) for key, tables in series.items()}
    outside = pd.concat([table["score"] > 1 for table in every.values()])
    print(f"  In the real match the score is above 1 in {outside.mean():.1%} of {len(outside)} moments:")
    for (team, phase), table in every.items():
        for period, half in table.groupby("period"):
            most = half.loc[half["score"].idxmax()]
            print(f"    {team} {phase} the ball, period {period}: {(half['score'] > 1).sum():2} of {len(half)}, "
                  f"most of all {most['score']:.1f} at {mmss(most['timestamp'])} ({NAMES[most['what']].lower()})")
    for (team, phase), table in every.items():
        last = table[table["period"] == 1].iloc[-5:]
        if (last["score"] > 1).all():
            print(f"  {team} {phase} the ball in the last 5 moments of period 1: score "
                  + " ".join(f"{score:.1f}" for score in last["score"]) + ", but the average of all distances "
                  + " ".join(f"{value:.1f}" for value in average_of_all(last) / edge) + " (1 = its own edge)")


def print_halves(series, score):
    """The second half against the first one: all moments, and only those with the same score of the match."""
    print("  The second half against the first one, 1 = the edge")
    for (team, phase), (table, rows) in series.items():
        halves = whole_halves(table, rows)
        distance = compare(halves[2], halves[1], phase)
        most = distance.abs().sort_values(ascending=False)
        state = score[f"{team}_state"]
        common = common_state(table, state)
        same = whole_halves(table, rows, state == common)
        print(f"    {team} {phase} the ball: " + ", ".join(f"{NAMES[part].lower()} {distance[part]:+.1f}"
                                                           for part in most.index[:3])
              + f"; only while {common}: {farthest(compare(same[2], same[1], phase))[0]:.1f}")


# ---------------------------------------------------------------- figure 1

def draw_distances(ax, distance, color):
    """One bar per metric and one for the places, from the normal (0) to the edge (1) and beyond."""
    score, what = farthest(distance)
    order = [part for part in NAMES if part in distance.index][::-1]
    ax.axvspan(-1, 1, color="#ececec", linewidth=0, zorder=0)
    for edge in (-1, 1):
        ax.axvline(edge, color="#707070", linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
    ax.axvline(0, color="#a0a0a0", linewidth=1, zorder=1)
    ax.barh([NAMES[part] for part in order], [distance[part] for part in order], height=0.55, zorder=2,
            color=[color if part == what else "#9a9a9a" for part in order])
    ax.annotate(f"{score:.1f}", (distance[what], NAMES[what]), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=14, fontweight="bold")
    ax.set_xlim(-1.6, 1.6)
    ax.set_xticks([-1, 0, 1], ["-1\nless than normal", "0\nnormal", "1\nmore than normal"], fontsize=10)
    ax.tick_params(length=0)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)


def draw_now(ax, now, normal, team):
    """The ten places of the last minutes, each with a line to where it normally is."""
    draw_pitch(ax)
    centre = normal.average[["centroid_x", "centroid_y"]].to_numpy()
    usual, spots = ((places[FROM_CENTRE].to_numpy(dtype=float) + centre) for places in (normal.places, now.places))
    for start, end in zip(usual, spots):
        ax.plot(*zip(start, end), color="white", linewidth=2, zorder=3)
    ax.scatter(*usual.T, s=90, facecolors="#3a7d44", edgecolors="white", linewidths=1.8, zorder=4)
    ax.scatter(*spots.T, s=430, color=COLORS[team], edgecolors="black", zorder=5)
    for spot, player in zip(spots, now.places["player_id"]):
        ax.text(*spot, number(player), ha="center", va="center_baseline", fontsize=14, fontweight="bold", zorder=6)
    ax.set_xlim(-41, 21)
    ax.set_ylim(-26, 26)
    ax.set(xticks=[], yticks=[], xlabel="", ylabel="")


def draw_two_scores(series, minute=45):
    """Both teams without the ball in the same minutes of the first half."""
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 13), layout="constrained", width_ratios=[1, 1.25])
    for (left, right), team in zip(axes, TEAMS):
        table, rows = series[team, "without"]
        now, normal = next((now, normal) for _, period, at, now, normal in moments(table, rows, "without")
                           if (period, at) == (1, minute))
        distance = compare(now, normal, "without")
        draw_distances(left, distance, COLORS[team])
        draw_now(right, now, normal, team)
        score = farthest(distance)[0]
        left.set_title(f"{team}, minutes {minute - MINUTES} to {minute}: score {score:.1f}, "
                       + ("not normal" if score > 1 else "as usual"), fontsize=14)
        right.set_title(f"the ten places are {places_apart(now, normal).mean():.1f} m from the normal ones on average",
                        fontsize=12)
    fig.suptitle("Do both teams still play as usual? Without the ball, last minutes before half-time\n"
                 "left: how far everything is from its normal; when nothing has changed, 19 of 20 times it all ends in "
                 "the grey area\nright: small circle = the normal place, line = how far the team has left it",
                 fontsize=14)
    return fig


# ---------------------------------------------------------------- figure 2

def draw_half_time(series, match):
    """Left: every metric in both halves, coloured by its distance. Right: the away team without the ball."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(17, 8.6), layout="constrained", width_ratios=[1.25, 1])
    halves = {key: whole_halves(*tables) for key, tables in series.items()}
    distance = pd.DataFrame({key: compare(both[2], both[1], key[1]) for key, both in halves.items()}).loc[list(NAMES)]
    ramp = LinearSegmentedColormap.from_list("distance", ["#ffffff", "#fde3cf", "#f47230"])
    left.imshow(distance.abs(), cmap=ramp, vmin=0, vmax=1.5, aspect="auto")
    for column, ((team, phase), both) in enumerate(halves.items()):
        for row, part in enumerate(NAMES):
            if part == "places":
                text = f"{places_apart(both[2], both[1]).mean():.1f} m away"
            else:
                was, now = (both[period].average[part] for period in (1, 2))
                text = f"{was:.0f} → {now:.0f}" if part == "hull_area" else f"{was:.1f} → {now:.1f}"
            beyond = abs(distance.iloc[row, column]) > 1
            left.text(column, row, text, ha="center", va="center", fontsize=12.5,
                      fontweight="bold" if beyond else "normal")
    left.set_xticks(range(len(halves)), [f"{team}\n{phase} the ball" for team, phase in halves], fontsize=12)
    left.set_yticks(range(len(NAMES)), NAMES.values(), fontsize=12)
    left.xaxis.tick_top()
    left.tick_params(length=0)
    left.set_xticks(np.arange(0.5, len(halves) - 1), minor=True)
    left.set_yticks(np.arange(0.5, len(NAMES) - 1), minor=True)
    left.grid(which="minor", color="white", linewidth=3)
    left.tick_params(which="minor", length=0)
    left.spines[:].set_visible(False)
    left.set_xlabel("first half → second half, in open play (in m, the hull area in m²). "
                    "The darker, the farther from the first half; bold = beyond the edge", fontsize=11)

    # With the substitutes, some names would stand on two places. So look at the time before them.
    changes = substitutions(match)
    first = changes.loc[changes["team"] == "away", "frame"].min()
    table, rows = series["away", "without"]
    rows = rows[rows["frame"] < first]
    draw_change(right, find_places(rows, rows["period"]), "period", 1, 2, "away")
    right.set_title("away without the ball after half-time, until its first substitution "
                    f"({mmss(table.loc[first, 'timestamp'])})\n"
                    "yellow = on another place than in the first half, arrow = from there", fontsize=12)
    fig.suptitle("After half-time the home team plays as before. The away team does not", fontsize=16)
    return fig


if __name__ == "__main__":
    print("Loading the match, computing every metric for both teams...", flush=True)
    match = load_match(HOME_PATH, AWAY_PATH)
    samples = {"Sample_Game_1": (match, load_events(EVENTS_PATH, match))}
    if other := second_sample():
        samples["Sample_Game_2"] = other
    measured = {}
    for name, (match, events) in samples.items():
        series = measured[name] = measure(match)
        print(f"\n{name}:", flush=True)
        shuffled_scores, *others = in_shuffled_matches(series)
        print_shuffled(shuffled_scores, *others)
        print_real(series, shuffled_scores)
        print_halves(series, score_state(events, series["home", "with"][0]))
    print()
    save(draw_two_scores(measured["Sample_Game_1"]), "day23_score.png")
    save(draw_half_time(measured["Sample_Game_1"], samples["Sample_Game_1"][0]), "day23_half_time.png")
    show()
