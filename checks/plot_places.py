"""Day 20: where do the players of a team stand on average, and who stands there?

Printed checks, for both sample matches when the second one is in data/raw:
places.py looks for ten places, not for ten names. Does it end at the same places when it
starts somewhere else? How far do they move from the first to the second half, and how far would
the names move? And how far do they move all the time, from ten minutes to the next ten? A change
has to be larger than that before it means anything.

Figure 1 (day20_names_or_places.png): the away team, without the ball. First the simple way, one
average per name. Then its ten places before and after some of its players change places, although
nobody comes on.

Figure 2 (day20_places.png): both teams over the whole match. Where the places are without the ball,
where they go with it, and who stands on each of them, minute by minute.

Figure 3 (day20_zones.png): in which zones the ball is while a team has it.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from scipy.optimize import linear_sum_assignment

from prometheus.display import AWAY_COLOR, FIG_DIR, HOME_COLOR, mmss
from prometheus.match_context import substitutions
from prometheus.metrica_adapter import AWAY_PATH, GOALKEEPERS, HOME_PATH, load_match
from prometheus.phases import phase_tables, play_state
from prometheus.pitch import HALF_LENGTH, HALF_WIDTH, draw_pitch
from prometheus.places import FROM_CENTRE, average_places, find_places, looks, places_moved, settle
from prometheus.possession import team_in_possession
from prometheus.schema import BALL, normalize_direction
from prometheus.shape import FRONT_LINE
from prometheus.team_metrics import match_metrics
from prometheus.time_windows import PHASE_COVERAGE
from prometheus.zones import LANE_EDGES, LANES, THIRD_EDGES, THIRDS, zone_shares

COLORS = {"home": HOME_COLOR, "away": AWAY_COLOR}
PHASES = ("without", "with")
STARTS = 8      # other starting points
MINUTES = 10    # the normal ups and downs: from ten minutes to the next ten
STEP = 2.5      # minutes between two of these comparisons
NEAR = 5        # meters

# Figure 1: three times of the match, (period, from, to) in seconds. At 40:03 of the first half the ball goes
# out. While the goalkeeper waits with the goal kick, player 17 runs from the left to the right side.
STAGES = {"before": (1, 0, 40 * 60 + 3), "short": (1, 40 * 60 + 31, 48 * 60), "after": (2, 0, 23 * 60 + 33)}

# Figure 2: the players of the two stories get a colour, everybody else is gray.
STORY = {"home": {"Player7": "#257de0", "Player12": "#f47230"},
         "away": {"Player17": "#257de0", "Player18": "#f47230", "Player20": "#00b894", "Player22": "#f2a600"}}


def number(player):
    """The number on the shirt: Player12 -> 12."""
    return player.replace("Player", "").strip()


def all_looks(match):
    """{(team, phase): rows of looks()} for one match, and {team: the ball while this team has it}."""
    owner, state = team_in_possession(match), play_state(match, GOALKEEPERS)
    phases = phase_tables(match_metrics(match, GOALKEEPERS), owner, state)
    rows, ball = {}, {}
    for team, goalkeeper in GOALKEEPERS.items():
        view = normalize_direction(match, goalkeeper)
        for phase in PHASES:
            rows[team, phase] = looks(view, phases[team][phase], team, goalkeeper)
        has_it = phases[team]["with"]["ball_depth"].dropna().index
        ball[team] = view[view["team"] == BALL].set_index("frame").loc[has_it]
    return rows, ball


# ---------------------------------------------------------------- the checks

def apart(places, others):
    """How far each place is from its partner in another map; the pairs are chosen so that they fit best."""
    away = np.hypot(*(places[FROM_CENTRE].to_numpy()[:, None] - others[FROM_CENTRE].to_numpy()).transpose(2, 0, 1))
    pairs = linear_sum_assignment(away ** 2)
    return away[pairs]


def from_other_starts(rows, stands):
    """Start from STARTS moments of the match instead of the averages of the names: how far away are the results?"""
    found, frames = average_places(stands), rows["frame"].unique()
    result = []
    for frame in frames[len(frames) // (2 * STARTS)::len(frames) // STARTS][:STARTS]:
        start = rows.loc[rows["frame"] == frame, FROM_CENTRE].reset_index(drop=True)
        result.append(apart(found, settle(rows, start)[0]).max())
    return np.array(result)


def names_moved(rows):
    """How far the average of a name moves from the first to the second half: everybody with a minute in both."""
    names = rows.groupby(["period", "player_id"])[FROM_CENTRE].mean()
    seconds = rows.groupby(["period", "player_id"]).size()
    both = seconds[1][seconds[1] >= 60].index.intersection(seconds[2][seconds[2] >= 60].index)
    way = names.loc[2].loc[both] - names.loc[1].loc[both]
    return np.hypot(way["ahead"], way["left"])


def normal_moves(rows):
    """(period, minute, how far each place moves): ten minutes against the next ten, all through each half."""
    found = []
    for period, half in rows.groupby("period"):
        minute = half["timestamp"] / 60
        for now in np.arange(MINUTES, minute.max() - MINUTES + STEP / 2, STEP):  # the last one may be a minute short
            around = half[(minute > now - MINUTES) & (minute <= now + MINUTES)]
            side = np.where(around["timestamp"] / 60 <= now, "before", "after")
            seconds = around["frame"].groupby(side).nunique()
            if len(seconds) == 2 and seconds.min() >= PHASE_COVERAGE * MINUTES * 60:
                average = average_places(find_places(around, side).assign(side=side), ["side"])
                found.append((period, now, places_moved(average, "before", "after").to_numpy()))
    return found


def print_checks(name, rows):
    """Are the places stable, and how far do they move?"""
    print(f"\n{name}:")
    table, normal, largest = {}, {phase: [] for phase in PHASES}, (0, "")
    for (team, phase), of_team in rows.items():
        moved = places_moved(average_places(find_places(of_team, of_team["period"]), ["period"]), 1, 2)
        others = from_other_starts(of_team, find_places(of_team))
        table[f"{team} {phase} the ball"] = {
            "same from other starts": f"{(others < 0.5).sum()} of {STARTS}", "or at most (m)": round(others.max(), 1),
            "half-time, places (m)": round(moved.mean(), 1),
            "half-time, names (m)": round(names_moved(of_team).mean(), 1)}
        for period, now, way in normal_moves(of_team):
            normal[phase].append(way)
            largest = max(largest, (way.mean(), f"{team} {phase} the ball at period {period}, {mmss(60 * now)}"))
    print(pd.DataFrame.from_dict(table, orient="index").to_string())
    print(f"  the places move all the time, from {MINUTES} minutes to the next {MINUTES} "
          "(in 95% of the cases less than):")
    for phase, ways in normal.items():
        ten, one = [way.mean() for way in ways], np.concatenate(ways)
        print(f"    {phase} the ball: average of the ten {np.median(ten):.1f} m ({np.quantile(ten, 0.95):.1f} m), "
              f"one place alone {np.median(one):.1f} m ({np.quantile(one, 0.95):.1f} m), {len(ways)} comparisons")
    print(f"    the most: {largest[1]}, {largest[0]:.1f} m on average")


# ---------------------------------------------------------------- figure 1

def draw_places(ax, spots, team, moved=(), arrows=(), ghosts=()):
    """The players at their average places, with their numbers.

    spots:  a table with x and y, one row per player (index = his name)
    moved:  players who stand somewhere else now (yellow), arrows: (from, to) for each of them
    ghosts: players who are hardly ever at their average (dashed)
    """
    draw_pitch(ax)
    for player, (x, y) in spots[["x", "y"]].iterrows():
        same = spots.index[np.hypot(spots["x"] - x, spots["y"] - y) < 2]  # nearly the same point: one label for both
        if player in ghosts:
            ax.scatter(x, y, s=430, facecolors="none", edgecolors="white", linewidths=2, linestyle="--", zorder=5)
        else:
            ax.scatter(x, y, s=430, color="gold" if player in moved else COLORS[team], edgecolors="black", zorder=5)
        if len(same) == 1:
            ax.text(x, y, number(player), ha="center", va="center_baseline", fontsize=14, fontweight="bold",
                    color="white" if player in ghosts else "black", zorder=6)
        elif player == same[0]:
            ax.text(x + 2.2, y, " and ".join(map(number, same)), va="center", fontsize=14, color="white", zorder=6)
    for start, end in arrows:
        ax.scatter(*start, s=35, color="white", zorder=3)
        ax.annotate("", xy=end, xytext=start, zorder=4,
                    arrowprops=dict(arrowstyle="-|>", color="white", linewidth=2, shrinkA=0, shrinkB=12))
    ax.set_xlim(-41, 21)
    ax.set_ylim(-26, 26)
    ax.set(xticks=[], yticks=[], xlabel="", ylabel="")


def draw_names_or_places(rows):
    """The away team without the ball: one average per name, and its places at the three STAGES."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 14.4), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.12)

    # The simple way, and how rarely a player is really there.
    half = rows[rows["period"] == 1]
    middle = half.groupby("player_id")[[*FROM_CENTRE, "x", "y"]].mean()
    own = middle.loc[half["player_id"], FROM_CENTRE].to_numpy()
    near = pd.Series(np.hypot(*(half[FROM_CENTRE].to_numpy() - own).T) < NEAR, index=half["player_id"])
    there = near.groupby(level=0).mean()
    draw_places(axes[0, 0], middle, "away", ghosts=["Player17", "Player18"])
    axes[0, 0].set_title(f"The simple way: one average per name, first half\n17 is within {NEAR} m of his average "
                         f"{there['Player17']:.0%} of the time, 18 only {there['Player18']:.0%}", fontsize=13)

    # The ten places. All three stages start from one common map, so place 3 is the same place in all of them.
    stage = pd.Series("", index=rows.index)
    for name, (period, begin, end) in STAGES.items():
        stage[(rows["period"] == period) & rows["timestamp"].between(begin, end)] = name
    counts, stage = rows[stage != ""], stage[stage != ""]
    average = average_places(find_places(counts, stage).assign(stage=stage), ["stage"])
    titles = {"before": "The ten places until {end}", "short": "From {begin} to half-time",
              "after": "After half-time, until the first substitution at {end}"}
    old = average.loc["before"]
    for ax, (name, (_, begin, end)) in zip(axes.flat[1:], STAGES.items()):
        now, moved, arrows = average.loc[name], [], []
        centre = (now[["x", "y"]].to_numpy() - now[FROM_CENTRE].to_numpy()).mean(axis=0)
        for place, spot in now.iterrows():
            was = old.index[old["player_id"] == spot["player_id"]][0]
            forwards = min(was, place) > len(now) - FRONT_LINE  # the two swap sides all the time: no news
            if was != place and not forwards:
                moved.append(spot["player_id"])
                arrows.append((old.loc[was, FROM_CENTRE].to_numpy(dtype=float) + centre, (spot["x"], spot["y"])))
        draw_places(ax, now.set_index("player_id"), "away", moved, arrows)
        title = titles[name].format(begin=mmss(begin), end=mmss(end))
        if name != "before":
            title += (f"\n{len(moved)} players stand on another place; the places themselves are "
                      f"{places_moved(average, 'before', name).mean():.1f} m from the first map")
        ax.set_title(title, fontsize=13)
    fig.suptitle("Nobody comes on, but the away team changes (without the ball, attacking to the right)\n"
                 "yellow = stands on another place than until 40:03, arrow = from his old place", fontsize=15)
    return fig


# ---------------------------------------------------------------- figure 2

def same_players(without, with_ball):
    """For each place without the ball the place with the ball on which the same players stand most.

    Where the players say nothing, as with two forwards who swap sides all the time, the nearer place counts.
    """
    share = [pd.crosstab([stands["period"], stands["player_id"]], stands["place"], normalize="index")
             for stands in (without, with_ball)]
    seconds = without.groupby(["period", "player_id"]).size()
    both = share[0].index.intersection(share[1].index)
    together = share[0].loc[both].mul(seconds[both], axis=0).to_numpy().T @ share[1].loc[both].to_numpy()
    here, there = (average_places(stands)[FROM_CENTRE].to_numpy() for stands in (without, with_ball))
    away = np.hypot(*(here[:, None] - there).transpose(2, 0, 1))
    _, partner = linear_sum_assignment(away / 100 - together / together.sum(axis=1, keepdims=True))
    return share[1].columns[partner]


def draw_both_phases(ax, without, with_ball, team):
    """The places without the ball, and arrows to where their players stand with it."""
    draw_pitch(ax)
    here, there = average_places(without), average_places(with_ball).loc[same_players(without, with_ball)]
    for (place, start), (_, end) in zip(here.iterrows(), there.iterrows()):
        ax.annotate("", xy=(end["x"], end["y"]), xytext=(start["x"], start["y"]), zorder=4,
                    arrowprops=dict(arrowstyle="-|>", color="white", linewidth=2, shrinkA=8, shrinkB=0))
        ax.scatter(start["x"], start["y"], s=300, color=COLORS[team], edgecolors="black", zorder=5)
        ax.text(start["x"], start["y"], place, ha="center", va="center_baseline", fontsize=12, fontweight="bold",
                color="white" if team == "home" else "black", zorder=6)
    ax.set(xticks=[], yticks=[], xlabel="", ylabel="")
    ax.set_title(f"The {team} team, attacking to the right\n"
                 "numbered = its ten places without the ball, arrow = to where it stands with the ball", fontsize=12)


def who_stands_there(stands, period, minutes=5, every=0.5):
    """The player who stands most on each place around every half minute. One column per moment, none without data."""
    half = stands[stands["period"] == period]
    minute, moments = half["timestamp"] / 60, {}
    for now in np.arange(every / 2, minute.max() + every, every):
        around = half[(minute > now - minutes / 2) & (minute <= now + minutes / 2)]
        if around["frame"].nunique() >= PHASE_COVERAGE * minutes * 60:
            moments[now] = pd.crosstab(around["place"], around["player_id"]).idxmax(axis=1)
    return pd.DataFrame(moments)


def draw_through_the_match(ax, stands, moments, team):
    """One row per place: a bar for as long as the same player stands there most. moments: (period, seconds, text)."""
    offset = {1: 0, 2: 51}  # both halves on one axis, in minutes
    for period, start in offset.items():
        for place, players in who_stands_there(stands, period).iterrows():
            for _, run in players.groupby((players != players.shift()).cumsum()):
                begin, end, player = run.index[0] - 0.25, run.index[-1] + 0.25, run.iloc[0]
                ax.barh(place, end - begin - 0.15, left=start + begin, height=0.78, linewidth=0,
                        color=STORY[team].get(player, "#e2e2e2"))
                if end - begin >= 1.8 * len(number(player)):  # is there room for the number?
                    ax.text(start + (begin + end) / 2, place, number(player), ha="center", va="center_baseline",
                            fontsize=11, fontweight="bold" if player in STORY[team] else None)
    for row, (period, seconds, text) in enumerate(moments):
        minute, height = offset[period] + seconds / 60, 10.75 + 0.75 * (row % 2)  # two heights: no text on another
        ax.plot([minute] * 2, [0.45, height], color="black", linewidth=1.3, linestyle=(0, (4, 3)), zorder=0)
        ax.text(minute, height + 0.05, text, ha="center", va="bottom", fontsize=11,
                fontweight="bold" if "nobody" in text else None)
    ax.set_yticks(range(1, 11))
    ax.set_xticks([start + minute for start in offset.values() for minute in (0, 15, 30, 45)], [0, 15, 30, 45] * 2)
    ax.set_xlim(-0.5, 101)
    ax.set_ylim(0.4, 12.3)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(left=False)
    ax.set_ylabel("Place without the ball (1 = the deepest)", y=0.42)
    ax.set_xlabel("Period clock (min), first and second half")
    ax.set_title("Who stands there most, in the last and the next 2.5 minutes\n"
                 "dashed = substitution, gap = too little play", fontsize=12)


def draw_teams(match, rows):
    """For each team its places in both phases, and who stands on them through the match."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12.4), width_ratios=[1, 1.15], layout="constrained")
    clock = match[match["team"] == BALL].set_index("frame")[["period", "timestamp"]]
    changes = substitutions(match).join(clock, on="frame")
    for (pitch, bars), team in zip(axes, COLORS):
        without, with_ball = (find_places(rows[team, phase]) for phase in PHASES)
        draw_both_phases(pitch, without, with_ball, team)
        moments = [(*STAGES["before"][::2], "nobody comes on")] if team == "away" else []
        for change in changes[changes["team"] == team].itertuples():
            text = f"{number(change.player_id)} for {number(change.replaced_id)}"
            if moments and moments[-1][0] == change.period and change.timestamp - moments[-1][1] < 60:
                moments[-1] = (*moments[-1][:2], f"{moments[-1][2]}, {text}")  # two of them at the same time
            else:
                moments.append((change.period, change.timestamp, text))
        draw_through_the_match(bars, without, moments, team)
    fig.suptitle("Ten places per team: where they are, and who stands on them", fontsize=15)
    return fig


# ---------------------------------------------------------------- figure 3

def draw_zones(ax, ball, team):
    """How much of its time with the ball a team spends in each zone. Darker = more than its size explains."""
    draw_pitch(ax, line_color="dimgray", pitch_color="white")
    shares = zone_shares(ball)
    for lane, low, high in zip(LANES, LANE_EDGES, LANE_EDGES[1:]):
        for third, left, right in zip(THIRDS, THIRD_EDGES, THIRD_EDGES[1:]):
            share = shares.loc[lane, third]
            even = 100 * (high - low) * (right - left) / (4 * HALF_LENGTH * HALF_WIDTH)  # if it were spread evenly
            ax.add_patch(Rectangle((left, low), right - left, high - low, facecolor=COLORS[team], edgecolor="white",
                                   linewidth=2, alpha=min(0.08 + 0.25 * share / even, 0.75), zorder=0.5))
            ax.text((left + right) / 2, (low + high) / 2, f"{share:.0f}%", ha="center", va="center", fontsize=14,
                    color="black", zorder=6, bbox=dict(facecolor="white", alpha=0.7, linewidth=0, pad=2.5))
    ax.set_yticks([(low + high) / 2 for low, high in zip(LANE_EDGES, LANE_EDGES[1:])], LANES, fontsize=11)
    ax.set_xticks([(low + high) / 2 for low, high in zip(THIRD_EDGES, THIRD_EDGES[1:])], THIRDS, fontsize=11)
    ax.set(xlabel="", ylabel="")
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_title(f"The {team} team, attacking to the right", fontsize=13)


def save(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=110)
    print("Saved:", path)


if __name__ == "__main__":
    print("Loading the match, computing every metric for both teams...", flush=True)
    match = load_match(HOME_PATH, AWAY_PATH)
    rows, ball = all_looks(match)
    os.makedirs(FIG_DIR, exist_ok=True)

    print_checks("Sample_Game_1", rows)
    paths = [path.replace("Game_1", "Game_2") for path in (HOME_PATH, AWAY_PATH)]
    if all(os.path.exists(path) for path in paths):
        print_checks("Sample_Game_2", all_looks(load_match(*paths))[0])
    print()

    save(draw_names_or_places(rows["away", "without"]), "day20_names_or_places.png")
    save(draw_teams(match, rows), "day20_places.png")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2), layout="constrained")
    for ax, team in zip(axes, COLORS):
        draw_zones(ax, ball[team], team)
    fig.suptitle("Where is the ball while a team has it? Share of its time in open play\n"
                 "darker = more than a ball that is everywhere equally often (the zones are not equally large)",
                 fontsize=14)
    save(fig, "day20_zones.png")
    plt.show()
