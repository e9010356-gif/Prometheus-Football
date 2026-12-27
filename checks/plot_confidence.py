"""Day 24: how sure can the system be? What nobody measured, and what a camera does not show.

Printed checks, for both sample matches when the second one is in data/raw. How many positions are filled in, and
whose? How often is a guess right to within 1 m, a straight line across a gap and the last place where a player was
seen? And how many players does the system need? For that the whole match is seen by cameras that follow the ball and
show only a part of the pitch. Then one team plays 5 m deeper from 15:00 of a half on: how often is that noticed?

Figure 1 (day24_filled_in.png): the home team while player 1 is hurt, with and without his filled-in position, and
how fast a guess becomes worthless.

Figure 2 (day24_camera.png): one moment in the pictures of two cameras, and how much the system still notices.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from prometheus.camera import looks_at, through_camera
from prometheus.confidence import CHANCE, GAP, LEVELS, RIGHT, guess_confidence
from prometheus.deviation import PARTS, deviation
from prometheus.display import mmss, number
from prometheus.drawing import AWAY_COLOR, HOME_COLOR, draw_pitch, save, show
from prometheus.metrica_adapter import AWAY_PATH, FPS, HOME_PATH, load_match
from prometheus.metrica_events import second_sample
from prometheus.normal_profile import START
from prometheus.phases import phase_tables, play_state
from prometheus.pitch import HALF_WIDTH, PITCH_LENGTH
from prometheus.places import looks
from prometheus.possession import team_in_possession
from prometheus.schema import BALL, TEAMS, attack_direction, turn
from prometheus.team_metrics import match_metrics

WIDTHS = (PITCH_LENGTH, 80, 70, 60, 55, 50, 45, 40)  # meters of the pitch in the picture; the first one shows it all
DROP = 5       # meters
THIN = 5       # every fifth frame is enough here, and five times faster
EVERY = 2      # minutes from one moment to the next
HURT = 44650   # frame, 29:46 of the first half: the game goes on, home player 1 stands at the touchline
SHOWN = 66200  # frame, 44:08 of the first half: 60 m show all outfield players, 40 m do not


# ---------------------------------------------------------------- positions that nobody measured

def print_filled_in(match, state):
    players = match[match["team"] != BALL]
    guess, old = players["confidence"] < 1, ~players["is_visible"]
    on = players["frame"].map(state == "open play")
    print(f"  {guess.mean():.1%} of the player positions are filled in; "
          f"{old.mean():.1%} in gaps that are too long to use")
    print(f"  in open play {guess[on].mean():.1%} and {old[on].mean():.1%}, "
          f"{players.loc[on & old, 'is_goalkeeper'].mean():.0%} of the latter are goalkeepers. "
          "Outfield players who are gone for more than 5 s of open play:")
    gone = players[on & old & ~players["is_goalkeeper"]]
    for (player, period), rows in gone.groupby(["player_id", "period"], observed=True):
        if len(rows) > 5 * FPS:
            print(f"    {rows['team'].iloc[0]} {number(player)}: {len(rows) / FPS:.0f} s, from period {period}, "
                  f"{mmss(rows['timestamp'].iloc[0])} to {mmss(rows['timestamp'].iloc[-1])}")


def places_in_open_play(match, state):
    """The measured places of all outfield players in open play: two grids, one row per frame, one column per player."""
    rows = match[(match["team"] != BALL) & ~match["is_goalkeeper"] & (match["confidence"] == 1)]
    rows = rows[rows["frame"].map(state == "open play")].assign(player_id=lambda rows: rows["player_id"].astype(str))
    grid = rows.pivot(index="frame", columns="player_id", values=["x", "y"])
    period = match[match["team"] == BALL].set_index("frame")["period"]
    every = [grid.reindex(period.index[period == half]) for half in (1, 2)]
    return [(half["x"].to_numpy(), half["y"].to_numpy()) for half in every]


def how_right(halves, gap):
    """A player is out of view for `gap` seconds. How often is a guess right to within RIGHT meters?

    The first answer is for a straight line from the place where he was seen last to the one where he is seen again,
    at all moments in between. The second one is for the last place alone, at the end of the gap; with it comes how
    far away he typically is by then.
    """
    steps, line, last = round(gap * FPS), [], []
    for half in halves:
        begin, end = ([places[at:len(places) - steps + at:FPS] for places in half] for at in (0, steps))
        last.append(np.hypot(end[0] - begin[0], end[1] - begin[1]).ravel())
        for at in np.round((np.arange(10) + 0.5) / 10 * steps).astype(int):  # ten moments, spread over the gap
            here = [places[at:len(places) - steps + at:FPS] for places in half]
            line.append(np.hypot(*(h - (b + (e - b) * at / steps) for h, b, e in zip(here, begin, end))).ravel())
    line, last = (np.concatenate(values) for values in (line, last))
    line, last = line[~np.isnan(line)], last[~np.isnan(last)]
    return (line <= RIGHT).mean(), (last <= RIGHT).mean(), np.median(last)


def print_guesses(halves):
    found = pd.DataFrame({f"{gap} s": how_right(halves, gap) for gap in GAP}).T
    table = pd.DataFrame({"line": found[0], "CHANCE": CHANCE, "last place": found[1]}).mul(100).round().astype(int)
    table["typically away from it (m)"] = found[2].round(1)
    print(f"  A guess is right to within {RIGHT:.0f} m, in % (outfield players, open play):")
    print(table.T.to_string())


# ---------------------------------------------------------------- what a camera does not show

def deeper(match, team, direction):
    """The same match, but from START minutes of each half on the team plays DROP meters deeper."""
    now = (match["team"] == team) & ~match["is_goalkeeper"] & (match["timestamp"] > 60 * START)
    return match.assign(x=match["x"].where(~now, match["x"] - DROP * match["period"].map(direction)))


def judge(match, owner, state, direction, teams):
    """deviation() for these teams with and without the ball, each half on its own: all its moments after the start.

    The ball stays where it was, so the distance to it does not count when a team was moved.
    """
    every = []
    for period, half in match.groupby("period"):
        phases = phase_tables(match_metrics(half, direction), owner, state)
        for team in teams:
            view = turn(half, direction[team])
            for phase, table in phases[team].items():
                moments = deviation(table, looks(view, table, team), phase, every=EVERY)
                moments["score"] = moments[[part for part in PARTS if part != "ball_distance"]].abs().max(axis=1)
                every.append(moments[moments["timestamp"] >= 60 * (START + 5)])
    return pd.concat(every)


def watch(match, owner, state):
    """Every camera sees the match as it was, and twice with one team that plays deeper. One row per moment."""
    thin = match[match["frame"] % THIN == 0]
    direction = {team: attack_direction(match, team) for team in TEAMS}  # the goalkeepers are often not in the picture
    every = []
    for width in WIDTHS:
        for team in (None, *TEAMS):
            seen = through_camera(thin if team is None else deeper(thin, team, direction[team]), width)
            moments = judge(seen, owner, state, direction, TEAMS if team is None else [team])
            every.append(moments.assign(width=width, changed=team is not None))
    return pd.concat(every, ignore_index=True)


def summary(moments, by):
    """For every group: how often there is an answer, and in how many of the answers the score is above 1."""
    answer = moments[moments["confidence"].notna()]
    outside = (answer["score"] > 1).groupby([answer[by], answer["changed"]]).mean().unstack()
    return pd.DataFrame({
        "team in view": moments[~moments["changed"]].groupby(by)["seen"].mean(),
        "no decision": moments[moments["changed"]].groupby(by)["confidence"].apply(lambda sure: sure.isna().mean()),
        "a drop is noticed": outside[True], "outside without a drop": outside[False]})


def print_cameras(moments):
    everything = moments["width"] == WIDTHS[0]
    print(f"  A camera follows the ball. A team drops by {DROP} m: how often is the score above 1? In % of the moments")
    print(summary(moments, "width").loc[list(WIDTHS)].mul(100).round().astype("Int64").to_string())
    print("  The same for the confidence levels, all cameras together:")
    levels = summary(moments, "confidence").reindex(list(LEVELS)).drop(columns=["team in view", "no decision"])
    print(levels.assign(moments=moments["confidence"].value_counts()).mul([100, 100, 1]).round().astype("Int64")
          .rename_axis(None).to_string())
    print(f"  With everybody in view it is {(moments[everything & moments['changed']]['score'] > 1).mean():.0%} "
          "of all moments, also those without an answer")


# ---------------------------------------------------------------- figures

def draw_team(ax, rows, hidden=(), size=300):
    """Both teams and the ball in one frame. hidden: players who are drawn as an empty circle."""
    for team, color in (("home", HOME_COLOR), ("away", AWAY_COLOR)):
        for player in rows[rows["team"] == team].itertuples():
            gone = player.player_id in hidden
            ax.scatter(player.x, player.y, s=size, zorder=5, linewidths=1.5, linestyle="--" if gone else "-",
                       facecolors="none" if gone else color, edgecolors="white" if gone else "black")
            ax.text(player.x, player.y, number(player.player_id), ha="center", va="center_baseline", fontsize=10,
                    fontweight="bold", color="white" if gone else "black", zorder=6)
    ball = rows[(rows["team"] == BALL) & rows["is_visible"]]
    ax.scatter(ball["x"], ball["y"], s=60, color="white", edgecolors="black", zorder=7)


def draw_width(ax, ys, x, color, text):
    """A double arrow across the pitch, from the outermost player on one side to the one on the other."""
    ax.annotate("", xy=(x, max(ys)), xytext=(x, min(ys)),
                arrowprops=dict(arrowstyle="<->", color=color, linewidth=2.5), zorder=6)
    ax.text(x - 1, 0, text, color=color, rotation=90, ha="right", va="center", fontsize=13, fontweight="bold", zorder=7)


def draw_filled_in(match, halves):
    """Left: player 1 is hurt, but the data still has him. Right: how fast a guess becomes worthless."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(17, 6.6), layout="constrained", width_ratios=[1.35, 1])
    rows = match[match["frame"] == HURT]
    home = rows[(rows["team"] == "home") & ~rows["is_goalkeeper"]]
    draw_pitch(left)
    draw_team(left, rows, hidden=["Player1"])
    draw_width(left, home["y"], -46, "white", f"{np.ptp(home['y']):.0f} m with player 1")
    seen = home.loc[home["is_visible"], "y"]
    draw_width(left, seen, -38, "gold", f"{np.ptp(seen):.0f} m without him")
    left.set(xticks=[], yticks=[], xlabel="", ylabel="")
    left.set_title(f"first half, {mmss(rows['timestamp'].iloc[0])}: home player 1 is hurt, at the touchline.\n"
                   "Nobody measured him there: his path is a perfectly straight line for three minutes", fontsize=12)

    gaps = np.concatenate([np.arange(0.2, 1, 0.2), np.arange(1, 10.1, 0.5)])
    found = np.array([how_right(halves, gap)[:2] for gap in gaps]) * 100
    for values, color, text, where in ((found[:, 0], "#1b7837", "a straight line across the gap", (5.6, 41)),
                                       (found[:, 1], "#b35806", "the place where he was seen last", (1.6, 9))):
        right.plot(gaps, values, color=color, linewidth=2.5)
        right.text(*where, text, color=color, fontsize=12)
    limit = np.interp(0.5, CHANCE[::-1], GAP[::-1])
    right.axhline(50, color="gray", linewidth=1, linestyle="--")
    right.axvline(limit, color="gray", linewidth=1, linestyle="--")
    right.text(limit + 0.1, 97, f"after {limit:.1f} s a guess is more\nlikely wrong than right:\nnot used any more",
               va="top", fontsize=11, color="dimgray")
    right.set(xlim=(0, 10), ylim=(0, 102), xlabel="how long a player is out of view (s)",
              ylabel=f"how often a guess is right to within {RIGHT:.0f} m (%)")
    right.grid(alpha=0.3)
    right.set_title("How good is a guess? Outfield players in open play", fontsize=12)
    fig.suptitle("Positions that nobody measured", fontsize=16)
    return fig


def draw_picture(ax, match, width):
    """One moment in the picture of a camera: who is not in it is an empty circle."""
    rows, seen = (one[one["frame"] == SHOWN] for one in (match, through_camera(match, width)))
    gone = rows.loc[~seen["is_visible"], "player_id"].tolist()
    draw_pitch(ax)
    draw_team(ax, rows, hidden=gone, size=230)
    left = looks_at(match, width)[SHOWN] - width / 2
    ax.add_patch(Rectangle((left, -HALF_WIDTH - 2), width, 2 * HALF_WIDTH + 4, fill=False, edgecolor="gold",
                           linewidth=3, zorder=4))
    inside = seen[seen["is_visible"] & ~seen["is_goalkeeper"]]["team"].value_counts()
    ax.set(xticks=[], yticks=[], xlabel="", ylabel="")
    ax.set_title(f"a camera that shows {width} m: {inside['home']} of 10 home and {inside['away']} of 10 away players",
                 fontsize=12)


def draw_cameras(match, moments):
    """Left: one moment in two pictures. Right: what the system says when a team drops by 5 m."""
    fig = plt.figure(figsize=(17, 9.4), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.15])
    for row, width in enumerate((60, 40)):
        draw_picture(fig.add_subplot(grid[row, 0]), match, width)

    ax = fig.add_subplot(grid[:, 1])
    changed = moments[moments["changed"]]
    unsure, noticed = changed["confidence"].isna(), changed["score"] > 1
    low = changed["confidence"] == "low"
    kinds = [("not normal: the drop is noticed", "#1b7837", ~unsure & noticed),
             ("as usual, with high or medium confidence", "#d95f02", ~unsure & ~noticed & ~low),
             ("as usual, but with low confidence", "#fdc086", ~unsure & ~noticed & low),
             ("no decision", "#d9d9d9", unsure)]
    names, bottom = [f"{width:.0f}" for width in WIDTHS], np.zeros(len(WIDTHS))
    for label, color, which in kinds:
        share = 100 * which.groupby(changed["width"]).mean().loc[list(WIDTHS)].to_numpy()
        ax.bar(names, share, bottom=bottom, color=color, width=0.8, edgecolor="white", linewidth=1.5, label=label)
        for x, (low_edge, height) in enumerate(zip(bottom, share)):
            if height >= 5:
                ax.text(x, low_edge + height / 2, f"{height:.0f}", ha="center", va="center", fontsize=12,
                        color="white" if color in ("#1b7837", "#d95f02") else "black")
        bottom += share
    ax.set(ylim=(0, 100), xlabel="how many meters of the pitch the camera shows (105 = everything)",
           ylabel="% of the moments")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncols=2, frameon=False, fontsize=12)
    fig.suptitle(f"One team begins to play {DROP} m deeper. What does the system say?", fontsize=16)
    return fig


if __name__ == "__main__":
    print("Loading the match...", flush=True)
    match = load_match(HOME_PATH, AWAY_PATH)
    samples = {"Sample_Game_1": match}
    if other := second_sample():
        samples["Sample_Game_2"] = other[0]
    watched, places = {}, {}
    for name, one in samples.items():
        owner, state = team_in_possession(one), play_state(one)
        places[name] = places_in_open_play(one, state)
        print(f"\n{name}:", flush=True)
        print_filled_in(one, state)
        print_guesses(places[name])
        watched[name] = watch(one, owner, state)
        print_cameras(watched[name])
    if other:
        print("\nBoth matches together:")
        print_cameras(pd.concat(watched.values(), ignore_index=True))
    print()
    save(draw_filled_in(match, places["Sample_Game_1"]), "day24_filled_in.png")
    save(draw_cameras(match, watched["Sample_Game_1"]), "day24_camera.png")
    show()
