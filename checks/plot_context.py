"""Day 19: what happens around the game, and does it show in the way the teams play?

Printed checks, for both sample matches when the second one is in data/raw:
is the list of match_context.py right? A substitution has to happen on the
touchline at the halfway line while the game is stopped, a card while it is
stopped, and after a goal the other team kicks off. A kick-off can be seen in
the positions alone (the ball on the centre spot, everybody in his own half),
so the goals of the event data are checked against something that knows
nothing about them. And who plays now where the replaced player was?

Figure 1 (day19_context.png): the whole match. The score, the changes and the
cards of each team, and how near it is to the ball while the opponents have it.

Figure 2 (day19_substitutions.png): every substitution on the pitch, with the
places of the whole team before and after it.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prometheus.display import mmss, number
from prometheus.drawing import AWAY_COLOR, COLORS, HOME_COLOR, draw_change, save, show
from prometheus.event_metrics import score_timeline
from prometheus.match_context import context_events, score_state
from prometheus.metrica_adapter import AWAY_PATH, FPS, HOME_PATH, load_match
from prometheus.metrica_events import EVENTS_PATH, load_events, second_sample
from prometheus.phases import phase_tables, play_state, starts
from prometheus.pitch import HALF_WIDTH
from prometheus.places import FROM_CENTRE, average_places, find_places, looks, places_moved, player_places
from prometheus.possession import team_in_possession
from prometheus.schema import BALL, OPPONENT, TEAMS, attack_direction, normalize_direction
from prometheus.team_metrics import match_metrics
from prometheus.time_windows import PHASE_COVERAGE, window_means

LANES = {"home": 1, "away": 0}  # figure 1: the height of each team in the upper row
MINUTE = 60 * FPS               # frames
AROUND = 10                     # minutes before and after a substitution


# ---------------------------------------------------------------- the checks

def goals_from_kick_offs(match, state):
    """The goals, from the positions alone: (period, team) for every kick-off in the middle of a half.

    A kick-off: the game goes on with the ball within 2 m of the centre spot, and at most two players are
    more than 1 m inside the wrong half. After a goal it takes both teams more than 30 s to be ready for it;
    a kick-off that is only taken again comes sooner.
    """
    ball = match[match["team"] == BALL].set_index("frame")
    clock, period, on = ball["timestamp"], ball["period"], state != "stopped"
    last_on = clock.where(on).groupby(period).ffill().groupby(period).shift()
    at_centre = np.hypot(ball["x"], ball["y"]) < 2
    direction = attack_direction(match, "home")

    found = []
    for frame in ball.index[starts(on, period) & (clock - last_on > 30) & at_centre]:
        players = match[(match["frame"] == frame) & (match["team"] != BALL) & match["is_visible"]]
        forward = players["x"] * np.where(players["team"] == "home", 1, -1) * direction[period[frame]]
        if (forward > 1).sum() <= 2:
            nearest = np.hypot(players["x"] - ball["x"][frame], players["y"] - ball["y"][frame]).idxmin()
            found.append((period[frame], OPPONENT[players["team"][nearest]]))
    return found


def without_the_ball(match, phases):
    """The players of both teams once per second, in open play while the opponents have the ball."""
    return {team: looks(normalize_direction(match, team), phases[team]["without"], team) for team in TEAMS}


def around_change(rows, context, change):
    """The ten places of the team before and after a substitution, up to AROUND minutes to each side.

    rows: from without_the_ball(). The time is shorter at half-time, or when the same team changes again (more than
    a minute apart). Returns the rows of find_places() with a column `side`: "before" or "after".
    """
    team, frame = change["team"], change["frame"]
    others = context.loc[(context["kind"] == "substitution") & (context["team"] == team), "frame"]
    begin = max([frame - AROUND * MINUTE, *others[others < frame - MINUTE]])
    end = min([frame + AROUND * MINUTE, *others[others > frame + MINUTE]])
    near = rows[team][(rows[team]["period"] == change["period"]) & rows[team]["frame"].between(begin + 1, end - 1)]
    side = np.where(near["frame"] < frame, "before", "after")
    return find_places(near, side).assign(side=side)


def from_his_place(stands, average, change):
    """The old place of the player who goes off, and how far from it the substitute plays."""
    own = player_places(stands, ["side"])
    old, new = own["before", change["replaced_id"]], own["after", change["player_id"]]
    way = average.loc[("after", new), FROM_CENTRE] - average.loc[("before", old), FROM_CENTRE]
    return old, np.hypot(*way)


def print_checks(name, match, events, state, context, rows):
    """Is the list right, and what do the substitutions change?"""
    print(f"\n{name}:")
    changes, cards = context[context["kind"] == "substitution"], context[context["kind"].str.endswith("_card")]
    where = match.set_index(["frame", "player_id"]).loc[list(zip(changes["frame"], changes["player_id"]))]
    print(f"  {len(changes)} substitutions: the game is stopped at {(state[changes['frame']] == 'stopped').sum()} of "
          f"them; at most {where['x'].abs().max():.1f} m from the halfway line and "
          f"{(HALF_WIDTH - where['y'].abs()).abs().max():.1f} m from the touchline")
    print(f"  {len(cards)} cards: the game is stopped at {(state[cards['frame']] == 'stopped').sum()} of them")
    goals = [(goal.period, goal.team) for goal in score_timeline(events).itertuples()]
    seen = goals_from_kick_offs(match, state)
    print(f"  {len(goals)} goals in the event data, {len(seen)} found from the positions alone; "
          f"same half and same team every time: {goals == seen}")

    found = {}
    for _, change in changes.iterrows():
        stands = around_change(rows, context, change)
        average = average_places(stands, ["side"])
        old, apart = from_his_place(stands, average, change)
        there_now, share = average.loc[("after", old), ["player_id", "share"]]
        when = f"period {change['period']}, {mmss(change['timestamp'])}, {change['team']}"
        found[f"{when}: {number(change['player_id'])} for {number(change['replaced_id'])}"] = {
            "from the old place (m)": round(apart),
            "who stands there now": f"{number(there_now)} ({share:.0%} of the time)",
            "the ten places moved (m)": round(places_moved(average, "before", "after").mean(), 1)}
    print(f"  where the substitutes play without the ball, average of up to {AROUND} minutes before and after:")
    print(pd.DataFrame.from_dict(found, orient="index").to_string())


def step_or_drift(distance, minutes, goal):
    """Does a metric change at once with a goal, or little by little? Both lines, and how far the data is from them.

    Every spell without the ball counts with its average and its length: one frame is too much like the next one.
    Returns (before, after), (slope, start) and the typical distance of a spell from the step and from the drift.
    """
    seen = distance.dropna()
    spells = pd.DataFrame({"value": seen, "minute": minutes[seen.index], "after": seen.index >= goal, "frames": 1})
    spells = spells.groupby((seen.index.to_series().diff() != 1).cumsum()).agg(
        {"value": "mean", "minute": "mean", "after": "first", "frames": "sum"})
    step = seen.groupby(seen.index >= goal).mean()
    drift = np.polyfit(spells["minute"], spells["value"], 1, w=np.sqrt(spells["frames"]))
    errors = [np.sqrt(np.average((spells["value"] - line) ** 2, weights=spells["frames"]))
              for line in (spells["after"].map(step), np.polyval(drift, spells["minute"]))]
    return (step[False], step[True]), drift, errors


# ---------------------------------------------------------------- figure 1

def draw_lanes(ax, table, context, score, state, period):
    """Who is ahead (the colour behind), and what happens to each team."""
    half = table["period"] == period
    minutes = table.loc[half, "timestamp"] / 60
    for word, color, label in (("ahead", HOME_COLOR, "home is ahead"), ("level", "gray", "level"),
                               ("behind", AWAY_COLOR, "away is ahead")):
        here = score.loc[half, "home_state"] == word
        if here.any():
            ax.fill_between(minutes, -0.6, 1.6, where=here, color=color, alpha=0.15, linewidth=0, step="mid",
                            label=label)
    ax.axhline(0.5, color="white", linewidth=2)

    styles = {"goal": ("o", 13, None, "goal"), "substitution": ("^", 12, None, "substitution"),
              "yellow_card": ("s", 11, "gold", "yellow card"), "red_card": ("s", 11, "darkred", "red card")}
    for event in context[context["period"] == period].itertuples():
        minute = event.timestamp / 60
        if event.kind in styles:
            marker, size, color, _ = styles[event.kind]
            ax.plot(minute, LANES[event.team], marker, color=color or COLORS[event.team], markeredgecolor="black",
                    markersize=size, zorder=4)
        if event.kind == "goal":
            ax.annotate(f"{event.home}-{event.away}", (minute, 1), xycoords=("data", "axes fraction"), ha="center",
                        xytext=(0, 3 + 13 * ((event.home + event.away) % 2)), textcoords="offset points", fontsize=12)
        if event.kind == "long_stoppage":
            on = state.loc[:event.frame - 1] != "stopped"
            begin = table.loc[on.index[on][-1], "timestamp"] / 60
            ax.axvspan(begin, minute, color="dimgray", alpha=0.45, linewidth=0, zorder=3)
    for kind, (marker, size, color, label) in styles.items():  # the legend: only what happens in this match
        if (context["kind"] == kind).any():
            ax.plot([], [], marker, color=color or "lightgray", markeredgecolor="black", markersize=size - 2,
                    label=label)
    ax.fill_between([], [], [], color="dimgray", alpha=0.45, linewidth=0, label="game stopped for more than 2 minutes")
    ax.set_yticks(list(LANES.values()), list(LANES), fontsize=12)
    ax.set_ylim(-0.6, 1.6)
    ax.set_title(f"Period {period}", loc="right", fontsize=13)


def draw_pressure(ax, table, without, team, period, goal):
    """Distance from the ball to the nearest player: the last 5 minutes, and the average until and after the goal."""
    half = table["period"] == period
    minutes, distance = table.loc[half, "timestamp"] / 60, without.loc[half, "ball_distance"]
    last_five = window_means(without, ["ball_distance"], 5, PHASE_COVERAGE)["ball_distance"][half]
    shown = minutes.index[minutes >= 5][::FPS]  # from the first full window on, one point per second
    ax.plot(minutes[shown], last_five[shown], color=COLORS[team], linewidth=1.3, alpha=0.6, label="last 5 minutes")
    for part in (distance[distance.index < goal], distance[distance.index >= goal]):
        if len(part):
            ends = minutes[part.index[[0, -1]]]
            ax.plot(ends, [part.mean()] * 2, color=COLORS[team], linewidth=4, solid_capstyle="butt", label="average")
            ax.annotate(f"{part.mean():.1f} m", (ends.mean(), part.mean()), xytext=(0, 6), textcoords="offset points",
                        ha="center", fontsize=13, fontweight="bold", zorder=5,
                        bbox=dict(facecolor="white", alpha=0.75, linewidth=0, pad=1))
    ax.grid(alpha=0.3)


def draw_match(tables, phases, context, score, state):
    """The context of the match over the pressure of both teams."""
    fig, axes = plt.subplots(3, 2, figsize=(16, 10.5), sharex=True, sharey="row", height_ratios=[1, 1.8, 1.8],
                             layout="constrained")
    goal = context[context["kind"] == "goal"].iloc[-1]
    table = tables["home"]
    for col, period in enumerate((1, 2)):
        draw_lanes(axes[0, col], table, context, score, state, period)
        for ax, team in zip(axes[1:, col], ("away", "home")):
            draw_pressure(ax, table, phases[team]["without"], team, period, goal["frame"])
        for event in context[context["period"] == period].itertuples():
            if event.kind in ("goal", "substitution"):
                look = dict(color="black") if event.kind == "goal" else dict(color="gray", linestyle=":")
                for ax in axes[1:, col]:
                    ax.axvline(event.timestamp / 60, linewidth=1, zorder=1, **look)
        axes[2, col].set_xlabel("Period clock (min)")

    # The other way to tell the same story.
    half = table["period"] == goal["period"]
    minutes = table.loc[half, "timestamp"] / 60
    _, drift, _ = step_or_drift(phases["away"]["without"].loc[half, "ball_distance"], minutes, goal["frame"])
    ends = minutes.iloc[[0, -1]]
    line, = axes[1, 1].plot(ends, np.polyval(drift, ends), color="black", linewidth=1.5, linestyle=(0, (6, 4)))
    axes[1, 1].legend([line], ["or a slow drift? It fits just as well"], loc="lower right", fontsize=11)

    for ax, team in zip(axes[1:, 0], ("away", "home")):
        ax.set_ylabel(f"Nearest {team} player to the ball\nwhile {OPPONENT[team]} has it (m)", fontsize=11)
        ax.set_ylim(2, 9)
        ax.legend(loc="lower right", ncols=2, fontsize=11)
    axes[0, 0].set_xlim(0, 50)
    fig.legend(*axes[0, 1].get_legend_handles_labels(), loc="outside lower center", ncols=7, fontsize=11)
    fig.suptitle(f"The away team closes down less after the {goal['home']}-{goal['away']}. "
                 "At once, or little by little? This match cannot tell\n"
                 "open play only; black lines = goals, dotted lines = substitutions", fontsize=13)
    return fig


# ---------------------------------------------------------------- figure 2

def draw_substitution(ax, rows, context, change):
    """The ten places after a substitution. Arrows: teammates who stand on another place than before."""
    comes, goes = change["player_id"], change["replaced_id"]
    stands = around_change(rows, context, change)
    average = average_places(stands, ["side"])
    old, apart = from_his_place(stands, average, change)
    moved, then = draw_change(ax, stands, "side", "before", "after", change["team"], yellow=[comes])

    # Where the replaced player was, with his number on the side with the most room (and inside of the picture).
    was = then.loc[old].to_numpy()
    ax.scatter(*was, s=620, facecolors="none", edgecolors="white", linewidths=2, linestyle="--", zorder=4.5)
    taken = np.concatenate([average.loc["after", ["x", "y"]].to_numpy(dtype=float), then.loc[moved["was"]].to_numpy()])
    sides = [(min(was[0] + ahead, 14), was[1] + left) for ahead, left in ((0, -5.5), (0, 5.5), (9.5, 0), (-9.5, 0))]
    label = max(sides, key=lambda side: np.hypot(*(taken - side).T).min())
    ax.text(*label, f"{number(goes)} was here", ha="center", va="center", color="white", fontsize=12, zorder=8)

    ax.set_title(f"{change['team']}, period {change['period']}, {mmss(change['timestamp'])}: {number(comes)} for "
                 f"{number(goes)}\n{number(comes)} plays {apart:.0f} m from the place of {number(goes)}", fontsize=13)


if __name__ == "__main__":
    print("Loading the match and its events, computing every metric for both teams...", flush=True)
    match = load_match(HOME_PATH, AWAY_PATH)
    events = load_events(EVENTS_PATH, match)
    tables, state = match_metrics(match), play_state(match)
    phases = phase_tables(tables, team_in_possession(match), state)
    context, score = context_events(match, events, state), score_state(events, tables["home"])
    rows = without_the_ball(match, phases)

    print_checks("Sample_Game_1", match, events, state, context, rows)
    second = second_sample()
    if second:
        second, their_events = second
        their_state = play_state(second)
        their_phases = phase_tables(match_metrics(second), team_in_possession(second), their_state)
        print_checks("Sample_Game_2", second, their_events, their_state,
                     context_events(second, their_events, their_state), without_the_ball(second, their_phases))

    # Day 17 said that the away team stops closing down little by little. With the goals next to it?
    goal = context[context["kind"] == "goal"].iloc[-1]
    half = tables["away"]["period"] == goal["period"]
    (until, since), drift, errors = step_or_drift(phases["away"]["without"].loc[half, "ball_distance"],
                                                  tables["away"].loc[half, "timestamp"] / 60, goal["frame"])
    print(f"\nNearest away player to the ball in the second half: {until:.1f} m until the "
          f"{goal['home']}-{goal['away']}, {since:.1f} m after it")
    print(f"  or a slow drift, {drift[0]:+.3f} m per minute? A spell without the ball is {errors[0]:.2f} m "
          f"off the step and {errors[1]:.2f} m off the drift")
    print()

    save(draw_match(tables, phases, context, score, state), "day19_context.png")
    changes = context[context["kind"] == "substitution"]
    fig, axes = plt.subplots(2, 3, figsize=(17, 11), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.1)
    for axes_of_team, team in zip(axes, TEAMS):
        for ax, (_, change) in zip(axes_of_team, changes[changes["team"] == team].iterrows()):
            draw_substitution(ax, rows, context, change)
    fig.suptitle("Every substitution of the match: the ten places without the ball in the 10 minutes after it "
                 "(or fewer)\nyellow = the substitute, dashed = the place of the player he replaces, "
                 "arrow = a teammate who now stands on another place", fontsize=14)
    save(fig, "day19_substitutions.png")
    show()
