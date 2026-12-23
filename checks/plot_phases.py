"""Day 17: when is the game stopped, what is a set piece, and what does a team look like with and without the ball?

Printed checks, for both sample matches when the second one is in data/raw:
the labels of phases.py come from the positions alone, the event data writes
down when the ball goes out, when the referee whistles and when play goes on.
How often do they say the same? Are all corners found? Does the event data
also have a team winning the ball where balls_won() finds it?

Figure 1 (day17_on_the_pitch.png): the new measurements on the pitch. A set
piece, the places where the balls are won, and the pressing of the away team
in two ways: a typical distance from the ball to its nearest player, and the
passes and defensive actions behind its PPDA.

Figure 2 (day17_phases.png): the whole match. Which moments count, the width
of the home team with and without the ball, and how near each team is to the
ball while the opponents have it.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from prometheus.display import AWAY_COLOR, FIG_DIR, HOME_COLOR, mmss
from prometheus.event_metrics import PRESS_FROM_X, pressing, pressing_events, score_timeline
from prometheus.metrica_adapter import AWAY_PATH, FPS, GOALKEEPERS, HOME_PATH, load_match
from prometheus.metrica_events import EVENTS_PATH, load_events
from prometheus.phases import CROWD_X, CROWD_Y, balls_won, crowd_at_goal, phase_tables, play_state
from prometheus.pitch import HALF_LENGTH, HALF_WIDTH, draw_pitch
from prometheus.possession import team_in_possession
from prometheus.schema import BALL, attack_direction, normalize_direction, turn
from prometheus.team_metrics import OPPONENT, match_metrics
from prometheus.time_windows import PHASE_COVERAGE, window_means

COLORS = {"home": HOME_COLOR, "away": AWAY_COLOR}
SET_PIECE_COLOR = "goldenrod"
PLAYS_ON = ("pass", "touch", "clearance", "shot", "lost", "restart")  # events in which a player plays the ball
STOPS = ("out", "goal", "off_target", "stopped")                      # outcomes after which the game is stopped


# ---------------------------------------------------------------- the checks

def events_say(events, clock):
    """"playing", "stopped" or None (the events do not tell) for every frame, from the event data alone."""
    label = pd.Series(None, index=clock.index, dtype=object)
    for period, half in events.groupby("period"):
        frames = clock.index[clock["period"] == period]
        now, since = "stopped", frames[0]
        for event in half.itertuples():
            if event.type in PLAYS_ON and event.outcome != "stopped":
                # A free kick without a foul before it: play was stopped, but nobody wrote down since when.
                unknown = now == "playing" and event.type == "restart"
                label.loc[since:event.frame - 1] = None if unknown else now
                now, since = "playing", event.frame
            if now == "playing" and (event.type == "fouled" or event.outcome in STOPS):
                label.loc[since:event.end_frame] = "playing"
                now, since = "stopped", event.end_frame + 1
        label.loc[since:frames[-1]] = now
    return label


def print_checks(name, match, events, owner, state):
    """How well do the labels and the balls won agree with the event data?"""
    clock = match[match["team"] == BALL].set_index("frame")
    said = events_say(events, clock).dropna()
    stopped, rule = said == "stopped", state[said.index] == "stopped"
    print(f"\n{name}: the events tell for {len(said) / len(clock):.0%} of all frames whether the game is on")
    print(f"  the labels say the same in {(stopped == rule).mean():.1%} of them "
          f"(stopped: {rule[stopped].mean():.1%}, playing: {(~rule)[~stopped].mean():.1%})")

    # Is every corner a set piece, and what else is?
    begins = state.index[(state == "set piece") & (state.shift() != "set piece")]
    restarts = events[events["type"] == "restart"].drop_duplicates("frame")
    near = 4 * FPS  # the ball can come into view a moment after the kick
    kinds = pd.Series([next((restart.outcome for restart in restarts.itertuples()
                             if 0 <= frame - restart.frame <= near), "another moment") for frame in begins])
    corners = (restarts["outcome"] == "corner").sum()
    print(f"  {len(begins)} set pieces: " + ", ".join(f"{n} {kind}" for kind, n in kinds.value_counts().items())
          + f" (the event data has {corners} corners)")

    won = balls_won(match, owner, state)
    recoveries = events[events["type"] == "recovery"]
    same = [((recoveries["team"] == ball.team)
             & recoveries["frame"].between(ball.frame - 3 * FPS, ball.frame + FPS)).any() for ball in won.itertuples()]
    print(f"  {len(won)} balls won in open play; for {np.mean(same):.0%} of them the event data has the same team "
          "winning the ball (from 3 s before to 1 s after)")


def print_pressing(events, match, tables, owner):
    """PPDA per half, and what it would be without asking who had the ball."""
    print("\nPPDA, first and second half:")
    for team, goalkeeper in GOALKEEPERS.items():
        view = turn(events, attack_direction(match, goalkeeper))
        result = pressing(view, tables[team], owner, team)
        always = pd.Series(OPPONENT[team], index=owner.index)  # as if the opponents had the ball all the time
        naive = pressing(view, tables[team], always, team)
        print(f"  {team}: {result['ppda'].iloc[0]:.1f} and {result['ppda'].iloc[1]:.1f} "
              f"({result['passes_allowed'].tolist()} passes, {result['defensive_actions'].tolist()} actions; "
              f"with every interception, tackle and foul {naive['defensive_actions'].tolist()})")


# ---------------------------------------------------------------- figure 1

def draw_set_piece(ax, match, state):
    """The most crowded set piece of the match, in the frame of the kick."""
    crowd = crowd_at_goal(match, GOALKEEPERS)
    begins = state.index[(state == "set piece") & (state.shift() != "set piece")]
    frame = crowd[begins].idxmax()
    rows = match[(match["frame"] == frame) & match["is_visible"]]
    outfield = rows[(rows["team"] != BALL) & ~rows["player_id"].isin(GOALKEEPERS.values())]
    side = np.sign(rows.loc[rows["team"] == BALL, "x"].iloc[0])

    draw_pitch(ax)
    ax.add_patch(Rectangle((min(side * CROWD_X, side * HALF_LENGTH), -CROWD_Y), HALF_LENGTH - CROWD_X, 2 * CROWD_Y,
                           color=SET_PIECE_COLOR, alpha=0.55, linewidth=0, zorder=2))
    for team, color in COLORS.items():
        players = rows[rows["team"] == team]
        ax.scatter(players["x"], players["y"], s=80, color=color, edgecolors="black", zorder=4)
    ball = rows[rows["team"] == BALL]
    ax.scatter(ball["x"], ball["y"], s=60, color="white", edgecolors="black", zorder=5)
    clock = rows.iloc[0]
    ax.set_title(f"A set piece: period {clock['period']}, {mmss(clock['timestamp'])}\n"
                 f"{crowd[frame] * len(outfield):.0f} of {len(outfield)} outfield players in or next to one "
                 "penalty area", fontsize=11)


def draw_balls_won(ax, match, won):
    """Where each team wins the ball in open play, home attacking to the right."""
    draw_pitch(ax)
    view = turn(won, attack_direction(match, GOALKEEPERS["home"]))
    counts = []
    for team, color in COLORS.items():
        place = view[view["team"] == team]
        ax.scatter(place["x"], place["y"], s=55, color=color, edgecolors="black", linewidths=0.8, zorder=4)
        ax.axvline(place["x"].mean(), color=color, linestyle="--", linewidth=2, zorder=3)
        counts.append(f"{team} {len(place)}")
    ax.set_title(f"Balls won in open play: {', '.join(counts)}\n"
                 "home attacks to the right, away to the left; dashed = average", fontsize=11)


def draw_pressure(ax, match, tables, phases, period, since):
    """A typical moment: a home player has the ball, the nearest away player is as far from it as on average.

    Only moments from `since` (in seconds) to the end of the half count. The
    distance in the picture is measured again from the positions.
    """
    without = phases["away"]["without"]
    distance = without.loc[(without["period"] == period) & (without["timestamp"] >= since), "ball_distance"].dropna()
    at_feet = tables["home"].loc[distance.index, "ball_distance"] < 0.5
    frame = (distance[at_feet] - distance.mean()).abs().idxmin()

    rows = normalize_direction(match[match["period"] == period], GOALKEEPERS["home"])
    rows = rows[(rows["frame"] == frame) & rows["is_visible"]]
    ball_x, ball_y = rows.loc[rows["team"] == BALL, ["x", "y"]].iloc[0]
    away = rows[rows["team"] == "away"]
    apart = np.hypot(away["x"] - ball_x, away["y"] - ball_y)
    nearest = away.loc[apart.idxmin()]
    assert np.isclose(apart.min(), distance[frame])

    draw_pitch(ax)
    for team, color in COLORS.items():
        players = rows[rows["team"] == team]
        ax.scatter(players["x"], players["y"], s=80, color=color, edgecolors="black", zorder=4)
    ax.scatter(ball_x, ball_y, s=45, color="white", edgecolors="black", zorder=6)
    ax.annotate("", xy=(nearest["x"], nearest["y"]), xytext=(ball_x, ball_y), zorder=5,
                arrowprops=dict(arrowstyle="<->", color="gold", linewidth=2.5, shrinkA=0, shrinkB=0))
    above = max(nearest["y"], ball_y) + 1.6
    place = (above, "bottom") if above < HALF_WIDTH - 5 else (min(nearest["y"], ball_y) - 1.6, "top")
    ax.text((nearest["x"] + ball_x) / 2, place[0], f"{apart.min():.1f} m", ha="center", va=place[1], color="white",
            fontsize=13, fontweight="bold", zorder=7)
    part = f"period {period}" if since == 0 else f"period {period} after {mmss(since)}"
    ax.set_title(f"Pressure on the ball, {part}: on average {distance.mean():.1f} m to the nearest away player\n"
                 f"a typical moment, {mmss(rows['timestamp'].iloc[0])}; home has the ball and attacks to the right",
                 fontsize=11)


def draw_pressing(ax, match, events, tables, owner, team, period):
    """The passes and the defensive actions behind one PPDA value, the pressing team attacking to the right."""
    draw_pitch(ax)
    view = turn(events, attack_direction(match, GOALKEEPERS[team]))
    passes, actions = pressing_events(view[view["period"] == period], tables[team], owner, team)
    ax.add_patch(Rectangle((PRESS_FROM_X, -HALF_WIDTH), HALF_LENGTH - PRESS_FROM_X, 2 * HALF_WIDTH,
                           color="white", alpha=0.18, linewidth=0, zorder=1))
    ax.scatter(passes["start_x"], passes["start_y"], s=22, color=COLORS[OPPONENT[team]], edgecolors="black",
               linewidths=0.5, zorder=3, label=f"{len(passes)} {OPPONENT[team]} passes")
    ax.scatter(actions["start_x"], actions["start_y"], s=110, marker="X", color=COLORS[team], edgecolors="black",
               linewidths=0.8, zorder=4, label=f"{len(actions)} {team} interceptions, tackles, fouls")
    ax.legend(loc="lower left", fontsize=9)
    ax.set_title(f"Pressing of the {team} team, period {period} (attacks to the right)\n{len(passes)} passes / "
                 f"{len(actions)} defensive actions = PPDA {len(passes) / len(actions):.1f}", fontsize=11)


# ---------------------------------------------------------------- figure 2

def draw_match(tables, phases, owner, state, goals):
    """The whole match: which moments count, and two metrics as averages of the last 5 minutes."""
    clock = tables["home"]
    five = {(team, phase): window_means(phases[team][phase], ["width", "ball_distance"], 5, PHASE_COVERAGE)
            for team in COLORS for phase in ("with", "without")}
    mixed = window_means(tables["home"], ["width"], 5)
    pressure = {team: phases[team]["without"].groupby("period")["ball_distance"].mean() for team in COLORS}

    fig, axes = plt.subplots(3, 2, figsize=(16, 10.5), sharex=True, sharey="row", height_ratios=[0.4, 1.4, 1.4],
                             layout="constrained")
    for col, period in enumerate((1, 2)):
        half = clock["period"] == period
        strip, widths, nearest = axes[:, col]

        minutes, open_play = clock.loc[half, "timestamp"] / 60, state[half] == "open play"
        for team, color in COLORS.items():
            strip.fill_between(minutes, 0, 1, where=(owner[half] == team) & open_play, color=color, linewidth=0,
                               step="mid", label=f"{team} has the ball")
        strip.fill_between(minutes, 0, 1, where=state[half] == "set piece", color=SET_PIECE_COLOR, linewidth=0,
                           step="mid", label="set piece")
        strip.set_yticks([])
        strip.set_title(f"Period {period}", loc="right", fontsize=13)
        for goal in goals[goals["period"] == period].itertuples():
            for ax in axes[:, col]:
                ax.axvline(goal.timestamp / 60, color="black", linewidth=1, zorder=3)
            strip.annotate(f"{goal.home}-{goal.away}", (goal.timestamp / 60, 1), xycoords=("data", "axes fraction"),
                           xytext=(0, 3 + 12 * (goal.Index % 2)), textcoords="offset points",  # goals can be close
                           ha="center", color="dimgray", fontsize=11)

        full = clock.index[half & (clock["timestamp"] >= 5 * 60)][::FPS]  # from the first full window on, once a second
        minutes = clock.loc[full, "timestamp"] / 60
        widths.plot(minutes, mixed.loc[full, "width"], color="gray", linewidth=2, label="all moments mixed")
        widths.plot(minutes, five["home", "with"].loc[full, "width"], color=HOME_COLOR, linewidth=2,
                    label="with the ball")
        widths.plot(minutes, five["home", "without"].loc[full, "width"], color=HOME_COLOR, linewidth=2, linestyle="--",
                    label="without the ball")
        for team, color in COLORS.items():
            nearest.plot(minutes, five[team, "without"].loc[full, "ball_distance"], color=color, linewidth=2,
                         label=f"{team}, without the ball")
        nearest.axhline(pressure["away"][1], color="dimgray", linewidth=1.5, linestyle="--",
                        label=f"away, average of period 1 ({pressure['away'][1]:.1f} m)")
        for ax in (widths, nearest):
            ax.grid(alpha=0.3)
        nearest.set_xlabel("Period clock (min)")
    axes[0, 0].set_ylabel("Open play")
    axes[1, 0].set_ylabel("Width of the home team,\nlast 5 minutes (m)")
    axes[2, 0].set_ylabel("Nearest player to the ball,\nlast 5 minutes (m)")
    axes[0, 0].set_xlim(0, 50)
    axes[1, 0].set_ylim(28, 60)
    axes[2, 0].set_ylim(2, 9)
    axes[0, 0].legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=3, fontsize=10, frameon=False)
    axes[1, 0].legend(loc="upper right", ncols=3, fontsize=10)
    axes[2, 0].legend(loc="lower right", ncols=3, fontsize=10)
    fig.suptitle("Only open play counts (white = stopped, black lines = goals)\n"
                 "One average over all moments hides two very different shapes", fontsize=13)
    return fig


def save(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=110)
    print("Saved:", path)


if __name__ == "__main__":
    print("Loading the match and its events, computing every metric for both teams...", flush=True)
    match = load_match(HOME_PATH, AWAY_PATH)
    events = load_events(EVENTS_PATH, match)
    tables = match_metrics(match, GOALKEEPERS)
    owner = team_in_possession(match)
    state = play_state(match, GOALKEEPERS)
    phases = phase_tables(tables, owner, state)
    os.makedirs(FIG_DIR, exist_ok=True)

    print_checks("Sample_Game_1", match, events, owner, state)
    paths = [path.replace("Game_1", "Game_2") for path in (HOME_PATH, AWAY_PATH, EVENTS_PATH)]
    if all(os.path.exists(path) for path in paths):
        second = load_match(*paths[:2])
        print_checks("Sample_Game_2", second, load_events(paths[2], second), team_in_possession(second),
                     play_state(second, GOALKEEPERS))
    print_pressing(events, match, tables, owner)
    print()

    fig, axes = plt.subplots(3, 2, figsize=(16, 17.2), layout="constrained")
    draw_set_piece(axes[0, 0], match, state)
    draw_balls_won(axes[0, 1], match, balls_won(match, owner, state))
    draw_pressure(axes[1, 0], match, tables, phases, period=1, since=0)
    draw_pressure(axes[1, 1], match, tables, phases, period=2, since=30 * 60)
    draw_pressing(axes[2, 0], match, events, tables, owner, "away", 1)
    draw_pressing(axes[2, 1], match, events, tables, owner, "away", 2)
    save(fig, "day17_on_the_pitch.png")
    save(draw_match(tables, phases, owner, state, score_timeline(events)), "day17_phases.png")
    plt.show()
