"""Day 16: who has the ball? How often the rule is right, the rule in one picture, and the whole match.

Printed check: in many frames the event data leaves no doubt about whose ball
it is: while a pass is on its way, and after a completed pass until the next
event. The rule in possession.py only sees positions. How often does it say
the same? The second sample match is checked too when its files are in data/raw.

There is a catch. In the Metrica files every pass runs along a perfectly
straight line at constant speed, so the path of the ball was filled in between
the events, not measured. A camera will do worse. That is why the check is
repeated with a ball that is moved and hidden on purpose.

Figure 1 (day16_who_has_the_ball.png): the rule in one picture. Left the path
of the ball in the colour of the team that has it, right how near each team is
to the ball, with the passes of the event data on top to compare.

Figure 2 (day16_possession.png): the whole match. Who has the ball, the share
of the last 5 minutes, and the width of both teams with and without the ball.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prometheus.display import AWAY_COLOR, FIG_DIR, HOME_COLOR, mmss
from prometheus.event_metrics import score_timeline
from prometheus.metrica_adapter import AWAY_PATH, FPS, GOALKEEPERS, HOME_PATH, load_match
from prometheus.metrica_events import EVENTS_PATH, load_events
from prometheus.pitch import draw_pitch
from prometheus.possession import REACH, nearest_distance, team_in_possession
from prometheus.schema import BALL
from prometheus.team_metrics import OPPONENT, match_metrics
from prometheus.time_windows import window_means

COLORS = {"home": HOME_COLOR, "away": AWAY_COLOR}
SCENE = (1, 18 * 60 + 18, 18 * 60 + 50)  # figure 1: period, from second, to second
FLIES_PAST = 18 * 60 + 34.1              # a home pass passes close to an away player


# ---------------------------------------------------------------- the check

def sure_team(events, frames):
    """Whose ball is it beyond doubt? From each pass until the ball arrives; if a teammate got it, until the next event."""
    next_event = events.groupby("period")["frame"].shift(-1)
    until = events["end_frame"].mask(events["outcome"] == "complete", np.fmax(events["end_frame"], next_event))
    passes = events.assign(until=until.astype(int))[events["type"] == "pass"]
    sure = pd.Series(None, index=frames, dtype=object)
    for event in passes.itertuples():
        sure.loc[event.frame:event.until] = event.team
    return sure


def compare(match, sure, **rule):
    """How often the rule is right, wrong or silent (%), and in which part of the time with a visible ball we can tell."""
    visible = match[match["team"] == BALL].set_index("frame")["is_visible"]
    asked = sure.notna() & visible
    answer = team_in_possession(match, **rule)[asked]
    right, silent = (answer == sure[asked]).mean(), answer.isna().mean()
    return {"right": 100 * right, "wrong": 100 * (1 - right - silent), "no answer": 100 * silent,
            "events are sure": 100 * asked.sum() / visible.sum()}


def disturb(match, seed, off_by=0.0, hidden=0.0):
    """The same match with a badly measured ball: `off_by` meters off on average, or hidden for a share of the time."""
    rng = np.random.default_rng(seed)  # the same seed gives the same "random" numbers every time
    rows = np.flatnonzero(match["team"] == BALL)
    ball = match.iloc[rows].copy()
    # The error drifts, as with a real tracker: random steps, averaged over half a second.
    error = pd.DataFrame(rng.normal(size=(len(ball), 2))).rolling(FPS // 2, center=True, min_periods=1).mean()
    error *= off_by / np.hypot(error[0], error[1]).mean()
    ball[["x", "y"]] += error.to_numpy()
    gone = np.repeat(rng.random(len(ball) // 10 + 1) < hidden, 10)[:len(ball)]  # hidden for 0.4 s at a time
    ball.loc[gone, ["x", "y"]] = np.nan
    ball["is_visible"] = ball["x"].notna()
    return pd.concat([match[match["team"] != BALL], ball])


def compare_disturbed(match, sure, **how):
    """The same comparison with a disturbed ball: the average of five different random disturbances."""
    return pd.DataFrame([compare(disturb(match, seed, **how), sure) for seed in range(5)]).mean()


def off_the_line(match, events):
    """How far do completed passes of at least 1 s stray from a straight line at constant speed (median, m)?"""
    ball = match[match["team"] == BALL].set_index("frame")[["x", "y"]]
    passes = events[(events["type"] == "pass") & (events["outcome"] == "complete")
                    & (events["end_frame"] - events["frame"] >= FPS)]
    largest = []
    for start, end in zip(passes["frame"] + 2, passes["end_frame"] - 2):  # without the kick and the first touch
        path = ball.loc[start:end].to_numpy()
        largest.append(np.hypot(*(path - np.linspace(path[0], path[-1], len(path))).T).max())
    return len(largest), np.nanmedian(largest)


def print_check(match, events):
    """The rule against the event data: both sample matches, then a ball that is measured badly on purpose."""
    frames = match.loc[match["team"] == BALL, "frame"]
    sure = sure_team(events, frames)
    results = {"Sample_Game_1": compare(match, sure), "  without the touch": compare(match, sure, touch=0)}

    paths = [path.replace("Game_1", "Game_2") for path in (HOME_PATH, AWAY_PATH, EVENTS_PATH)]
    if all(os.path.exists(path) for path in paths):
        second = load_match(*paths[:2])
        second_sure = sure_team(load_events(paths[2], second), second.loc[second["team"] == BALL, "frame"])
        results["Sample_Game_2"] = compare(second, second_sure)
        results["  without the touch "] = compare(second, second_sure, touch=0)
    results["Game 1, ball 0.5 m off"] = compare_disturbed(match, sure, off_by=0.5)
    results["Game 1, ball 1 m off"] = compare_disturbed(match, sure, off_by=1.0)
    results["Game 1, ball hidden 20%"] = compare_disturbed(match, sure, hidden=0.2)

    print("\nThe rule against the event data, where the events are sure whose ball it is (%):")
    print(pd.DataFrame(results).T.round(1).to_string())
    print("\nThe ball on {} completed passes of at least 1 s: {:.2f} m from a straight line at constant speed "
          "(median)".format(*off_the_line(match, events)))


# ---------------------------------------------------------------- the figures

def draw_scene(match, events, owner):
    """Figure 1: half a minute on the pitch, and the distances that decide who has the ball."""
    period, start, end = SCENE
    ball = match[(match["team"] == BALL) & (match["period"] == period)
                 & match["timestamp"].between(start, end)].set_index("frame")
    passes = events[(events["type"] == "pass") & events["frame"].between(ball.index[0], ball.index[-1])]
    clock, has_ball = ball["timestamp"], owner[ball.index]

    fig, (pitch, ax) = plt.subplots(1, 2, figsize=(16, 6.4), width_ratios=[1.15, 1], layout="constrained")
    draw_pitch(pitch)
    for team, color in COLORS.items():
        path = ball[has_ball == team]
        pitch.plot(path["x"], path["y"], ".", color=color, markersize=7, zorder=3)
        own = passes[passes["team"] == team]
        pitch.scatter(own["start_x"], own["start_y"], s=190, color=color, edgecolors="black", zorder=4)
    for event in passes.itertuples():
        pitch.text(event.start_x, event.start_y, event.player_id.replace("Player", ""), color="white", fontsize=8,
                   fontweight="bold", ha="center", va="center", zorder=5)
    pitch.set_title(f"Period {period}, {mmss(start)} to {mmss(end)}: the path of the ball\n"
                    "colour = the team that has it, numbers = who plays a pass (event data)", fontsize=11)

    top = 12
    for team, color in COLORS.items():
        ax.fill_between(clock, 0, top, where=has_ball == team, color=color, alpha=0.15, linewidth=0, step="mid")
        ax.plot(clock, nearest_distance(match[match["frame"].isin(ball.index)], team)[ball.index],
                color=color, linewidth=2, label=f"nearest {team} player")
        own = passes[passes["team"] == team]
        ax.plot(own["timestamp"], [top - 0.5] * len(own), "v", color=color, markeredgecolor="black", markersize=9)
    ax.plot([], [], "v", color="lightgray", markeredgecolor="black", markersize=9, label="pass in the event data")
    ax.axhline(REACH, color="dimgray", linestyle="--", linewidth=1.5)
    ax.text(start + 0.8, REACH + 0.1, f"{REACH} m", color="dimgray", va="bottom")
    ax.annotate("a pass flies past\nan away player:\ntoo short to count", xy=(FLIES_PAST, 1.2),
                xytext=(FLIES_PAST, 8.4), ha="center", fontsize=10,
                arrowprops=dict(arrowstyle="->", color="black"), zorder=6)
    ax.set_xlim(start, end)
    ax.set_ylim(0, top)
    ax.xaxis.set_major_formatter(lambda seconds, _: mmss(seconds))
    ax.set_xlabel("Period clock")
    ax.set_ylabel("Distance to the ball (m)")
    ax.set_title("How near is each team to the ball?\nbackground = the team that has it, from these distances alone",
                 fontsize=11)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=3)
    return fig


def last_five_minutes(tables, owner):
    """Home's share of the ball (%) and each team's width with and without it, over the last 5 minutes."""
    table = tables["home"][["period", "timestamp"]].copy()
    for team in COLORS:
        table[team] = (owner == team).astype(float)
        for when, side in (("with", team), ("without", OPPONENT[team])):
            table[f"{team} {when}"] = tables[team]["width"].where(owner == side, 0.0)
    means = window_means(table, list(table.columns[2:]), 5)
    share = 100 * means["home"] / (means["home"] + means["away"])
    # The window averages all frames; divided by the share of the frames that count, only those are left.
    widths = {f"{team} {when}": means[f"{team} {when}"] / means[side] for team in COLORS
              for when, side in (("with", team), ("without", OPPONENT[team]))}
    return share, pd.DataFrame(widths)


def draw_match(tables, owner, goals):
    """Figure 2: who has the ball over the whole match, and what that does to the width of the teams."""
    share, widths = last_five_minutes(tables, owner)
    clock = tables["home"]
    fig, axes = plt.subplots(3, 2, figsize=(16, 10), sharex=True, sharey="row", height_ratios=[0.4, 1.2, 1.7],
                             layout="constrained")
    for col, period in enumerate((1, 2)):
        half = clock["period"] == period
        full = half & (clock["timestamp"] >= 5 * 60)  # from the first full window on
        strip, middle, bottom = axes[:, col]

        minutes = clock.loc[half, "timestamp"] / 60
        for team, color in COLORS.items():
            strip.fill_between(minutes, 0, 1, where=owner[half] == team, color=color, linewidth=0, step="mid")
        strip.set_yticks([])
        strip.set_title(f"Period {period}", loc="right", fontsize=13)
        for goal in goals[goals["period"] == period].itertuples():
            for ax in axes[:, col]:
                ax.axvline(goal.timestamp / 60, color="black", linewidth=1, zorder=3)
            strip.annotate(f"{goal.home}-{goal.away}", (goal.timestamp / 60, 1), xycoords=("data", "axes fraction"),
                           xytext=(0, 3 + 12 * (goal.Index % 2)), textcoords="offset points",  # goals can be close
                           ha="center", color="dimgray", fontsize=11)

        minutes, value = clock.loc[full, "timestamp"].iloc[::FPS] / 60, share[full].iloc[::FPS]  # one point per second
        middle.plot(minutes, value, color="black", linewidth=1.2)
        middle.fill_between(minutes, 50, value, where=value >= 50, color=HOME_COLOR, alpha=0.35, linewidth=0)
        middle.fill_between(minutes, 50, value, where=value <= 50, color=AWAY_COLOR, alpha=0.35, linewidth=0)
        middle.axhline(50, color="dimgray", linewidth=1)

        for team, color in COLORS.items():
            for when, style in (("with", "-"), ("without", "--")):
                bottom.plot(minutes, widths.loc[full, f"{team} {when}"].iloc[::FPS], color=color, linestyle=style,
                            linewidth=2, label=f"{team} {when} the ball")
        bottom.grid(alpha=0.3)
        bottom.set_xlabel("Period clock (min)")
    axes[0, 0].set_ylabel("Who has\nthe ball")
    axes[1, 0].set_ylabel("Home's share of the ball,\nlast 5 minutes (%)")
    axes[2, 0].set_ylabel("Team width,\nlast 5 minutes (m)")
    axes[0, 0].set_xlim(0, 50)
    axes[1, 0].set_ylim(0, 100)
    axes[2, 0].set_ylim(25, 60)
    axes[2, 0].annotate("hardly any data: the game is\nstopped from 25:39 to 28:19", xy=(31.2, 46.3), xytext=(33.6, 57),
                        va="center", fontsize=10, arrowprops=dict(arrowstyle="->", color="black"))
    fig.legend(*axes[2, 0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    fig.suptitle("Home red, away blue, white = ball not in view. With the ball (solid lines) both teams are wider "
                 "than without it (dashed)\nblack lines = goals; stoppages with the ball in view are still included", fontsize=13)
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
    os.makedirs(FIG_DIR, exist_ok=True)

    print_check(match, events)
    print()
    save(draw_scene(match, events, owner), "day16_who_has_the_ball.png")
    save(draw_match(tables, owner, score_timeline(events)), "day16_possession.png")
    plt.show()
