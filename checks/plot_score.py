"""Day 25: the deviation score through the whole match. When is a team not as usual, and why?

Printed checks, for both sample matches when the second one is in data/raw. How often is each team beyond the edge,
when does it stay there, and because of what? And a test of the two kinds of reasons (deviation.WHERE and HOW): when
the game has moved to another part of the pitch, both teams should leave their normal together. When a team plays in
another way, it should be alone. The score of one team knows nothing about the score of the other one.

Figure 1 (day25_score.png): the score of both teams with and without the ball, one column per minute, under what
happens around the game.

Figure 2 (day25_reasons.png): what is behind the score. Has the game moved, or has the team changed?

    python checks/plot_score.py 100

also shuffles the match 100 times, so that nothing can have changed, and counts how often each team is beyond the edge
then. That takes about 1.5 s for each of them.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prometheus.deviation import WHERE, deviation, runs_outside, typical
from prometheus.display import mmss, reason
from prometheus.drawing import LONG, draw_lanes, draw_reasons, draw_score, save, score_legend, show
from prometheus.match_context import context_events
from prometheus.metrica_adapter import AWAY_PATH, HOME_PATH, load_match
from prometheus.metrica_events import EVENTS_PATH, load_events, second_sample
from prometheus.phases import phase_tables, play_state
from prometheus.places import looks
from prometheus.possession import team_in_possession
from prometheus.schema import TEAMS, normalize_direction
from prometheus.shuffle import shuffled
from prometheus.team_metrics import match_metrics

SEED = 25
SAME_PLAY = [(("home", "with"), ("away", "without")), (("away", "with"), ("home", "without"))]  # seen from both sides
TITLES = {"Sample_Game_1": "Most minutes are as usual. After its change at 40:03 those of the away team are not",
          "Sample_Game_2": "Both teams play as usual, until the game moves to one side near the end"}


def measure(match):
    """The metric tables of both teams with and without the ball, and their players once per second."""
    phases = phase_tables(match_metrics(match), team_in_possession(match), play_state(match))
    return {(team, phase): (table, looks(normalize_direction(match, team), table, team))
            for team, split in phases.items() for phase, table in split.items()}


def score(series):
    """The deviation score of both teams with and without the ball, once per minute."""
    return {(team, phase): deviation(table, rows, phase) for (team, phase), (table, rows) in series.items()}


# ---------------------------------------------------------------- the checks

def outside(scores, team):
    """At how many moments a team is beyond the edge, with and without the ball together, and of how many answers."""
    answers = pd.concat([scores[team, phase]["score"].dropna() for phase in ("with", "without")])
    return (answers > 1).sum(), len(answers)


def print_scores(scores):
    """How often each team is beyond the edge, and every time it stays there."""
    print("  Moments beyond the edge (when nothing changes it is about 1 in 20):")
    for (team, phase), moments in scores.items():
        halves = [f"{(half > 1).sum():2} of {half.count()} in period {period}"
                  for period, half in moments["score"].groupby(moments["period"])]
        print(f"    {f'{team} {phase} the ball':21}  {', '.join(halves)}")
    print("    together: " + ", ".join(f"{team} {count} of {answers} ({count / answers:.0%})" for team in TEAMS
                                       for count, answers in [outside(scores, team)]))
    print(f"  {LONG} moments in a row or more, and typically why:")
    for (team, phase), moments in scores.items():
        for run in runs_outside(moments, LONG):
            begin, end = (mmss(second) for second in run["timestamp"].iloc[[0, -1]])
            print(f"    {team} {phase} the ball, period {run['period'].iloc[0]}, {begin} to {end}, score up to "
                  f"{run['score'].max():.1f}. {reason(typical(run))}")


def print_both_teams(scores):
    """When a team is beyond the edge, is the other team, too? For both kinds of reasons."""
    where = [metric for metrics in WHERE.values() for metric in metrics]
    found = []  # (the reason is where the game is played, the other team is beyond the edge, too)
    for pair in SAME_PLAY:
        for one, other in (pair, pair[::-1]):
            why = scores[one].loc[scores[one]["score"] > 1, "what"]
            found += zip(why.isin(where), scores[other]["score"][why.index] > 1)
    print("  When a team is beyond the edge, is the other team, too, in the same minutes of play?")
    for kind, words in ((True, "where the game is played"), (False, "how the team plays")):
        both = [too for reason_is_where, too in found if reason_is_where == kind]
        print(f"    when the reason is {words}: at {sum(both)} of {len(both)} moments")


def print_luck(series, scores, shuffles):
    """How often is each team beyond the edge in shuffled matches, where nothing can have changed?"""
    rng, luck = np.random.default_rng(SEED), []
    for _ in range(shuffles):
        cards = {key: shuffled(*tables, rng) for key, tables in series.items()}
        dealt = score(cards)
        luck.append({team: np.divide(*outside(dealt, team)) for team in TEAMS})
    luck = pd.DataFrame(luck)
    print(f"  Is that more than luck? {shuffles} shuffled matches, in which nothing has changed:")
    for team in TEAMS:
        real = np.divide(*outside(scores, team))
        print(f"    {team}: {luck[team].mean():.1%} on average and {luck[team].max():.1%} at most, "
              f"as often as in the real match ({real:.1%}) in {(luck[team] >= real).sum()} of {shuffles}")


# ---------------------------------------------------------------- the figures

def draw_match(scores, clock, context, state, title):
    """Figure 1: what happens around the game, and the score of both teams with and without the ball."""
    fig, axes = plt.subplots(1 + len(scores), 2, figsize=(16, 12), sharex=True, layout="constrained",
                             height_ratios=[0.6] + [1.4] * len(scores))
    until = max(50, np.ceil(clock["timestamp"].max() / 60))
    highest = max(1, *(moments["score"].max() for moments in scores.values()))
    for column, period in zip(axes.T, (1, 2)):
        draw_lanes(column[0], clock, context, state, period)
        around = context[context["period"] == period]
        for ax, ((team, phase), moments) in zip(column[1:], scores.items()):
            half = moments[moments["period"] == period]
            draw_score(ax, half, team, until)
            ax.set_ylim(0, 1.55 * highest)  # room for the reasons
            for minute in around.loc[around["kind"] == "goal", "timestamp"] / 60:
                ax.axvline(minute, color="black", linewidth=1, zorder=1)
            for minute in around.loc[(around["kind"] == "substitution") & (around["team"] == team), "timestamp"] / 60:
                ax.axvline(minute, color="gray", linewidth=1.2, linestyle=":", zorder=1)
            ax.set_title(f"not as usual at {(half['score'] > 1).sum()} of {half['score'].count()} moments",
                         loc="right", fontsize=11, color="#666666")
            if period == 1:
                ax.set_title(f"{team} {phase} the ball", loc="left", fontsize=14, fontweight="bold")
        column[-1].set_xlabel("Period clock (min)", fontsize=12)
    events, _ = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles=score_legend() + events, loc="outside lower center", ncols=len(score_legend()), fontsize=11)
    fig.suptitle(f"{title}\none column per minute, for the five minutes before it. Above 1 = not as usual; "
                 "when nothing changes, about 1 column in 20 is up there, too", fontsize=14)
    return fig


def draw_why(scores, clock):
    """Figure 2: what is behind the score, always the two teams together that see the same minutes of play."""
    fig, axes = plt.subplots(5, 2, figsize=(16, 10.5), sharex=True, layout="constrained",
                             height_ratios=[1, 1, 0.02, 1, 1])
    until = max(50, np.ceil(clock["timestamp"].max() / 60))
    for ax in axes[2]:
        ax.set_visible(False)
    for column, period in zip(axes.T, (1, 2)):
        for ax, (team, phase) in zip(np.delete(column, 2), [*SAME_PLAY[0], *SAME_PLAY[1]]):
            moments = scores[team, phase]
            image = draw_reasons(ax, moments[moments["period"] == period], until)
            if period == 1:
                ax.set_title(f"{team} {phase} the ball", loc="left", fontsize=14, fontweight="bold")
            else:
                ax.set_yticklabels([])
        column[0].set_title(f"Period {period}", loc="right", fontsize=13)
        column[-1].set_xlabel("Period clock (min)", fontsize=12)
    bar = fig.colorbar(image, ax=axes, location="bottom", shrink=0.45, aspect=60, pad=0.01, ticks=[-1, 0, 1])
    bar.ax.set_xticklabels(["the edge\nless than normal", "normal", "the edge\nmore than normal"], fontsize=12)
    bar.outline.set_visible(False)
    fig.suptitle("Has the game moved, or has the team changed? What is behind the score, dot = beyond the edge\n"
                 "dots in the two upper rows, for both teams at once and in opposite colours: "
                 "the game is played somewhere else\n"
                 "dots in the four lower rows: this team plays in another way", fontsize=14)
    return fig


if __name__ == "__main__":
    shuffles = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    print("Loading the match, computing the score of both teams...", flush=True)
    match = load_match(HOME_PATH, AWAY_PATH)
    samples = {"Sample_Game_1": (match, load_events(EVENTS_PATH, match))}
    if other := second_sample():
        samples["Sample_Game_2"] = other
    for name, (match, events) in samples.items():
        print(f"\n{name}:", flush=True)
        series = measure(match)
        scores = score(series)
        print_scores(scores)
        print_both_teams(scores)
        if shuffles:
            print_luck(series, scores, shuffles)
        state = play_state(match)
        clock = series["home", "with"][0][["period", "timestamp"]]
        ending = "" if name == "Sample_Game_1" else "_second_match"
        save(draw_match(scores, clock, context_events(match, events, state), state, TITLES[name]),
             f"day25_score{ending}.png")
        save(draw_why(scores, clock), f"day25_reasons{ending}.png")
    show()
