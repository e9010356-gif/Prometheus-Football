"""Day 37: does the system know when it cannot see?

    python checks/plot_blind.py            the match Düsseldorf - Nürnberg
    python checks/plot_blind.py J03WOY     another match (matches.py)

Data is taken away from a real match, and the list of all changes (change_list.py) is made again. Nothing may come in that
was not there before. And what is not found any more should be lost with a "no decision", not in silence (sight.py).

Figure 1 (day37_what_is_left.png): one match, seen by worse and worse cameras. What is left of the list, and when does the
system say that it cannot see?

Figure 2 (day37_zoom.png): somebody zooms in, and a goalkeeper seems to go back to his goal. Why averages of two different
pictures cannot be compared.

    python checks/plot_blind.py 4

takes data away from every match that is in data/raw, in every way that a camera can fail: the picture is too narrow, or
somebody zooms in later on, players or the ball get lost again and again, one player is gone for good, the camera is off.
Then two questions are asked, 4 times for each of them:

  - nothing else happens. Is there anything new in the list?
  - one team drops back by 5 m at some minute (it never did). Is that in the list? If not, does the system say that it
    could not have seen it?

Figure 3 (day37_no_decision.png): the answers. With 4 this takes about five minutes for every match.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from plot_changes import tables
from plot_how_small import NEAR, WHOLE, measured, played_like_this, proofs
from plot_lasting import measure, what_to_do
from plot_list import WHOSE, the_list

from prometheus.camera import hide, looks_at, through_camera
from prometheus.change_list import span
from prometheus.changes import average_of, metric_series
from prometheus.deviation import MINUTES
from prometheus.drawing import draw_pitch, save, show
from prometheus.lasting import PHASES
from prometheus.match_context import context_events
from prometheus.matches import is_here, load
from prometheus.phases import play_state
from prometheus.pitch import HALF_WIDTH, PITCH_LENGTH
from prometheus.possession import team_in_possession
from prometheus.schema import BALL, TEAMS, attack_direction
from prometheus.sight import DROP, WAY, from_when_to_when, of_a_team, sight
from prometheus.time_windows import frames_in

SEED = 37
EXAMPLE = "J03WPY"
WIDTHS = (PITCH_LENGTH, 70, 60, 50, 40)  # meters of the pitch in the picture of figure 1. The first one shows it all
SPELL = 10          # seconds: so long a player or the ball is lost on average, until he is found again
BREAK = 10          # minutes without any picture
ZOOM = "J03WQQ", "home", 2, 15, 70  # figure 2: match, team, half, from this minute on, so many meters of the pitch
REALLY, SEES, COLOR_NAMES = "#707070", "#d95f02", {"home": "red", "away": "blue"}
BEGINS = (10, 30)   # minutes of a half: the team drops back somewhere in between, and so does the view get worse
TOGETHER = 2        # minutes: two entries that are farther apart do not tell the same change
OFF, PAUSE, ONE = "the camera is off until the half ends", f"no picture for {BREAK} minutes", "one player is gone for good"
FOUND, UNSURE = "in the list", "not in the list: \"no decision\""
MISSED = "not in the list, although the system says that it would see it"


# ---------------------------------------------------------------- what can go wrong

def lost(match, who, share, rng):
    """The same match, but these are lost again and again, everybody on his own, for this share of the time.

    who: True or False for every row: the players, or the ball
    """
    frames, gone = match["frame"].to_numpy(), np.zeros(len(match), dtype=bool)
    per_second = frames_in(match[match["team"] == BALL], 1 / 60)
    for _, rows in match[who].groupby("player_id", observed=True):
        spells = round(2 * frames.max() / per_second * share / SPELL) + 10  # more than enough of them
        lengths = rng.exponential([SPELL * (1 - share) / share, SPELL], size=(spells, 2)) * per_second
        borders = np.cumsum(lengths.ravel())  # there, gone, there, gone ...
        place = match.index.get_indexer(rows.index)
        gone[place] = np.searchsorted(borders, frames[place]) % 2 == 1
    return hide(match, pd.Series(gone, index=match.index))


ALWAYS = {  # from the first minute on
    **{f"the camera shows {width} m": lambda match, rng, width=width: through_camera(match, width)
       for width in (70, 60, 50, 40)},
    **{f"every player is lost for {share:.0%}": lambda match, rng, share=share: lost(
        match, match["team"] != BALL, share, rng) for share in (0.1, 0.2)},
    "the ball is lost for half of the time": lambda match, rng: lost(match, match["team"] == BALL, 0.5, rng)}
LATER = [*[name for name in ALWAYS if name.endswith(("60 m", "50 m", "40 m"))], ONE, OFF, PAUSE]  # from some minute on


def seen_by(match, lose, seed, usual=None, like=None):
    """Both teams as they look in a match from which something was taken away: like plot_lasting.measure().

    usual, like: the same match without a change, and which team has changed. Then the ball stays where it was there
    """
    match = lose(match, np.random.default_rng(seed))
    owner, state = team_in_possession(match), play_state(match)
    return measure(match, owner, state) if usual is None else measured(match, owner, state, usual, like)


def from_then_on(one, other, period, minute):
    """`one` until this minute of this half, and `other` until the end of the match. Both: from measure()"""
    def late(rows):
        return (rows["period"] > period) | ((rows["period"] == period) & (rows["timestamp"] > 60 * minute))

    def of_one_size(rows):
        """places.looks() only takes moments with the usual number of players. After a red card that can be ten in one of
        them and nine in the other, so it is asked again."""
        players = rows.groupby("frame")["frame"].transform("size")
        return rows[players == players.mode().max()].reset_index(drop=True)

    return {key: (pd.concat([table[~late(table)], new[late(new)]]),
                  of_one_size(pd.concat([rows[~late(rows)], there[late(there)]])))
            for (key, (table, rows)), (new, there) in zip(one.items(), other.values())}


def nothing(series):
    """The same match without any picture."""
    clock = ["period", "timestamp"]
    return {key: (table[clock].reindex(columns=table.columns), rows.iloc[:0]) for key, (table, rows) in series.items()}


def gets_worse(name, good, bad, period, minute):
    """The match is seen as `good` until this minute, and from then on something goes wrong."""
    if name == OFF:  # after half-time it works again
        return from_then_on(good, nothing(good), period, minute) if period == 2 else from_then_on(
            from_then_on(good, nothing(good), period, minute), good, 1, np.inf)
    if name == PAUSE:
        return from_then_on(from_then_on(good, nothing(good), period, minute), good, period, minute + BREAK)
    return from_then_on(good, bad, period, minute)


# ---------------------------------------------------------------- what the list says

def tells_the_same(one, other):
    """May two entries tell the same change? The same half, about the same time, and the same team. When the game has moved,
    both teams see it. When both entries only have players who go somewhere else, one of them has to be the same."""
    def when(entry):
        times = [span(part) for part in [entry, *entry.metrics, *entry.moves]]
        times += [(count["begin"] / 60 - MINUTES, count["end"] / 60) for count in entry.counted]
        return min(begin for begin, _ in times) - TOGETHER, max(end for _, end in times)

    (begin, end), (its_begin, its_end) = when(one), when(other)
    if one.period != other.period or begin > its_end or its_begin > end:
        return False
    if "game" in (one.kind, other.kind):
        return one.kind == other.kind
    players = [{move["player_id"] for move in entry.moves} for entry in (one, other)]
    return (one.team == other.team or "both" in (one.team, other.team)) and (
        {one.kind, other.kind} != {"players"} or bool(players[0] & players[1]))


def new_ones(entries, before):
    """The entries that tell something of which `before` does not know."""
    return [entry for entry in entries if not any(tells_the_same(entry, other) for other in before)]


def dropped(entries, team, period, minute):
    """Does the list say that this team dropped back at this minute? The moment may be off by NEAR, or in its own doubt."""
    return any(entry.period == period and proofs(entry, WHOLE, team, DROP) and (
        abs(entry.minute - minute) <= NEAR or entry.begin <= minute <= entry.latest) for entry in entries)


def take_away(name, match, events, times, rng):
    """Everything that can go wrong, so many times each: one row for every list that was made."""
    direction = {team: attack_direction(match, team) for team in TEAMS}

    def views(lose):
        """The match in this view, as it was and with each of both teams DROP meters deeper"""
        seed = rng.integers(2 ** 32)
        usual = seen_by(match, lose, seed)
        return usual, {team: seen_by(played_like_this(match, direction, team, WHOLE, DROP), lose, seed, usual, team)
                       for team in TEAMS}

    everything = views(lambda match, rng: match)
    context = context_events(match, events, play_state(match))
    as_it_was, rows, others = the_list(everything[0], context), [], []

    def nothing_happens(case, when, series):
        """The list when no team drops back. first: what is new in it, and was not in any list of this match before."""
        entries = the_list(series, context)
        new, lost = new_ones(entries, as_it_was), new_ones(as_it_was, entries)
        first = new_ones(new, others)
        others.extend(first)
        rows.append({"match": name, "case": case, "when": when, "new": len(new), "first": len(first)} | (
            {"left": len(as_it_was) - len(lost), "of": len(as_it_was)} if when == "always" else {}))

    def ask(case, when, usual, changed, team, period, minute):
        """The same list with a team that drops back at this minute."""
        series = from_then_on(usual, changed[team], period, minute)
        clear, _ = of_a_team(tables(series)[0], period)
        seen = from_when_to_when(clear)
        rows.append({"match": name, "case": case, "when": when, "clear": clear[minute],
                     "says": seen is not None and seen[0] <= minute <= seen[1],
                     "found": dropped(the_list(series, context), team, period, minute)})

    turns = [(TEAMS[turn % 2], 1 + turn // 2 % 2, *rng.integers(BEGINS[0], BEGINS[1] + 1, size=2)) for turn in range(times)]
    for team, period, minute, _ in turns:
        ask("everything is in view", "always", *everything, team, period, minute)
    for case in [*ALWAYS, ONE, OFF, PAUSE]:
        bad = views(ALWAYS[case]) if case in ALWAYS else everything
        if case in ALWAYS:
            nothing_happens(case, "always", bad[0])
            for team, period, minute, _ in turns:
                ask(case, "always", *bad, team, period, minute)
        for number, (team, period, minute, since) in enumerate(turns if case in LATER else ()):
            if case == ONE and number % 4 == 0:  # every fourth time another one, who is there from the beginning to the end
                there = match[(match["team"] == TEAMS[number // 4 % 2]) & ~match["is_goalkeeper"]]
                often = there["player_id"].astype(str).value_counts()
                player = rng.choice(sorted(often.index[often > 0.95 * often.max()]))
                bad = views(lambda match, rng: hide(match, match["player_id"] == player))
            usual = gets_worse(case, everything[0], bad[0], period, since)
            nothing_happens(case, "later", usual)
            ask(case, "later", usual, {team: gets_worse(case, everything[1][team], bad[1][team], period, since)},
                team, period, minute)
        print(f"  {case}", flush=True)
    return pd.DataFrame(rows)


def print_answers(table):
    """What was found, what was lost with a "no decision" and what in silence, and what is new without any reason."""
    asked = table[table["found"].notna()].astype({"found": bool, "says": bool})
    kind = np.select([asked["found"], ~asked["says"]], [FOUND, UNSURE], MISSED)
    print(f"\nOne team drops back by {DROP} m. What does the list say (%)?")
    shares = pd.crosstab([asked["when"], asked["case"]], kind, normalize="index").reindex(
        columns=[FOUND, UNSURE, MISSED], fill_value=0)
    fresh = table[table["new"].notna()].groupby(["when", "case"])["new"]
    left = table[table["of"].notna()].groupby(["when", "case"])[["left", "of"]].sum().astype(int)
    print(shares.mul(100).round().astype(int).set_axis(["in the list", "no decision", "missed"], axis=1).assign(**{
        "times": asked.groupby(["when", "case"]).size(),
        "lists with something new": [f"{(fresh.get_group(key) > 0).sum()} of {len(fresh.get_group(key))}"
                                     if key in fresh.groups else "" for key in shares.index],
        "real changes left": ["{} of {}".format(*left.loc[key]) if key in left.index else "" for key in shares.index]}
        ).to_string())
    lists = table[table["new"].notna()]
    print(f"\nWhen no team drops back, {(lists['new'] > 0).sum()} of {len(lists)} lists have something new in them, "
          f"{lists['first'].sum():.0f} different changes in all")
    says = asked["says"]
    print(f"The system says that it would see it: found in {asked.loc[says, 'found'].mean():.1%} of {says.sum()}. It says "
          f"\"no decision\": found anyway in {asked.loc[~says, 'found'].mean():.1%} of {(~says).sum()}")
    print("How often is it found when it is so many times as clear as it has to be?")
    steps = pd.cut(asked["clear"], [-0.01, 0.5, 1, 1.5, 2, 3, 4, np.inf])
    print(asked.groupby(steps, observed=True)["found"].agg(["mean", "size"]).round(2).T.to_string())
    return shares


# ---------------------------------------------------------------- the figures

def draw_what_is_left(match, events, clubs):
    """Figure 1: one row for every camera, with the changes that it still sees."""
    state = play_state(match)
    context, rows = context_events(match, events, state), []
    for width in WIDTHS:
        series = seen_by(match, lambda match, rng: through_camera(match, width), 0)
        rows.append((width, the_list(series, context), sight(*tables(series))))
        print(f"  a camera that shows {width:.0f} m: {len(rows[-1][1])} changes; a team that drops back by {DROP} m, a home "
              f"player and an away player who go {WAY} m are seen from ... to ... minutes of each half:")
        print(rows[-1][2].round(2).to_string())
    clock = match.groupby("period")["timestamp"].max() / 60
    begin = {1: 0, 2: np.ceil(clock[1]) + 4}
    whole = rows[0][1]
    bands = {"team": 0.27, "home": 0, "away": -0.27}
    names = {"team": f"a team drops back by {DROP} m", "home": f"a player goes {WAY} m, {clubs.get('home', 'home')}",
             "away": f"a player goes {WAY} m, {clubs.get('away', 'away')}"}
    fig, ax = plt.subplots(figsize=(17, 9.6), layout="constrained")
    for row, (width, entries, seen) in enumerate(rows):
        for period in clock.index:
            for kind, y in bands.items():
                there = seen.loc[period, kind]
                ax.barh(-row + y, clock[period], left=begin[period], height=0.25, color="white", edgecolor="#b8b8b8",
                        hatch="////", linewidth=0, zorder=1)
                if there is not None:
                    ax.barh(-row + y, there[1] - there[0], left=begin[period] + there[0], height=0.25, color="#cfe3ef",
                            linewidth=0, zorder=2)
                if row == 0 and period == 1:
                    ax.text(begin[1] + clock[1] / 2, y, names[kind], ha="center", va="center_baseline", fontsize=11.5,
                            zorder=3)
        new, left = new_ones(entries, whole), 0
        for number, entry in enumerate(whole, start=1):
            same = [one for one in entries if tells_the_same(entry, one)]
            left += bool(same)
            y = -row + bands["team" if entry.metrics or entry.counted or entry.team == "both" else entry.team]
            x = begin[entry.period] + entry.minute
            ax.scatter(x, y, s=330, color=WHOSE[entry.team] if same else "white", edgecolors="black" if same else "#8a8a8a",
                       linewidths=1.3, linestyle="-" if same else (0, (3, 2)), zorder=4)
            ax.text(x, y, number, ha="center", va="center_baseline", fontsize=12, fontweight="bold",
                    color="white" if same else "#8a8a8a", zorder=5)
        for entry in new:
            ax.scatter(begin[entry.period] + entry.minute, -row + bands["team"], s=260, marker="X", color="#d62728",
                       edgecolors="black", zorder=6)
        ax.text(begin[2] + clock[2] + 1.5, -row, f"{left} of {len(whole)} changes" + (f"\n{len(new)} new" if new else "")
                + f"\neverybody in view\nin {seen['in_view'].sum() / seen['play'].sum():.0%} of the play", va="center",
                fontsize=13)
        ax.text(-1.5, -row, "the whole pitch\nin view" if width == PITCH_LENGTH else f"{width} m\nin the picture",
                ha="right", va="center", fontsize=14)
    ticks = [(period, minute) for period in clock.index for minute in (0, 15, 30, 45)]
    ax.set(xlim=(-1, begin[2] + clock[2] + 1), ylim=(-len(rows) + 0.4, 0.6), yticks=[],
           xticks=[begin[period] + minute for period, minute in ticks], xticklabels=[f"{m}:00" for _, m in ticks])
    ax.tick_params(labelsize=12)
    ax.spines[:].set_visible(False)
    for period, text in ((1, "first half"), (2, "second half")):
        ax.text(begin[period] + clock[period] / 2, 0.62, text, ha="center", va="bottom", fontsize=14)
    dots = [plt.Line2D([], [], linewidth=0, marker=marker, markersize=15, color=color, markeredgecolor=edge, label=label)
            for marker, color, edge, label in (("o", "#707070", "black", "a change of the list"), (
                "o", "white", "#8a8a8a", "not found any more"), ("X", "#d62728", "black", "new: with everything in view "
                                                                                         "it is not in the list"))]
    ax.legend(handles=[Patch(color="#cfe3ef", label="such a change would be seen at this time"),
                       Patch(facecolor="white", edgecolor="#b8b8b8", hatch="////", label="no decision"),
                       *dots[:3 if any(new_ones(entries, whole) for _, entries, _ in rows) else 2]],
              loc="upper center", bbox_to_anchor=(0.5, -0.05), ncols=5, frameon=False, fontsize=13)
    title = f"{clubs['home']} – {clubs['away']}, " if clubs else ""
    fig.suptitle(f"{title}seen by worse and worse cameras: what is left of the list of changes?", fontsize=17)
    return fig


def draw_zoom(match, clubs, team, period, since, width):
    """Figure 2: how far a goalkeeper is from his goal, where he really is and what a camera sees that zooms in."""
    keeper = []
    for shows in (PITCH_LENGTH, width):
        series = seen_by(match, lambda match, rng: through_camera(match, shows), 0)
        values, play, _ = metric_series({phase: series[team, phase][0] for phase in PHASES}, period)["gk_depth"]
        keeper.append((average_of(values.T, play.T)[:, None], play.sum(axis=1)[:, None]))  # with the ball and without it
    (there, play), (sees, seen) = keeper
    clock = np.arange(len(play)) + 0.5
    before, after = clock < since, clock > since
    fig, (pitch, ax) = plt.subplots(1, 2, figsize=(17, 6), layout="constrained", width_ratios=[1, 1.45])
    ax.scatter(clock, there, s=15 + 200 * play, color=REALLY, alpha=0.55, linewidth=0, label="where he really is")
    ax.scatter(clock[after], sees[after], s=15 + 200 * seen[after], color=SEES, alpha=0.8, linewidth=0,
               label=f"what a camera sees that shows {width} m of the pitch")
    for values, weight, part, color in ((there, play, before, REALLY), (there, play, after, REALLY),
                                        (sees, seen, after, SEES)):
        level, = average_of(values[part], weight[part])
        ax.plot([clock[part][0] - 0.5, clock[part][-1] + 0.5], [level, level], color=color, linewidth=3.5, zorder=3)
        ax.text(clock[part][-1] + 1 if part is after else 0.3, level + (0 if part is after else 1.2), f"{level:.1f} m",
                color=color, fontsize=15, fontweight="bold", va="center", zorder=4,
                bbox=dict(facecolor="white", alpha=0.75, linewidth=0, pad=1))
    ax.axvline(since, color="black", linewidth=1.6, linestyle=(0, (4, 3)))
    ax.set(xlim=(0, len(clock) + 7), ylim=(0, None), xlabel=f"minutes of the {'first' if period == 1 else 'second'} half",
           ylabel=f"goalkeeper of {clubs.get(team, team)}, from his goal line (m)")
    ax.text(since + 0.4, 0.985 * ax.get_ylim()[1], "somebody zooms in", va="top", fontsize=13.5)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2, frameon=False, fontsize=13)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    draw_moment(pitch, match, team, period, since, width)
    fig.suptitle("The goalkeeper has not changed anything. Only the picture is another one", fontsize=17)
    return fig


def draw_moment(ax, match, team, period, since, width):
    """A moment after the zoom in which this goalkeeper is not in the picture."""
    middle, ball = looks_at(match, width), match[match["team"] == BALL].set_index("frame")
    late = (match["period"] == period) & (match["timestamp"] > 60 * since)
    keeper = match[late & (match["team"] == team) & match["is_goalkeeper"]].set_index("frame")["x"]
    beyond = (keeper - middle[keeper.index]).abs() - width / 2
    frame = beyond.index[beyond.between(5, 9) & ball.loc[beyond.index, "is_visible"]][0]
    draw_pitch(ax)
    for player in match[(match["frame"] == frame) & (match["team"] != BALL)].itertuples():
        ax.scatter(player.x, player.y, s=170, color=WHOSE[player.team], edgecolors="black", linewidths=1.2, zorder=5,
                   alpha=1 if abs(player.x - middle[frame]) <= width / 2 else 0.4,
                   marker="s" if player.is_goalkeeper else "o")
    ax.scatter(*ball.loc[frame, ["x", "y"]], s=60, color="white", edgecolors="black", zorder=6)
    for begin, end in ((-PITCH_LENGTH, middle[frame] - width / 2), (middle[frame] + width / 2, PITCH_LENGTH)):
        ax.axvspan(begin, end, color="black", alpha=0.5, linewidth=0, zorder=4)
    ax.set(xticks=[], yticks=[], xlabel="", ylabel="", xlim=(-PITCH_LENGTH / 2 - 4, PITCH_LENGTH / 2 + 4),
           ylim=(-HALF_WIDTH - 3, HALF_WIDTH + 3))
    ax.set_title(f"{width} m of the pitch in the picture. Squares: the goalkeepers. The {COLOR_NAMES[team]} one is\n"
                 "only in it while the ball is near his goal, and then he stands deep", loc="left", fontsize=13)


def draw_answers(table, shares):
    """Figure 3: one bar for everything that can go wrong."""
    fig, axes = plt.subplots(1, 2, figsize=(18, 6.6), layout="constrained")
    colors = {FOUND: "#1b7837", UNSURE: "#d9d9d9", MISSED: "#d62728"}
    texts = {"always": "From the first minute on ...", "later": "Everything is in view, but from some minute on ..."}
    order = {"always": ["everything is in view", *ALWAYS], "later": LATER}
    fresh = table[table["new"].notna()].groupby(["when", "case"])["new"].agg([lambda new: (new > 0).sum(), "size"])
    for ax, (when, cases) in zip(axes, order.items()):
        for row, case in enumerate(cases):
            left = 0
            for kind, color in colors.items():
                share = 100 * shares.loc[(when, case), kind]
                ax.barh(-row, share, left=left, color=color, edgecolor="white", linewidth=1.5, height=0.72)
                if share >= 4:
                    ax.text(left + share / 2, -row, f"{share:.0f}", ha="center", va="center", fontsize=12.5,
                            color="black" if kind == UNSURE else "white")
                left += share
            if (when, case) in fresh.index:
                new, lists = fresh.loc[(when, case)]
                ax.text(102, -row, f"{new} of {lists}", va="center", fontsize=12.5)
        ax.text(102, 0.55, "lists with\nsomething new", va="bottom", fontsize=12)
        ax.set(xlim=(0, 100), ylim=(-len(ALWAYS) - 0.5, 1.4), yticks=[-row for row in range(len(cases))],
               yticklabels=cases, xlabel=f"one team drops back by {DROP} m: % of the matches")
        ax.tick_params(axis="y", labelsize=13, length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_title(texts[when], loc="left", fontsize=14)
    fig.legend(handles=[Patch(color=color, label=kind) for kind, color in colors.items()], loc="outside lower center",
               ncols=3, frameon=False, fontsize=13)
    fig.suptitle("Does the system know when it cannot see? Data was taken away from "
                 f"{table['match'].nunique()} real matches", fontsize=17)
    return fig


if __name__ == "__main__":
    names, times = what_to_do(sys.argv[1:])
    if not sys.argv[1:]:
        names = [EXAMPLE] if is_here(EXAMPLE) else names[:1]
    answers = []
    for name in names:
        print(f"{name}: measuring both teams, again and again...", flush=True)
        _, match, events, clubs, _ = load(name)
        if times:
            answers.append(take_away(name, match, events, times, np.random.default_rng(SEED)))
        else:
            save(draw_what_is_left(match, events, clubs),
                 f"day37_what_is_left{'' if name == EXAMPLE else '_' + name}.png")
    if not sys.argv[1:] and is_here(ZOOM[0]):
        _, match, _, clubs, _ = load(ZOOM[0])
        save(draw_zoom(match, clubs, *ZOOM[1:]), "day37_zoom.png")
    if times:
        answers = pd.concat(answers, ignore_index=True)
        save(draw_answers(answers, print_answers(answers)), "day37_no_decision.png")
    show()
