"""Day 36: how small a change does the system find, with all its rules together?

    python checks/plot_how_small.py            what if a back line had crept back? In the match Düsseldorf - Kaiserslautern
    python checks/plot_how_small.py J03WOY     the same in another match (matches.py)

Into a real match goes a change that was never there, so that everybody knows the true answer: from the 60th minute on the
back four of a team drops back little by little, by 0.3 m per minute. Nobody on the bench would see that.

Figure 1 (day36_creeping_back.png): the team at the end of that match, as it was and with this change, and what the system
sees of it minute by minute.

    python checks/plot_how_small.py 8

also puts changes of every size into every match that is in data/raw, 8 times each. Once into the real match as it is,
with everything else that happens in it, and once into a shuffled one (shuffle.py), in which nothing else can have
changed. They stay until the end of the match. Then it asks the one list of all changes (change_list.py):

  - is the change in the list? It has to be the right team, or both when nobody can tell, the right metric in the right
    direction, or the right player and the way he goes, and at most 5 minutes off
  - since when would a live match have known it, and how large does the list say it is?
  - is it told once? Not twice, not once more after half-time, and not of the other team as well?

Figure 2 (day36_how_small.png): the answers, from changes that nobody can see to those that nobody can miss. With 8 this
takes about a quarter of an hour for every match.
"""
import sys
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from plot_lasting import in_another_way, measure, what_to_do
from plot_list import the_list
from plot_slow import closer, draw_change

from prometheus.change_list import grows
from prometheus.changes import BETWEEN
from prometheus.display import NAMES, in_words
from prometheus.drawing import draw_places, save, show
from prometheus.lasting import PHASES
from prometheus.match_context import context_events
from prometheus.matches import is_here, load
from prometheus.normal_profile import METRICS
from prometheus.phases import play_state
from prometheus.places import FROM_CENTRE
from prometheus.possession import team_in_possession
from prometheus.schema import OPPONENT, TEAMS, attack_direction
from prometheus.shuffle import shuffled

SEED = 36
WHOLE, FOUR, CLOSES, ONE = ("The whole team drops back", "The back four drops back", "The team closes up",
                            "One player goes somewhere else")
SIZES = {WHOLE: (1, 1.5, 2, 3, 4), FOUR: (1, 2, 3, 4, 5), CLOSES: (5, 10, 15, 20, 25), ONE: (4, 6, 8, 10, 12, 15)}
SLOW = (0.1, 0.2, 0.3)    # meters per minute: so fast the back four or the whole team creeps back ...
CREEPS = 15               # ... from this minute of the second half on. That is the 60th minute of the match
UNITS = {WHOLE: "m", FOUR: "m", CLOSES: "%", ONE: "m"}
RANKS = {WHOLE: range(1, 12), FOUR: range(1, 5)}  # who drops back, from the deepest outfield player to the highest one
FULL = 10                 # meters, for these slow changes: measured once with so much of it. What is less lies in between
BEGINS = (10, 30)         # minutes of a half: a sudden change comes somewhere in between
NEAR = 5                  # minutes: an entry that is farther from the true moment is another change
INSIDE = (48, 30)         # meters from the centre spot: no player is sent farther out than that on average
LARGE = {"depth", "stretch_index", "hull_area"}   # of these metrics a team that is longer or wider has more
SEEN = {WHOLE: {BETWEEN: True}, FOUR: {BETWEEN: True, "def_mid_gap": True} | dict.fromkeys(LARGE, True),
        CLOSES: {"width": False} | dict.fromkeys(LARGE - {"depth"}, False)}       # {what shows it: does it become larger?}
REAL, DEALT = "real matches", "shuffled matches"
COLORS = {REAL: "#d95f02", DEALT: "#08306b"}
SPEED = {0.1: "#9ecae1", 0.2: "#3f9bbf", 0.3: "#08306b"}
EXAMPLE = "J03WR9", "home", 0.3


# ---------------------------------------------------------------- a change that was never there

def played_like_this(match, direction, team, what, much, player=None):
    """The same match, but this team plays in another way all the time.

    much: meters, or for CLOSES %, or for ONE how far this player goes: (ahead, to the left)
    """
    if what == CLOSES:
        return closer(match, team, much / 100)
    if what == ONE:
        way = match["period"].map(direction[team]).where(match["player_id"] == player, 0)
        return match.assign(x=match["x"] + much[0] * way, y=match["y"] + much[1] * way)
    return in_another_way(match, team, direction[team], dict.fromkeys(RANKS[what], -much))


def measured(match, owner, state, usual, team):
    """Both teams of a changed match, like `usual`. The ball stays where it was, so the way to it does not count."""
    series = measure(match, owner, state)
    for phase in PHASES:
        series[team, phase][0]["ball_distance"] = usual[team, phase][0]["ball_distance"]
    return series


def from_then_on(usual, changed, period, share):
    """The match as it was, until a team changes in this half. Then it plays like that until the end of the match.

    share: how much of the change is there after so many minutes of this half, 0 to 1. In between everything is a mixture
    of both: when a team drops half as far, every metric has moved half as much. That is not quite true for the hull area
    and the stretch index, but whoever moves the players and measures again gets the same to 4% of the change
    """
    result = {}
    for key, one in usual.items():
        result[key] = []
        for old, new, columns in zip(one, changed[key], (METRICS, FROM_CENTRE)):
            minute = (old["timestamp"] / 60).where(old["period"] == period, np.where(old["period"] > period, np.inf, 0))
            way = (new[columns] - old[columns]).mul(share(minute.to_numpy()), axis=0)
            result[key].append(old.assign(**(old[columns] + way)))
    return result


def so_far(minute, speed, length):
    """How much of FULL is there when a team creeps back by `speed` m per minute, until the end of the half"""
    return speed * np.clip(np.minimum(minute, length) - CREEPS, 0, None) / FULL


def deal(series, seeds):
    """The series in another order (shuffle.py). The same seeds give the same order again."""
    return {key: shuffled(*one, np.random.default_rng(seed)) for (key, one), seed in zip(series.items(), seeds)}


def somewhere(rows, meters, rng):
    """A player who is there nearly all the time, and a way of `meters` for him: (name, ahead, to the left).

    rows: from looks(), of the half in which he goes
    """
    looks = rows["player_id"].value_counts()
    player = rng.choice(sorted(looks.index[looks > 0.9 * looks.max()]))
    place = rows.loc[rows["player_id"] == player, ["x", "y"]].mean().to_numpy()
    while True:
        angle = rng.uniform(0, 2 * np.pi)
        way = np.array([np.cos(angle), np.sin(angle)])
        if (np.abs(place + meters * way) < INSIDE).all():
            return player, way


def proofs(entry, what, team, much, player=None):
    """What an entry of the list says that is right: his moves, or changes of metrics, or a count (only when nothing else is).

    The arguments are those of answer()
    """
    if what == ONE:
        return [one for one in entry.moves if (entry.team, one["player_id"]) == (team, player) and np.dot(
            much, [one[f"now_{side}"] - one[f"was_{side}"] for side in FROM_CENTRE]) > 0]
    if entry.team not in (team, "both"):
        return []
    return [one for one in entry.metrics if SEEN[what].get(one["metric"]) == grows(one)] or [
        one for one in entry.counted if not entry.metrics
        and any(SEEN[what].get(metric) == larger for metric, larger in one["about"].items())]


def answer(entries, what, team, period, begin, much, player=None, end=None):
    """What the list says about a change that was put into the match, as a row of numbers. NaN: it is not in the list.

    begin, end: from when to when it changes, in minutes. No end: suddenly

      found, twice    is it in the list, and with more than one entry?
      once more       it was in the first half, and the list says the same about the second one
      other team      the opponents are said to have changed at that time, because of the gap between both teams
      known, off      how many minutes after the true moment a live match knows it, and how far off the list is
      high, slow      is the list sure? Does it say "little by little"?
      size            how large the list says it is, 1 = as large as it really is
    """
    def near(entry):
        return entry.period == period and begin - NEAR <= entry.minute <= (end or begin) + NEAR

    right = [entry for entry in entries if proofs(entry, what, team, much, player)]
    own = [entry for entry in right if near(entry)]
    row = {"found": bool(own), "twice": len(own) > 1,
           "once more": period == 1 and any(entry.period == 2 for entry in right),
           "other team": any(near(entry) and entry.team == OPPONENT[team] and BETWEEN in entry.seen_in
                             for entry in entries),
           "known": np.nan, "off": np.nan, "high": np.nan, "slow": np.nan, "size": np.nan}
    if own:
        entry = min(own, key=lambda entry: abs(entry.minute - begin))
        one = proofs(entry, what, team, much, player)[0]
        row |= {"known": entry.known - begin, "off": entry.minute - begin, "high": entry.confidence == "high",
                "slow": one.get("pace") == "little by little"}
        if what == ONE:
            row["size"] = one["meters"] / np.hypot(*much)
        elif one.get("metric") in ("width", BETWEEN, "def_mid_gap"):
            levels = [(one[f"was_{phase}"], one[f"now_{phase}"]) for phase in PHASES]
            row["size"] = np.nanmean([100 * (1 - now / was) if what == CLOSES else now - was
                                      for was, now in levels]) / much
    return {name: float(value) for name, value in row.items()}


def put_in(name, match, owner, state, usual, context, times, rng):
    """Changes of every kind and size, so many of each: a table of answer(), one row for each."""
    direction, rows = {team: attack_direction(match, team) for team in TEAMS}, []
    length = usual["home", "with"][0].groupby("period")["timestamp"].max()[2] / 60
    changed = {(team, what, much): measured(played_like_this(match, direction, team, what, much), owner, state, usual, team)
               for team in TEAMS for what, much in [(what, max(SIZES[what])) for what in (WHOLE, FOUR, CLOSES)] + [
                   (what, FULL) for what in RANKS]}
    as_it_was = {REAL: the_list(usual, context)}

    def ask(where, other, seeds, what, team, period, begin, much, share, **more):
        one, two = (usual, other) if where == REAL else (deal(usual, seeds), deal(other, seeds))
        return answer(the_list(from_then_on(one, two, period, share), context), what, team, period, begin, much, **more)

    for turn in range(times):
        team, period, begin = TEAMS[turn % 2], 1 + turn // 2 % 2, int(rng.integers(BEGINS[0], BEGINS[1] + 1))
        seeds = rng.integers(2 ** 32, size=len(usual))
        rows_of_half = usual[team, "without"][1].query("period == @period")
        player, way = somewhere(rows_of_half, max(SIZES[ONE]), rng)
        as_it_was[DEALT] = the_list(deal(usual, seeds), context)
        for what, sizes in SIZES.items():
            if what == ONE and rows_of_half["timestamp"].max() < 60 * BEGINS[1]:
                continue  # after a red card there are no ten places any more, and nobody looks for the nine
            who = {"player": player} if what == ONE else {}
            about = {"match": name, "turn": turn, "team": team, "period": period, "begin": begin, "what": what}
            for where, entries in as_it_was.items():  # nothing at all: what does the list say there anyway?
                rows.append(about | {"where": where, "size put in": 0} | answer(
                    entries, what, team, period, begin, way if what == ONE else 1, **who))
            for size in sizes:
                much, share = (size * way, 1) if what == ONE else (size, size / max(sizes))
                other = changed[team, what, max(sizes)] if what != ONE else measured(
                    played_like_this(match, direction, team, what, much, player), owner, state, usual, team)
                for where in (REAL, DEALT):
                    rows.append(about | {"where": where, "size put in": size} | ask(
                        where, other, seeds, what, team, period, begin, much,
                        lambda minute: share * (minute > begin), **who))
        for what in RANKS:
            for speed in SLOW:
                for where in (REAL, DEALT) if turn < 2 else (DEALT,):  # in the real match it is always the same
                    rows.append({"match": name, "turn": turn, "team": team, "period": 2, "begin": CREEPS, "what": what,
                                 "where": where, "speed": speed} | ask(
                        where, changed[team, what, FULL], seeds, what, team, 2, CREEPS, 1,
                        lambda minute: so_far(minute, speed, length), end=length))
    return pd.DataFrame(rows)


def nine_of_ten(table, share=0.9):
    """The size that is found in 9 of 10 matches, from the line through the shares of all sizes. NaN: none of them is."""
    shares = table[table["size put in"] > 0].groupby("size put in")["found"].mean()
    shares = pd.concat([pd.Series({0.0: 0.0}), shares]).cummax()       # a larger change is not harder to find
    if shares.iloc[-1] < share:
        return np.nan
    after = np.argmax(shares.to_numpy() >= share)
    (a, b), (low, high) = shares.index[[after - 1, after]], shares.iloc[[after - 1, after]]
    return a + (b - a) * (share - low) / (high - low)


def print_answers(table):
    """What is found of every kind and size, and what the list says about it."""
    sudden, slow = table[table["speed"].isna()], table[table["speed"].notna()]
    for what, rows in sudden.groupby("what", sort=False):
        print(f"\n{what} at once. In the list (%), {(rows['size put in'] == max(SIZES[what])).sum() // 2} times for every "
              "size and every kind of match:")
        found = rows.pivot_table(index="where", columns="size put in", values="found", aggfunc="mean")
        print((100 * found).round().to_string(na_rep="", float_format="{:.0f}".format))
        print("  found in half of them and in 9 of 10: " + ", ".join(
            f"{where} {nine_of_ten(part, 0.5):.1f} and {nine_of_ten(part):.1f}" for where, part in
            [*rows.groupby("where"), ("both", rows)]) + f" {UNITS[what]}")
    there = sudden[(sudden["found"] == 1) & (sudden["size put in"] > 0)]
    off, known = there["off"].abs(), there["known"]
    print(f"\nWhat the list says about the {len(there)} sudden changes that it has found: with high confidence in "
          f"{there['high'].mean():.0%}. The moment is {off.median():.1f} min off in half of them, and "
          f"{off.quantile(0.9):.1f} in 9 of 10. The size is {there['size'].quantile(0.1):.2f} to "
          f"{there['size'].quantile(0.9):.2f} of the true one in 8 of 10")
    print(f"Known after {known.quantile(0.25):.0f}, {known.median():.0f} and {known.quantile(0.75):.0f} minutes "
          "(a quarter, half, three quarters of them)")
    # Some of that is in the list anyway: the changes that these teams have really made, and false ones.
    anyway = there.merge(sudden[sudden["size put in"] == 0], how="left", on=["match", "turn", "where", "what"],
                         suffixes=("", " anyway"))
    for column, reason in (("twice", "found"), ("once more", "once more"), ("other team", "other team")):
        there = there.assign(**{column: there[column].where((anyway[f"{reason} anyway"] == 0).to_numpy(), 0)})
    for where, rows in there.groupby("where"):
        print(f"In {where} it is told twice in {rows['twice'].mean():.1%}, also of the other team in "
              f"{rows['other team'].mean():.1%}, and when it was in the first half, once more in the second one in "
              f"{rows.loc[rows['period'] == 1, 'once more'].mean():.1%}")
    print("\nLittle by little from the 60th minute on. In the list at the end (%), and known after so many minutes:")
    for (what, speed), rows in slow.groupby(["what", "speed"]):
        known = rows["known"].dropna()
        print(f"  {what}, {speed} m per minute: " + ", ".join(
            f"{where} {part['found'].mean():.0%} of {len(part)}" for where, part in rows.groupby("where"))
            + (f"; {known.median():.0f} minutes, that is {speed * known.median():.1f} m" if len(known) else "")
            + f"; \"little by little\" {rows['slow'].mean():.0%}")


# ---------------------------------------------------------------- the figures

def draw_shares(ax, rows, what):
    """How many changes of every size are in the list: in the real matches, and in shuffled ones."""
    for where, color in COLORS.items():
        shares = 100 * rows[rows["where"] == where].groupby("size put in")["found"].mean()
        ax.plot(shares.index, shares, "o-", color=color, linewidth=2.8, markersize=8, clip_on=False, zorder=3, label=where)
    size, largest = nine_of_ten(rows[rows["where"] == REAL]), max(SIZES[what])
    if size == size:
        ax.plot([size, size, 0], [0, 90, 90], color=COLORS[REAL], linewidth=1.6, linestyle=(0, (4, 3)), zorder=2)
        right = size < 0.6 * largest
        ax.text(size + (0.02 if right else -0.02) * largest, 5, f"9 of 10: {size:.0f}%" if what == CLOSES else
                f"9 of 10: {size:.1f} m", ha="left" if right else "right", va="bottom", fontsize=13.5, fontweight="bold",
                color=COLORS[REAL], zorder=4, bbox=dict(facecolor="white", alpha=0.8, linewidth=0, pad=1))
    ax.set(xlim=(0, largest), ylim=(0, 100), xlabel="so much narrower (%)" if what == CLOSES else "so far (m)")
    ax.set_title(what, loc="left", fontsize=14)


def draw_creeps(ax, rows, what):
    """How soon a change is known that comes little by little."""
    minutes = np.arange(0, 36)
    for speed, color in SPEED.items():
        for where, style in ((DEALT, "-"), (REAL, (0, (1.2, 0.8)))):
            known = rows.loc[(rows["speed"] == speed) & (rows["where"] == where), "known"]
            ax.step(minutes, [100 * np.mean(known <= minute) for minute in minutes], where="post", color=color,
                    linewidth=3, linestyle=style, clip_on=False, zorder=3,
                    label=f"{speed} m per minute" if where == DEALT else None)
    ax.set(xlim=(0, 35), ylim=(0, 100), xticks=range(0, 36, 5), xlabel="minutes since the 60th minute")
    ax.set_title(f"{what.replace('drops', 'creeps')}, from the 60th minute on", loc="left", fontsize=14)


def draw_how_small(table):
    """Figure 2."""
    fig, axes = plt.subplot_mosaic([[WHOLE, WHOLE, FOUR, FOUR, CLOSES, CLOSES, ONE, ONE],
                                    [f"{WHOLE} slowly"] * 4 + [f"{FOUR} slowly"] * 4], figsize=(18, 10.4),
                                   layout="constrained")
    sudden, slow = table[table["speed"].isna()], table[table["speed"].notna()]
    for what in SIZES:
        draw_shares(axes[what], sudden[sudden["what"] == what], what)
    for what in RANKS:
        draw_creeps(axes[f"{what} slowly"], slow[slow["what"] == what], what)
    for ax in axes.values():
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[WHOLE].set_ylabel("in the list of all changes (% of the matches)")
    axes[f"{WHOLE} slowly"].set_ylabel("a live match knows it (%)")
    axes[ONE].legend(loc="upper left", bbox_to_anchor=(0, 0.87), fontsize=12)
    handles, _ = axes[f"{WHOLE} slowly"].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color="gray", linewidth=3, linestyle=(0, (1.2, 0.8)), label="dotted: real matches"))
    axes[f"{WHOLE} slowly"].legend(handles=handles, loc="upper left", fontsize=12)
    times = (sudden["size put in"][sudden["what"] == WHOLE] == max(SIZES[WHOLE])).sum() // 2
    fig.suptitle("How small a change does the system find? A change that was never there was put into "
                 f"{table['match'].nunique()} matches, {times} times for every size", fontsize=17)
    return fig


def last_minutes(rows, much, minutes=10):
    """Where the players of a team stand in the last minutes of the match, as it was and with a change: two tables x, y.

    much: so many meters the four deepest players of every moment are farther back, after so many minutes of the half
    """
    late = rows[rows["period"] == 2]
    late = late[late["timestamp"] > late["timestamp"].max() - 60 * minutes]
    there = late["player_id"].value_counts()
    late = late[late["player_id"].isin(there.index[:10])]
    back = late.groupby("frame")["x"].rank(method="first") <= 4
    moved = late.assign(x=late["x"] - (much(late["timestamp"] / 60)).where(back, 0), back=back)
    return late.groupby("player_id")[["x", "y"]].mean(), moved.groupby("player_id")[["x", "y", "back"]].mean()


def draw_creeping_back(usual, series, entries, team, speed, context, clubs):
    """Figure 1: a back line that was made to creep back, on the pitch and minute by minute.

    usual, series: from measure(), as it was and with the change; entries: what the list says about it
    """
    fig, (pitch, ax) = plt.subplots(1, 2, figsize=(16, 6.4), layout="constrained", width_ratios=[1.05, 1.35])
    was, now = last_minutes(usual[team, "without"][1], lambda minute: speed * (minute - CREEPS).clip(lower=0))
    moved = list(now.index[now["back"] > 0.5])
    draw_places(pitch, now, team, moved, [(was.loc[player], tuple(now.loc[player, ["x", "y"]])) for player in moved])
    pitch.set_xlim(min(-41, now["x"].min() - 3), max(21, now["x"].max() + 3))
    pitch.set_title(f"{clubs.get(team, team)} without the ball, the last ten minutes\nWith the change; the arrows begin "
                    "where they really stood", loc="left", fontsize=13)
    fig.suptitle(f"What if a back line had crept back by {speed} m per minute since the 60th minute?", fontsize=16)
    if not entries:
        ax.set_title("What the list says: nothing", loc="left", fontsize=13)
        ax.axis("off")
        return fig
    one = next((one for one in entries[0].metrics if one["team"] == team), entries[0].metrics[0])
    change = SimpleNamespace(**one)
    draw_change(ax, change, {phase: series[change.team, phase][0] for phase in PHASES}, context,
                clubs.get(change.team, change.team))
    for minute, text, side in ((CREEPS, "from here on it\ncreeps back", "right"),
                               (entries[0].known, "a live match\nknows it", "left")):
        ax.axvline(minute, color="black", linewidth=1.8, linestyle=(0, (4, 3)), zorder=2)
        ax.annotate(text, (minute, ax.get_ylim()[1]), xytext=(-5 if side == "right" else 5, -34),
                    textcoords="offset points", ha=side, va="top", fontsize=12.5,
                    bbox=dict(facecolor="white", alpha=0.8, linewidth=0, pad=1))
    ax.set_title(f"What the list says: {NAMES[change.metric]}, {in_words(change.metric, change.was_without)} → "
                 f"{in_words(change.metric, change.now_without)} without the ball,\n"
                 + (f"{change.pace} from about {change.begin}:00 to {change.end}:00" if change.pace == "little by little"
                    else change.pace or "suddenly or little by little"), loc="left", fontsize=13)
    ax.legend(loc="lower right", fontsize=11)
    return fig


def creeping(match, owner, state, usual, team, speed):
    """What if the back four of this team had crept back since the 60th minute? series, like usual"""
    much = played_like_this(match, {team: attack_direction(match, team)}, team, FOUR, FULL)
    length = usual[team, "with"][0].groupby("period")["timestamp"].max()[2] / 60
    return from_then_on(usual, measured(much, owner, state, usual, team), 2, lambda minute: so_far(minute, speed, length))


if __name__ == "__main__":
    names, times = what_to_do(sys.argv[1:])
    team, speed = EXAMPLE[1:]
    if not sys.argv[1:]:
        names = [EXAMPLE[0]] if is_here(EXAMPLE[0]) else names[:1]
    tables = []
    for name in names:
        print(f"{name}: measuring both teams...", flush=True)
        _, match, events, clubs, _ = load(name)
        owner, state = team_in_possession(match), play_state(match)
        usual, context = measure(match, owner, state), context_events(match, events, state)
        if times:
            tables.append(put_in(name, match, owner, state, usual, context, times, np.random.default_rng(SEED)))
            continue
        series = creeping(match, owner, state, usual, team, speed)
        entries = [entry for entry in the_list(series, context) if entry.period == 2 and entry.minute > CREEPS - NEAR
                   and entry.team in (team, "both") and entry.kind in ("team", "both") and entry.metrics]
        for entry in entries:
            print(f"  {entry.team}, known at {entry.known:.0f}:00 of the second half: " + ", ".join(
                f"{NAMES[one['metric']]} {one['pace'] or 'suddenly or little by little'}" for one in entry.metrics))
        save(draw_creeping_back(usual, series, entries, team, speed, context, clubs),
             f"day36_creeping_back{'' if name == EXAMPLE[0] else '_' + name}.png")
    if times:
        answers = pd.concat(tables, ignore_index=True)
        print_answers(answers)
        save(draw_how_small(answers), "day36_how_small.png")
    show()
