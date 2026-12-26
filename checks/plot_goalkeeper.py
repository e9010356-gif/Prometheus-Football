"""Day 12: the goalkeeper and his last defender over the whole match.

Printed check, for both sample matches when the second one is in data/raw: the
data does not tell who the goalkeepers are, find_goalkeepers() looks who stands
behind all his teammates. How sure is that? (Day 21)

Both teams, each in its own view (distances from the team's own goal line).
Phases are still mixed (Day 17) and dead balls are still in, so this is a
first look.
"""
import matplotlib.pyplot as plt

from prometheus.display import mmss, number
from prometheus.drawing import draw_whole_match, save
from prometheus.goalkeeper import goalkeeper_series, time_at_the_back
from prometheus.metrica_adapter import AWAY_PATH, HOME_PATH, load_match
from prometheus.metrica_events import second_sample
from prometheus.pitch import GOAL_AREA_DEPTH, PENALTY_AREA_DEPTH
from prometheus.schema import TEAMS, normalize_direction

PANELS = [  # (column, axis label)
    ("gk_depth", "Goalkeeper (m)\nfrom own goal line"),
    ("last_defender_depth", "Last defender (m)\nfrom own goal line"),
    ("gk_gap", "Goalkeeper to\nlast defender (m)"),
]


def print_who_he_is(name, match):
    """The goalkeepers of a match, and how clear it is."""
    share = time_at_the_back(match)
    keepers, others = share[share > 0.5], share[share <= 0.5]
    names = dict.fromkeys(f"{team} {number(player)}" for team, _, player in keepers.index)
    print(f"  {name}: {', '.join(names)}: {keepers.min():.0%} to {keepers.max():.0%} of their time per half, "
          f"everybody else at most {others.max():.1%}")


if __name__ == "__main__":
    print("Loading the match and computing goalkeeper metrics for both teams...", flush=True)
    match = load_match(HOME_PATH, AWAY_PATH)
    keepers = {team: goalkeeper_series(normalize_direction(match, team), team) for team in TEAMS}

    print("\nWho is the goalkeeper? The player who is the deepest one of his team nearly all the time:")
    print_who_he_is("Sample_Game_1", match)
    second = second_sample()
    if second:
        print_who_he_is("Sample_Game_2", second[0])

    for team, keeper in keepers.items():
        # +1 = the goalkeeper always moves with his last defender, 0 = no relation.
        print(f"\n{team}, per half:")
        for period, half in keeper.groupby("period"):
            corr = half["gk_depth"].corr(half["last_defender_depth"])
            beyond = (half["gk_depth"] > PENALTY_AREA_DEPTH).mean()
            print(f"  period {period}: goalkeeper vs last defender correlation {corr:.2f} | "
                  f"goalkeeper beyond the penalty area line in {beyond:.0%} of frames")

        # Where are the extreme values? Each one is a moment to look up in the match.
        print(f"{team}: smallest and largest values (period, period clock)")
        for col in ("gk_depth", "last_defender_depth", "gk_gap"):
            for name, frame in (("min", keeper[col].idxmin()), ("max", keeper[col].idxmax())):
                row = keeper.loc[frame]
                print(f"  {col:<19} {name}: {row[col]:7.2f}  period {int(row['period'])}, "
                      f"{mmss(row['timestamp'])} (frame {frame}), last defender {row['last_defender']}")

    fig, axes = draw_whole_match(
        keepers, PANELS, "Goalkeeper and last defender, each team in its own view (distance from own goal line)\n"
                         "home red, away blue - phases mixed, dead balls included",
        zero=("gk_gap",))  # below 0: the goalkeeper stands in front of his last defender
    for ax in axes[0]:
        for dist, name in ((GOAL_AREA_DEPTH, "goal area"), (PENALTY_AREA_DEPTH, "penalty area")):
            ax.axhline(dist, color="gray", linestyle=":", linewidth=1)
            # x in axes units (0.99 = right edge), y in meters
            ax.text(0.99, dist, name, transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=8,
                    color="gray", bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))
    print()
    save(fig, "day12_goalkeeper.png")
    plt.show()
