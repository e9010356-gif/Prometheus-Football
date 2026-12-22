"""Day 12: the goalkeeper and his last defender over the whole match.

Both teams, each in its own view (distances from the team's own goal line).
Solid lines are 1-minute moving averages, dashed lines the average of the
half. Phases are still mixed (Day 17) and dead balls are still in, so this
is a first look.
"""
import os

import matplotlib.pyplot as plt

from prometheus.display import AWAY_COLOR, FIG_DIR, HOME_COLOR, mmss
from prometheus.goalkeeper import goalkeeper_series
from prometheus.metrica_adapter import AWAY_GK, AWAY_PATH, FPS, HOME_GK, HOME_PATH, load_match
from prometheus.pitch import GOAL_AREA_DEPTH, PENALTY_AREA_DEPTH
from prometheus.schema import normalize_direction

WINDOW = 60 * FPS  # 1 minute
PANELS = [  # (column, axis label)
    ("gk_depth", "Goalkeeper (m)\nfrom own goal line"),
    ("last_defender_depth", "Last defender (m)\nfrom own goal line"),
    ("gk_gap", "Goalkeeper to\nlast defender (m)"),
]


if __name__ == "__main__":
    print("Loading the match and computing goalkeeper metrics for both teams...", flush=True)
    match = load_match(HOME_PATH, AWAY_PATH)
    keepers = {}
    for team, gk in (("home", HOME_GK), ("away", AWAY_GK)):
        keepers[team] = goalkeeper_series(normalize_direction(match, gk), team, gk)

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

    fig, axes = plt.subplots(len(PANELS), 2, figsize=(16, 10), sharex="col", sharey="row",
                             layout="constrained")
    for col_i, period in enumerate((1, 2)):
        halves = {team: keeper[keeper["period"] == period] for team, keeper in keepers.items()}
        for row_i, (metric, label) in enumerate(PANELS):
            ax = axes[row_i, col_i]
            for team, color in (("home", HOME_COLOR), ("away", AWAY_COLOR)):
                half = halves[team]
                smooth = half[metric].rolling(WINDOW, center=True, min_periods=WINDOW // 2).mean()
                minutes = half["timestamp"] / 60
                ax.plot(minutes.iloc[::FPS], smooth.iloc[::FPS], color=color, linewidth=1.4,
                        label=f"{team}, 1-minute moving average")
                ax.axhline(half[metric].mean(), color=color, linestyle="--", linewidth=1,
                           label=f"{team}, average of the half")
            if metric == "gk_depth":
                for dist, name in ((GOAL_AREA_DEPTH, "goal area"), (PENALTY_AREA_DEPTH, "penalty area")):
                    ax.axhline(dist, color="gray", linestyle=":", linewidth=1)
                    # x in axes units (0.99 = right edge), y in meters
                    ax.text(0.99, dist, name, transform=ax.get_yaxis_transform(), ha="right",
                            va="bottom", fontsize=8, color="gray",
                            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))
            if metric == "gk_gap":
                ax.axhline(0, color="gray", linewidth=0.8)  # below 0: goalkeeper in front of him
            ax.set_title(f"half average: home {halves['home'][metric].mean():.1f}, "
                         f"away {halves['away'][metric].mean():.1f}", loc="left", fontsize=9)
            ax.grid(alpha=0.3)
            if col_i == 0:
                ax.set_ylabel(label)
        axes[0, col_i].set_title(f"Period {period}", fontsize=13)
        axes[-1, col_i].set_xlabel("Period clock (min)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4)
    fig.suptitle("Goalkeeper and last defender, each team in its own view (distance from own goal line)\n"
                 "home red, away blue - phases mixed, dead balls included", fontsize=13)
    os.makedirs(FIG_DIR, exist_ok=True)
    out_path = os.path.join(FIG_DIR, "day12_goalkeeper.png")
    fig.savefig(out_path, dpi=110)
    print("\nSaved:", out_path)
    plt.show()
