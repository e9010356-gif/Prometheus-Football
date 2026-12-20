"""Day 10: team position and compactness over the whole match.

Both teams, each in its own view (own goal on the left, attacking to the
right), so a number means the same thing for both teams: centroid_x > 0 =
the team's centre is in the opponent's half. Solid lines are 1-minute
moving averages, dashed lines the average of the half. Phases are still
mixed (Day 17) and dead-ball moments are still in (corners, goal kicks,
celebrations), so this is a first look, not a profile.
"""
import os

import matplotlib.pyplot as plt

from metrica_adapter import AWAY_GK, AWAY_PATH, FPS, HOME_GK, HOME_PATH, load_match
from plot_two_halves import AWAY_COLOR, HOME_COLOR
from schema import normalize_direction
from shape import shape_series

WINDOW = 60 * FPS  # 1 minute = 1500 rows (Metrica has every frame; Day 13: windows done properly)
FIG_DIR = "figures"
PANELS = [  # (column, axis label)
    ("centroid_x", "Block height (m)\n+ = opponent half"),
    ("centroid_y", "Flank (m)\n+ = left, - = right"),
    ("stretch_index", "Stretch index (m)\nsmall = compact"),
    ("hull_area", "Hull area (m²)"),
]


def mmss(seconds):
    """Seconds -> 'mm:ss' (same as in main.py)."""
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"


if __name__ == "__main__":
    match = load_match(HOME_PATH, AWAY_PATH)
    shapes = {}
    for team, gk in (("home", HOME_GK), ("away", AWAY_GK)):
        shapes[team] = shape_series(normalize_direction(match, gk), team, gk)

    # Where are the extreme values? Each one is a moment to look up in the match.
    for team, shape in shapes.items():
        print(f"\n{team}: smallest and largest values (period, period clock)")
        for col in ("hull_area", "stretch_index", "centroid_x"):
            for name, frame in (("min", shape[col].idxmin()), ("max", shape[col].idxmax())):
                row = shape.loc[frame]
                print(f"  {col:<13} {name}: {row[col]:8.2f}  period {int(row['period'])}, "
                      f"{mmss(row['timestamp'])} (frame {frame})")

    fig, axes = plt.subplots(len(PANELS), 2, figsize=(16, 13), sharex="col", sharey="row",
                             layout="constrained")
    for col_i, period in enumerate((1, 2)):
        halves = {team: shape[shape["period"] == period] for team, shape in shapes.items()}
        for row_i, (metric, label) in enumerate(PANELS):
            ax = axes[row_i, col_i]
            for team, color in (("home", HOME_COLOR), ("away", AWAY_COLOR)):
                half = halves[team]
                smooth = half[metric].rolling(WINDOW, center=True, min_periods=WINDOW // 2).mean()
                minutes = half["timestamp"] / 60
                # One point per second is enough for the picture (and 25x lighter).
                ax.plot(minutes.iloc[::FPS], smooth.iloc[::FPS], color=color, linewidth=1.4,
                        label=f"{team}, 1-minute moving average")
                ax.axhline(half[metric].mean(), color=color, linestyle="--", linewidth=1,
                           label=f"{team}, average of the half")
            if metric in ("centroid_x", "centroid_y"):
                ax.axhline(0, color="gray", linewidth=0.8)  # halfway line / middle of the pitch
            ax.set_title(f"half average: home {halves['home'][metric].mean():.1f}, "
                         f"away {halves['away'][metric].mean():.1f}", loc="left", fontsize=9)
            ax.grid(alpha=0.3)
            if col_i == 0:
                ax.set_ylabel(label)
        axes[0, col_i].set_title(f"Period {period}", fontsize=13)
        axes[-1, col_i].set_xlabel("Period clock (min)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4)
    fig.suptitle("Team position and compactness, each team in its own view (attacking to the right)\n"
                 "home red, away blue - phases mixed, dead balls included", fontsize=13)
    os.makedirs(FIG_DIR, exist_ok=True)
    out_path = os.path.join(FIG_DIR, "day10_compactness.png")
    fig.savefig(out_path, dpi=110)
    print("\nSaved:", out_path)
    plt.show()