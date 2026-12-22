"""Day 11: the back line and the gaps between the lines over the whole match.

Both teams, each in its own view (own goal on the left). Solid lines are
1-minute moving averages, dashed lines the average of the half. Phases are
still mixed (Day 17) and dead balls are still in, so this is a first look.
"""
import os

import matplotlib.pyplot as plt

from prometheus.display import AWAY_COLOR, FIG_DIR, HOME_COLOR
from prometheus.metrica_adapter import AWAY_GK, AWAY_PATH, FPS, HOME_GK, HOME_PATH, load_match
from prometheus.schema import normalize_direction
from prometheus.shape import shape_series

WINDOW = 60 * FPS  # 1 minute
PANELS = [  # (column, axis label)
    ("line_height", "Back line (m)\nfrom own goal line"),
    ("def_mid_gap", "Back line to\nmidfield (m)"),
    ("mid_att_gap", "Midfield to\nattack (m)"),
]


if __name__ == "__main__":
    print("Loading the match and computing shape metrics for both teams...", flush=True)
    match = load_match(HOME_PATH, AWAY_PATH)
    shapes = {}
    for team, gk in (("home", HOME_GK), ("away", AWAY_GK)):
        shapes[team] = shape_series(normalize_direction(match, gk), team, gk)

    # How do the lines move together? +1 = always together, 0 = no relation.
    for team, shape in shapes.items():
        print(f"{team}: back line vs block height {shape['line_height'].corr(shape['centroid_x']):.2f} | "
              f"back line vs gap to midfield {shape['line_height'].corr(shape['def_mid_gap']):.2f}")

    fig, axes = plt.subplots(len(PANELS), 2, figsize=(16, 10), sharex="col", sharey="row",
                             layout="constrained")
    for col_i, period in enumerate((1, 2)):
        halves = {team: shape[shape["period"] == period] for team, shape in shapes.items()}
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
            ax.set_title(f"half average: home {halves['home'][metric].mean():.1f}, "
                         f"away {halves['away'][metric].mean():.1f}", loc="left", fontsize=9)
            ax.grid(alpha=0.3)
            if col_i == 0:
                ax.set_ylabel(label)
        axes[0, col_i].set_title(f"Period {period}", fontsize=13)
        axes[-1, col_i].set_xlabel("Period clock (min)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4)
    fig.suptitle("Back line height and gaps between the lines, each team in its own view\n"
                 "home red, away blue - phases mixed, dead balls included", fontsize=13)
    os.makedirs(FIG_DIR, exist_ok=True)
    out_path = os.path.join(FIG_DIR, "day11_lines.png")
    fig.savefig(out_path, dpi=110)
    print("\nSaved:", out_path)
    plt.show()
