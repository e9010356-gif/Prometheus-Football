import matplotlib.pyplot as plt
from prometheus.display import AWAY_COLOR, HOME_COLOR
from prometheus.metrica_adapter import AWAY_GK, AWAY_PATH, HOME_PATH, filter_time, load_tracking
from metrics import GOALKEEPER, get_outfield_players, own_goal_x, last_defender_gap
from prometheus.pitch import draw_pitch, PENALTY_AREA_DEPTH
from plot_two_halves import draw_team

PERIOD = 1
START_S = 0
END_S = 60
HIGHLIGHT = "yellow"


def mark_gap(ax, row, last_defender, gap_m):
    """Ring the goalkeeper and the last defender, and draw the gap between them."""
    gk_x = row[GOALKEEPER + "_x"]
    gk_y = row[GOALKEEPER + "_y"]
    ld_x = row[last_defender + "_x"]
    ld_y = row[last_defender + "_y"]

    for x, y in ((gk_x, gk_y), (ld_x, ld_y)):
        ax.scatter(x, y, s=500, facecolors="none", edgecolors=HIGHLIGHT, linewidths=2, zorder=5)
        ax.axvline(x, color=HIGHLIGHT, linestyle="--", linewidth=1, zorder=1)

    arrow_y = -30  # near the bottom touchline, away from the players
    ax.annotate("", xy=(ld_x, arrow_y), xytext=(gk_x, arrow_y),
                arrowprops=dict(arrowstyle="<->", color=HIGHLIGHT, linewidth=2), zorder=5)
    ax.text((gk_x + ld_x) / 2, arrow_y + 1.5, f"{gap_m:.1f} m", color=HIGHLIGHT,
            ha="center", fontsize=12, fontweight="bold", zorder=6)


if __name__ == "__main__":
    home = load_tracking(HOME_PATH)
    away = load_tracking(AWAY_PATH)
    home_win = filter_time(home, PERIOD, START_S, END_S)
    away_win = filter_time(away, PERIOD, START_S, END_S)

    home_players = get_outfield_players(home, GOALKEEPER)
    away_players = get_outfield_players(away, AWAY_GK)
    goal_x = own_goal_x(home, GOALKEEPER, PERIOD)
    gap = last_defender_gap(home_win, GOALKEEPER, home_players, goal_x)
    t = home_win["Period Time [s]"]

    i_max = gap["gap"].idxmax()  # index label of the frame with the largest gap
    i_min = gap["gap"].idxmin()  # ... and the smallest gap
    print(f"Gap avg: {gap['gap'].mean():.2f} m")
    # +1 = goalkeeper and last defender move together, 0 = no relation.
    print(f"GK depth vs line depth correlation: {gap['gk_depth'].corr(gap['line_depth']):.2f}")
    for name, idx in (("Largest", i_max), ("Smallest", i_min)):
        print(f"{name} gap: {gap.loc[idx, 'gap']:.2f} m at {t[idx]:.2f} s "
              f"(frame {int(home_win.loc[idx, 'Frame'])}) | GK {gap.loc[idx, 'gk_depth']:.2f} m, "
              f"{gap.loc[idx, 'last_defender']} {gap.loc[idx, 'line_depth']:.2f} m from own goal line")

    fig, axes = plt.subplot_mosaic([["max", "min"], ["series", "series"]],
                                   figsize=(17, 11), layout="constrained")

    # Top row: the two extreme frames on the pitch (visual check of the metric).
    for key, idx, label in (("max", i_max, "Largest gap"), ("min", i_min, "Smallest gap")):
        ax = axes[key]
        row = home_win.loc[idx]
        away_row = away_win.loc[idx]  # same index label = same frame in both files
        draw_pitch(ax)
        draw_team(ax, row, home_players, GOALKEEPER, HOME_COLOR)
        draw_team(ax, away_row, away_players, AWAY_GK, AWAY_COLOR)
        ax.scatter(row["Ball_x"], row["Ball_y"], s=60, color="white", edgecolors="black", zorder=5)
        last = gap.loc[idx, "last_defender"]
        mark_gap(ax, row, last, gap.loc[idx, "gap"])
        ax.set_title(f"{label}: t = {t[idx]:.2f} s - goalkeeper 11 to last defender {last.replace('Player', '')}")

    # Bottom row: both depths over time; the shaded band is the gap.
    ax = axes["series"]
    ax.plot(t, gap["gk_depth"], color="goldenrod", label="Goalkeeper")
    ax.plot(t, gap["line_depth"], color="red", label="Last defender")
    ax.fill_between(t, gap["gk_depth"], gap["line_depth"], color="red", alpha=0.15, label="Gap")
    ax.axhline(PENALTY_AREA_DEPTH, color="gray", linestyle=":", label="Penalty area line (16.5 m)")
    for idx in (i_max, i_min):
        ax.axvline(t[idx], color="black", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Period time (s)")
    ax.set_ylabel("Distance from own goal line (m)")
    ax.set_title(f"Home team, period {PERIOD}, {START_S}-{END_S} s (phases mixed until Day 17)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)

    plt.savefig(f"figures/day6_gk_gap_p{PERIOD}.png", dpi=120)
    plt.show()
