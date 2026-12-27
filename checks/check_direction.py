"""Day 7 check: direction normalization on real data.

Average position of every player in each half, before and after
normalize_direction() in the home team's view (home attacks to the right).
Phases are still mixed (no possession data yet), so this checks the
direction; it is not a tactical profile.
"""
import matplotlib.pyplot as plt
import pandas as pd

from prometheus.display import number
from prometheus.drawing import COLORS, draw_pitch, save, show
from prometheus.metrica_adapter import AWAY_PATH, HOME_PATH, load_match
from prometheus.pitch import HALF_LENGTH, HALF_WIDTH
from prometheus.schema import BALL, TEAMS, attack_direction, normalize_direction
from prometheus.shape import outfield_rows


def average_positions(match):
    """Mean x and y of every player in every period (ball excluded), and whether he is a goalkeeper.

    Returns a DataFrame indexed by (period, team, player_id).
    """
    players = match[match["team"] != BALL].groupby(["period", "team", "player_id"], observed=True)
    return players[["x", "y"]].mean().join(players["is_goalkeeper"].first())


def draw_average_positions(ax, avg, period, home_direction, title):
    """Pitch with both teams' average positions in one period and an arrow for the home attack."""
    draw_pitch(ax)
    # Home numbers above right of the dot, away numbers below right:
    # two direct opponents often have almost the same average position.
    for team, label_dy in (("home", 1.2), ("away", -2.6)):
        for player in avg.loc[(period, team)].itertuples():  # rows = players of that team
            ax.scatter(player.x, player.y, s=150, color=COLORS[team], marker="s" if player.is_goalkeeper else "o",
                       edgecolors="black", zorder=3)
            ax.text(player.x + 1.2, player.y + label_dy, number(player.Index), color="white", fontsize=8, zorder=4)

    # Red arrow above the top touchline: the way the home team attacks.
    y = HALF_WIDTH + 2
    ax.annotate("", xy=(12 * home_direction, y), xytext=(-12 * home_direction, y),
                arrowprops=dict(arrowstyle="->", color=COLORS["home"], lw=2.5))
    side = "right" if home_direction == 1 else "left"
    ax.set_title(f"{title} - home attacks to the {side}")


if __name__ == "__main__":
    match = load_match(HOME_PATH, AWAY_PATH)

    # 1) Raw data: which way does each team attack in each period?
    home_dir = attack_direction(match, "home")
    print(f"Raw data   (+1 = right, -1 = left) -> home {home_dir} | away {attack_direction(match, 'away')}")

    # 2) Home team's view: home must attack to the right in both periods.
    home_view = normalize_direction(match, "home")
    print(f"Home view                          -> home {attack_direction(home_view, 'home')}"
          f" | away {attack_direction(home_view, 'away')}")

    # 3) Flanks must survive. With a rotation a player's average y keeps its
    #    sign from half to half; in the raw data it flips (a mirror of x alone
    #    would leave y as it is, so it would flip too).
    raw_avg = average_positions(match)
    view_avg = average_positions(home_view)
    raw_y, view_y = (avg.loc[~avg["is_goalkeeper"], "y"] for avg in (raw_avg, view_avg))
    flanks = pd.DataFrame({
        "raw_y_p1": raw_y.loc[(1, "home")],
        "raw_y_p2": raw_y.loc[(2, "home")],
        "view_y_p1": view_y.loc[(1, "home")],
        "view_y_p2": view_y.loc[(2, "home")],
    }).dropna()  # outfield players who played in both halves
    flanks = flanks.sort_values("view_y_p1", ascending=False)
    print("\nHome outfield players, average y (m) per half (top = left flank, y > 0):")
    print(flanks.round(1).to_string())
    print(f"Correlation of y between halves -> raw: {flanks['raw_y_p1'].corr(flanks['raw_y_p2']):.2f}"
          f" | home view: {flanks['view_y_p1'].corr(flanks['view_y_p2']):.2f}")

    # 4) Each team in its own view (own goal on the left, at x = -52.5):
    #    last defender's distance to his own goal line, average per half.
    print("\nLast defender's distance to own goal line (m), average per half:")
    for team in TEAMS:
        outfield = outfield_rows(normalize_direction(match, team), team)
        deepest_x = outfield.groupby(["period", "frame"])["x"].min()  # last defender, every frame
        depth = (deepest_x + HALF_LENGTH).groupby(level="period").mean()
        print(f"  {team}: period 1 {depth[1]:.1f} -> period 2 {depth[2]:.1f}")

    # 5) The picture: raw data on top, home view below.
    fig, axes = plt.subplots(2, 2, figsize=(18, 13), layout="constrained")
    for col, period in enumerate((1, 2)):
        draw_average_positions(axes[0, col], raw_avg, period, home_dir[period],
                               f"Raw data - period {period}")
        draw_average_positions(axes[1, col], view_avg, period, 1,
                               f"Home view (normalized) - period {period}")
    fig.suptitle("Average positions per half (phases mixed) - home red, away blue, "
                 "goalkeepers are squares", fontsize=14)

    print()
    save(fig, "day7_direction_check.png", dpi=120)
    show()
