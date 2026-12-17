import matplotlib.pyplot as plt
import pandas as pd
from metrica_adapter import load_tracking, filter_time
from metrics import get_outfield_players
from pitch import draw_pitch

HOME_PATH = "data/raw/Sample_Game_1_RawTrackingData_Home_Team.csv"
AWAY_PATH = "data/raw/Sample_Game_1_RawTrackingData_Away_Team.csv"
HOME_GK = "Player11"
AWAY_GK = "Player25"
HOME_COLOR = "red"
AWAY_COLOR = "deepskyblue"


def draw_team(ax, row, players, goalkeeper, color):
    """Draw one team for a single frame: outfield players as circles, goalkeeper as a square."""
    for p in players + [goalkeeper]:
        x = row[p + "_x"]
        y = row[p + "_y"]
        if pd.isna(x) or pd.isna(y):
            continue  # substitute who is not on the pitch
        marker = "s" if p == goalkeeper else "o"
        ax.scatter(x, y, s=150, color=color, marker=marker, edgecolors="black", zorder=3)
        ax.text(x + 1.2, y + 1.2, p.replace("Player", ""), color="white", fontsize=8, zorder=4)


if __name__ == "__main__":
    home = load_tracking(HOME_PATH)
    away = load_tracking(AWAY_PATH)
    home_players = get_outfield_players(home, HOME_GK)
    away_players = get_outfield_players(away, AWAY_GK)
    print("Home outfield players:", home_players)
    print("Away outfield players:", away_players)

    fig, axes = plt.subplots(1, 2, figsize=(18, 7), layout="constrained")
    for ax, period in zip(axes, (1, 2)):
        # First frame of the period. Both files list the same frames in the
        # same order, so row number 0 of each window is the same moment.
        home_row = filter_time(home, period, 0, 60).iloc[0]
        away_row = filter_time(away, period, 0, 60).iloc[0]
        frame = int(home_row["Frame"])  # a single row is stored as floats -> back to int
        ball_visible = not pd.isna(home_row["Ball_x"])
        print(f"Period {period}: home frame {frame}, away frame {int(away_row['Frame'])}, "
              f"ball visible: {ball_visible}")

        draw_pitch(ax)
        draw_team(ax, home_row, home_players, HOME_GK, HOME_COLOR)
        draw_team(ax, away_row, away_players, AWAY_GK, AWAY_COLOR)
        if ball_visible:
            ax.scatter(home_row["Ball_x"], home_row["Ball_y"], s=60, color="white",
                       edgecolors="black", zorder=5)
        ax.set_title(
            f"Period {period} - first frame (frame {frame})\n"
            f"match clock {home_row['Time [s]']:.2f} s | period clock {home_row['Period Time [s]']:.2f} s"
        )

    fig.suptitle("Home (red) vs Away (blue) - goalkeepers are squares, ball is white")
    plt.savefig("figures/day6_two_halves.png", dpi=120)
    plt.show()