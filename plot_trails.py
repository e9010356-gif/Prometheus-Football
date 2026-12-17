import matplotlib.pyplot as plt
from metrica_adapter import load_tracking, filter_time
from metrics import get_outfield_players
from pitch import draw_pitch

HOME_PATH = "data/raw/Sample_Game_1_RawTrackingData_Home_Team.csv"
AWAY_PATH = "data/raw/Sample_Game_1_RawTrackingData_Away_Team.csv"
HOME_GK = "Player11"
AWAY_GK = "Player25"
HOME_COLOR = "red"
AWAY_COLOR = "deepskyblue"

# One panel per window: (start_s, end_s) in period clock seconds.
# Left: the whole first minute. Right: its last 15 s (the attack seen on Day 5).
PERIOD = 1
WINDOWS = [(0, 60), (45, 60)]


def draw_trails(ax, df, players, color):
    """Draw each player's path in this window: hollow circle = start, filled circle = end."""
    for p in players:
        xs = df[p + "_x"]
        ys = df[p + "_y"]
        if xs.isna().all():
            continue  # not on the pitch in this window (substitute)

        ax.plot(xs, ys, color=color, linewidth=1.2, alpha=0.8, zorder=2)

        start = xs.first_valid_index()  # index label of the first frame with data
        end = xs.last_valid_index()     # index label of the last frame with data
        ax.scatter(xs[start], ys[start], s=40, facecolors="none", edgecolors=color, zorder=3)
        ax.scatter(xs[end], ys[end], s=110, color=color, edgecolors="black", zorder=3)
        ax.text(xs[end] + 1.2, ys[end] + 1.2, p.replace("Player", ""), color="white", fontsize=8, zorder=4)


if __name__ == "__main__":
    home = load_tracking(HOME_PATH)
    away = load_tracking(AWAY_PATH)
    home_all = get_outfield_players(home, HOME_GK) + [HOME_GK]
    away_all = get_outfield_players(away, AWAY_GK) + [AWAY_GK]

    fig, axes = plt.subplots(1, len(WINDOWS), figsize=(18, 7), layout="constrained")
    for ax, (start_s, end_s) in zip(axes, WINDOWS):
        home_win = filter_time(home, PERIOD, start_s, end_s)
        away_win = filter_time(away, PERIOD, start_s, end_s)

        draw_pitch(ax)
        draw_trails(ax, home_win, home_all, HOME_COLOR)
        draw_trails(ax, away_win, away_all, AWAY_COLOR)

        # Ball: dashed white line. Frames where the ball is missing (NaN)
        # leave a gap in the line; nothing is filled in.
        ax.plot(home_win["Ball_x"], home_win["Ball_y"], color="white", linewidth=1.0,
                linestyle="--", alpha=0.9, zorder=1)

        missing = home_win["Ball_x"].isna().sum()
        print(f"Window {start_s}-{end_s} s: {len(home_win)} frames, ball missing in {missing}")
        ax.set_title(f"Period {PERIOD}, {start_s}-{end_s} s")

    fig.suptitle("Movement trails - home red, away blue, ball white dashed "
                 "(hollow circle = start, filled circle = end)")
    plt.savefig(f"figures/day6_trails_p{PERIOD}.png", dpi=120)
    plt.show()