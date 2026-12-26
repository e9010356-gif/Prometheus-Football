"""Day 11: the back line and the gaps between the lines over the whole match.

Both teams, each in its own view (own goal on the left). Phases are still
mixed (Day 17) and dead balls are still in, so this is a first look.
"""
import matplotlib.pyplot as plt

from prometheus.drawing import draw_whole_match, save
from prometheus.metrica_adapter import AWAY_PATH, HOME_PATH, load_match
from prometheus.schema import TEAMS, normalize_direction
from prometheus.shape import shape_series

PANELS = [  # (column, axis label)
    ("line_height", "Back line (m)\nfrom own goal line"),
    ("def_mid_gap", "Back line to\nmidfield (m)"),
    ("mid_att_gap", "Midfield to\nattack (m)"),
]


if __name__ == "__main__":
    print("Loading the match and computing shape metrics for both teams...", flush=True)
    match = load_match(HOME_PATH, AWAY_PATH)
    shapes = {team: shape_series(normalize_direction(match, team), team) for team in TEAMS}

    # How do the lines move together? +1 = always together, 0 = no relation.
    for team, shape in shapes.items():
        print(f"{team}: back line vs block height {shape['line_height'].corr(shape['centroid_x']):.2f} | "
              f"back line vs gap to midfield {shape['line_height'].corr(shape['def_mid_gap']):.2f}")

    fig, _ = draw_whole_match(shapes, PANELS,
                              "Back line height and gaps between the lines, each team in its own view\n"
                              "home red, away blue - phases mixed, dead balls included")
    print()
    save(fig, "day11_lines.png")
    plt.show()
