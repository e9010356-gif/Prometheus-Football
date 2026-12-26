"""Day 10: team position and compactness over the whole match.

Both teams, each in its own view (own goal on the left, attacking to the
right), so a number means the same thing for both teams: centroid_x > 0 =
the team's centre is in the opponent's half. Phases are still mixed (Day 17)
and dead-ball moments are still in (corners, goal kicks, celebrations), so
this is a first look, not a profile.
"""
import matplotlib.pyplot as plt

from prometheus.display import mmss
from prometheus.drawing import draw_whole_match, save
from prometheus.metrica_adapter import AWAY_PATH, HOME_PATH, load_match
from prometheus.schema import TEAMS, normalize_direction
from prometheus.shape import shape_series

PANELS = [  # (column, axis label)
    ("centroid_x", "Block height (m)\n+ = opponent half"),
    ("centroid_y", "Flank (m)\n+ = left, - = right"),
    ("stretch_index", "Stretch index (m)\nsmall = compact"),
    ("hull_area", "Hull area (m²)"),
]


if __name__ == "__main__":
    match = load_match(HOME_PATH, AWAY_PATH)
    shapes = {team: shape_series(normalize_direction(match, team), team) for team in TEAMS}

    # Where are the extreme values? Each one is a moment to look up in the match.
    for team, shape in shapes.items():
        print(f"\n{team}: smallest and largest values (period, period clock)")
        for col in ("hull_area", "stretch_index", "centroid_x"):
            for name, frame in (("min", shape[col].idxmin()), ("max", shape[col].idxmax())):
                row = shape.loc[frame]
                print(f"  {col:<13} {name}: {row[col]:8.2f}  period {int(row['period'])}, "
                      f"{mmss(row['timestamp'])} (frame {frame})")

    fig, _ = draw_whole_match(
        shapes, PANELS, "Team position and compactness, each team in its own view (attacking to the right)\n"
                        "home red, away blue - phases mixed, dead balls included",
        zero=("centroid_x", "centroid_y"))  # the halfway line, the middle of the pitch
    print()
    save(fig, "day10_compactness.png")
    plt.show()
