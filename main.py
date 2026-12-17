"""Prometheus - entry point.

Day 7: load Metrica Sample_Game_1, turn it into the common schema, check it
and put it in the home team's view. The next steps (metrics, phases,
profile per half, deviation, change detection, report) will plug in here.
"""
from metrica_adapter import AWAY_GK, AWAY_PATH, HOME_GK, HOME_PATH, load_match
from schema import BALL, attack_direction, normalize_direction, validate


def mmss(seconds):
    """Seconds -> 'mm:ss', e.g. 2850.72 -> '47:30'."""
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"


def summarize(match):
    """Print a short summary of a match in the common schema."""
    print(f"Rows: {len(match):,}")
    for period, rows in match.groupby("period"):
        ball = rows[rows["team"] == BALL]  # one ball row per frame
        print(f"Period {period}: {len(ball):,} frames ({mmss(rows['timestamp'].max())}), "
              f"ball visible in {ball['is_visible'].mean():.1%} of them")
    for team in ("home", "away"):
        players = match.loc[match["team"] == team, "player_id"].unique()
        print(f"Players used by {team}: {len(players)}")


def main():
    # 1) Metrica files -> common schema (the only format the core reads)
    match = load_match(HOME_PATH, AWAY_PATH)
    validate(match)
    print("Common schema: OK")
    summarize(match)

    # 2) Home team's view: home attacks to the right in both periods
    print("Attack direction in the raw data (+1 right, -1 left):",
          "home", attack_direction(match, HOME_GK), "| away", attack_direction(match, AWAY_GK))
    home_view = normalize_direction(match, HOME_GK)
    print("Home view:", attack_direction(home_view, HOME_GK))


if __name__ == "__main__":
    main()