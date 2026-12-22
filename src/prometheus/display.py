"""Small things shared by the figures and the printed reports."""

HOME_COLOR = "red"
AWAY_COLOR = "deepskyblue"
FIG_DIR = "figures"


def mmss(seconds):
    """Seconds -> 'mm:ss', e.g. 2850.72 -> '47:30'."""
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"
