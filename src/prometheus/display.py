"""Small words for the printed reports and the figures: a time, the number on a shirt."""


def mmss(seconds):
    """Seconds -> 'mm:ss', e.g. 2850.72 -> '47:30'."""
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"


def number(player):
    """The number on the shirt: 'Player12' -> '12'."""
    return str(player).replace("Player", "").strip()
