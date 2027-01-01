"""Small words for the printed reports and the figures: a time, a shirt number, a place, a metric, a reason."""
from prometheus.pitch import HALF_LENGTH

NAMES = {  # every part of the deviation score
    "line_height": "Back line from own goal", "line_opp_gap": "Back line to opponents",
    "def_mid_gap": "Back line to midfield", "mid_att_gap": "Midfield to attack", "depth": "Depth", "width": "Width",
    "stretch_index": "Stretch index", "hull_area": "Hull area", "centroid_x": "Block height",
    "centroid_y": "Flank (to the left)", "gk_depth": "Goalkeeper from own goal", "ball_depth": "Ball from own goal",
    "ball_distance": "Nearest player to the ball", "places": "The ten places"}


def mmss(seconds):
    """Seconds -> 'mm:ss', e.g. 2850.72 -> '47:30'."""
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"


def called(player):
    """What to call a player in a text: 'Player12' -> '12', '33 F. Kastenmeier' stays as it is."""
    return str(player).removeprefix("Player")


def number(player):
    """The number on his shirt, for the pictures: 'Player12' -> '12', '33 F. Kastenmeier' -> '33'."""
    return called(player).split()[0]


def place_in_words(ahead, left):
    """Where a player stands in his team, from the meters ahead and to the left of its centre: "back left", "front"."""
    line = "back" if ahead < -4 else "front" if ahead > 8 else "middle"
    return line + (" left" if left > 8 else " right" if left < -8 else "")


def move_in_words(move):
    """Where a player goes: "from back left to middle, 17 m". move: a row of changes.player_moves()"""
    was, now = place_in_words(move.was_ahead, move.was_left), place_in_words(move.now_ahead, move.now_left)
    if was != now:
        return f"from {was} to {now}, {move.meters:.0f} m"
    ahead, left = move.now_ahead - move.was_ahead, move.now_left - move.was_left
    if abs(ahead) > abs(left):
        return f"{move.meters:.0f} m " + ("up the pitch" if ahead > 0 else "back")
    return f"{move.meters:.0f} m to the " + ("left" if left > 0 else "right")


def unit(metric):
    """What a metric is measured in."""
    return "m²" if metric == "hull_area" else "m"


def digits(metric):
    """How many digits after the point are said of a metric."""
    return 0 if metric == "hull_area" else 1


def in_words(metric, value):
    """The value of a metric with its unit, or with the side it points to: '7.6 m', '958 m²', '10.9 m to the right'."""
    if metric == "centroid_y":
        return f"{abs(value):.1f} m to the {'right' if value < 0 else 'left'}"
    return f"{value:.{digits(metric)}f} {unit(metric)}"


def reason(moment):
    """Why a team is not as usual, from what to what: 'Nearest player to the ball: 7.6 m, normally 5.2 m'.

    moment: a row of deviation() with a score
    """
    what, now, normal = moment["what"], moment["now"], moment["normal"]
    if what == "places":
        return f"{NAMES[what]}: moved by {now:.1f} m"
    name = NAMES[what]
    if what == "centroid_y":
        name = "Centre of the team"
    if what == "centroid_x":  # like the back line and the ball, so that nobody has to think about a minus
        name, now, normal = "Centre of the team from own goal", now + HALF_LENGTH, normal + HALF_LENGTH
    return f"{name}: {in_words(what, now)}, normally {in_words(what, normal)}"
