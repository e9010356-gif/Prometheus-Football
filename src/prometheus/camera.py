"""A match as a camera would see it (Day 24).

In the sample data every player is in view nearly all the time. A phone or a TV camera shows only a part of the pitch.
How much does the system still see then? To find out, the players outside of the picture are taken away.

  hide()            the same match, but somebody is out of view (Day 37)
  looks_at()        where a camera looks that follows the ball
  through_camera()  the same match, but only who is in its picture is visible
"""
from prometheus.pitch import HALF_LENGTH
from prometheus.schema import BALL
from prometheus.time_windows import frames_in

FOLLOWS = 2.0  # seconds: the camera does not jump with every pass


def hide(match, gone):
    """The same match, but nobody knows where these are. gone: True or False for every row, players or the ball"""
    return match.assign(x=match["x"].where(~gone), y=match["y"].where(~gone),
                        confidence=match["confidence"].where(~gone, 0.0), is_visible=match["is_visible"] & ~gone)


def looks_at(match, width):
    """The middle of the picture along the pitch, in every frame (x in meters).

    The camera follows the ball and never looks beyond a goal line. While the ball is out of view, it moves on to
    where the ball comes back.
    """
    ball = match[match["team"] == BALL].set_index("frame")
    frames = frames_in(ball, FOLLOWS / 60)
    middle = ball["x"].where(ball["is_visible"]).groupby(ball["period"]).transform(
        lambda x: x.interpolate(limit_direction="both").rolling(frames, center=True, min_periods=1).mean())
    edge = HALF_LENGTH - width / 2
    return middle.fillna(0).clip(-edge, edge)


def through_camera(match, width):
    """The same match, seen by a camera that shows `width` meters of the pitch, over its whole breadth.

    The positions of all players outside of the picture are gone. The ball stays as it is.
    """
    return hide(match, (match["team"] != BALL)
                & ((match["x"] - match["frame"].map(looks_at(match, width))).abs() > width / 2))
