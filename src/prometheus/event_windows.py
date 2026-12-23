"""Event windows: the seconds around an event, lined up on the event (Day 18).

A grid of fixed 5-second blocks would cut a counter-attack in two. Here every
window hangs on the moment in which something happens. Then many of them can be
laid on top of each other: "2 seconds after losing the ball" means the same for
all lost balls, and what a team usually does there comes out of the average.

  around()   cuts the same window out of a metric table around every event
  change()   the same windows, every event compared with its own start
  average()  the average over all events at every moment, and how many are left

The events can be anything with a frame: turnovers() from phases.py, goals,
substitutions. A live match gives the same windows a few seconds later, when
they are over and the labels of phases.py are sure.
"""
import numpy as np
import pandas as pd

from prometheus.time_windows import frames_in

MIN_EVENTS = 10  # an average of fewer events than this says more about them than about the team: no answer


def around(table, events, columns, before, after, lasts=None):
    """The metrics around every event: one row per event and moment, with the index (event, seconds).

    table:   one row per frame, for example from match_metrics()
    events:  one row per event with its `period` and `frame`; the index of this table numbers the events
    before, after: seconds. What lies outside of the half stays empty.
    lasts:   how long the situation lasts, in seconds, one value per event: what comes later stays
             empty. After losing the ball, for example, only the time counts until it is won back.
             No value (NaN) = it is not over yet.
    """
    per_second = frames_in(table, 1 / 60)
    steps = np.arange(-round(before * per_second), round(after * per_second) + 1)
    frames = (events["frame"].to_numpy()[:, None] + steps).ravel()  # one window after the other
    place = pd.MultiIndex.from_product([events.index, steps / per_second], names=["event", "seconds"])

    wanted = table["period"].reindex(frames).to_numpy() == np.repeat(events["period"].to_numpy(), len(steps))
    if lasts is not None:
        now, end = np.tile(steps / per_second, len(events)), np.repeat(np.asarray(lasts, dtype=float), len(steps))
        wanted &= ~(np.round(1000 * now) >= np.round(1000 * end))  # whole milliseconds, as in window_means()
    windows = table[columns].reindex(frames).set_axis(place)
    return windows.where(pd.Series(wanted, index=place))


def change(windows):
    """The same windows as the change since the event: how much wider, higher, nearer than at that moment.

    Situations end one after the other, so after some seconds the plain average is one of other balls
    than at the start. If those that are already over were lost further up the pitch, the back line
    seems to drop even if it stands still. When every ball is compared with its own start, this is gone.
    """
    start = windows.xs(0, level="seconds").reindex(windows.index, level="event")
    return windows - start


def average(windows):
    """One row per moment: the average of every column over all events, and in `events` how many of them are left.

    With fewer than MIN_EVENTS there is no answer.
    """
    by_moment = windows.groupby(level="seconds")
    left = by_moment.count()
    return by_moment.mean().where(left >= MIN_EVENTS).assign(events=left.max(axis=1))
