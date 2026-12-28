"""A match in which nothing changes (Day 23).

How often does a rule see a change where there is none? To count that, one needs a match without any change, and
with a real match nobody can be sure. So it is shuffled like a pack of cards. One card is a spell: the time in which
one team has the ball without an interruption. The spells are dealt out again in another order. The team plays
exactly the same attacks, with all their ups and downs, but whatever has changed during the match is gone.

But a match also has waves: for some minutes one team pushes the other one back, and then it is over. In a pack of
single spells they are gone, too. So there is a stricter test. It cuts the match into blocks of some minutes and deals
out those, for both teams together: whatever is shorter than a block stays as it was (Day 26).

  shuffled()          the metric table and the players of one team in one phase, with the spells in another order
  shuffled_minutes()  the same for both teams and phases at once, with whole blocks of minutes in another order
"""
import numpy as np
import pandas as pd

from prometheus.time_windows import frames_in


def shuffled(table, rows, rng):
    """The same match with its spells in another order: (table, rows).

    table: the metric table of one phase, for example phases["home"]["without"]
    rows:  the players in the same moments, from looks()
    rng:   np.random.default_rng(a number): the same number gives the same order again

    The moments in which the phase is played stay where they are, only what happens in them is dealt out anew. Both
    halves are one pack, so nothing is left of half-time either.
    """
    plays = table["n_players"].notna().to_numpy()
    spell = (~plays).cumsum()                 # the same number until the phase is interrupted
    order = rng.permutation(spell.max() + 1)  # the new place of every spell in the pack
    slots = np.flatnonzero(plays)
    dealt = slots[np.argsort(order[spell[slots]], kind="stable")]
    clock = table[["period", "timestamp"]]
    new = clock.join(table.drop(columns=clock.columns).iloc[dealt].set_axis(table.index[slots]))

    looks_at = order[spell[table.index.get_indexer(rows["frame"])]]
    players = rows.iloc[np.argsort(looks_at, kind="stable")].reset_index(drop=True)
    for column in ("period", "frame", "timestamp"):
        players[column] = rows[column].to_numpy()
    return new, players


def shuffled_minutes(series, rng, minutes=2):
    """The same match with its minutes in another order, in blocks of `minutes`: like `series`, for shuffled().

    series: {key: (table, rows)}, for example for both teams with and without the ball. They all get the same order,
            so what happens at the same time stays together

    The blocks of both halves are one pack. What is left over at the end of each half stays where it is.
    """
    clock = next(iter(series.values()))[0][["period", "timestamp"]]
    size, place = frames_in(clock, minutes), np.arange(len(clock))
    starts = np.concatenate([half[:len(half) - size + 1:size] for half in
                             (place[clock["period"] == period] for period in clock["period"].unique())])
    block = starts[:, None] + np.arange(size)  # one row per block, with all of its frames
    source = place.copy()
    source[block] = block[rng.permutation(len(block))]
    now = pd.Series(clock.index, index=clock.index[source])  # the frame in which every old frame is played now

    dealt = {}
    for key, (table, rows) in series.items():
        content = table.drop(columns=clock.columns).iloc[source].set_axis(table.index)
        frames = now[rows["frame"]].to_numpy()
        players = rows.assign(frame=frames, **{column: clock.loc[frames, column].to_numpy() for column in clock})
        dealt[key] = clock.join(content), players.sort_values("frame", kind="stable", ignore_index=True)
    return dealt
