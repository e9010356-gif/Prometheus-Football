"""A match in which nothing changes (Day 23).

How often does a rule see a change where there is none? To count that, one needs a match without any change, and
with a real match nobody can be sure. So it is shuffled like a pack of cards. One card is a spell: the time in which
one team has the ball without an interruption. The spells are dealt out again in another order. The team plays
exactly the same attacks, with all their ups and downs, but whatever has changed during the match is gone.

  shuffled()  the metric table and the players of one team in one phase, with the spells in another order
"""
import numpy as np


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
