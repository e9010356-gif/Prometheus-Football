"""Changes as facts for a language model (teller.py), made by hand: for the checker."""
from hand_made_record import a_change, a_record, metric, places, players
from prometheus.teller import facts_of


def moves(*ways, names=("5 A. van Berg", "31 B. Tal", "17 Chris Meier", "2 D. Ott")):
    """Players who go somewhere, as a fact of a record. ways: (from, to, in words). The first one goes farthest."""
    fact = players()
    fact["moves"] = [fact["moves"][0] | {"player": name, "from": old, "to": new, "words": words, "meters": 30 - number}
                     for number, (name, (old, new, words)) in enumerate(zip(names, ways))]
    return fact


def a_metric(name, was, now, phase="without"):
    """A team plays in another way, as a fact of a record. It is told in one phase only."""
    return metric() | {"metric": name, "with": None, "without": None} | {phase: {"was": was, "now": now}}


def facts(*of_change, kind="players", team="home", minute=17, **more):
    """What the model gets. Eins is at home and 1–0 ahead, Zwei is away, and 17 is the 62nd minute of the match."""
    return facts_of(a_record(), a_change(kind, team, minute, *of_change, **more))


def another_formation(*ways, **more):
    """Since half-time the home team stands in another way."""
    return facts(places(), moves(*ways), kind="team", minute=0, earliest=0, latest=0, **more)


def narrower(**more):
    """Eins plays narrower little by little."""
    slow = a_metric("width", 41.4, 33.7) | {"pace": "little by little", "begin": 6, "end": 42}
    return facts(slow, kind="team", minute=24, **more)
