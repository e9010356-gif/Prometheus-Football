"""Does a team stand as in its earlier matches? (Day 27)

What is normal is learned anew in every match, and main.py saves it (profiles/). So when the same club plays again, its
earlier matches are known. What do they tell? Measured with five home matches of Fortuna Düsseldorf within eleven weeks
(checks/plot_matches.py):

  - The averages tell little. The width, the back line or the pressure of Düsseldorf change from match to match about as
    much as they differ between its five opponents. So what is usual today has to be learned today.
  - The ten places tell how the team is lined up. Four times Düsseldorf began with a back four, and these maps are 1.7
    to 4.3 m apart. Against St. Pauli it began with a back three: that map is 5.3 to 5.9 m away from the other four.

So the places are compared, and only those without the ball: then a team stands in its order.

  whole_match()      the ten places of a team in a saved match, both halves together
  earlier_matches()  every match of a club before this one, and how far away its places were
"""
import os

import numpy as np
import pandas as pd

from prometheus.matches import BUNDESLIGA
from prometheus.normal_profile import load_normals
from prometheus.places import FROM_CENTRE, maps_apart
from prometheus.schema import OPPONENT

# The ten teams of the five Bundesliga matches, first halves, every team against every other: with the same number of
# centre-backs on DFL's team sheet 21 of 24 pairs are nearer than this, and with another number 16 of 21 are farther.
ANOTHER = 4.5  # meters on average: from here on it is mostly another formation


def whole_match(normals, team, phase="without"):
    """The ten places of a team in a whole match, from the normals of its halves. The longer half counts more.

    A half in which all ten were hardly ever in view does not know its places. Then the other one speaks for both.
    """
    halves = [normal for (whose, what, _), normal in normals.items()
              if (whose, what) == (team, phase) and normal.places is not None and normal.places["ahead"].notna().any()]
    seconds = sum(normal.seconds for normal in halves)
    return sum((normal.places[FROM_CENTRE] * (normal.seconds / seconds) for normal in halves),
               pd.DataFrame(0.0, index=halves[0].places.index if halves else [], columns=FROM_CENTRE))


def earlier_matches(name, club, places, folder="profiles"):
    """One row for every match of this club before the match `name`, in time order.

    places: where the club stands today, from whole_match()

      match    its name
      against  the opponents
      apart    how far the ten places are from there on average, in meters. ANOTHER and more: mostly another formation.
               Empty (NaN) when that match has not been measured yet: main.py does it
    """
    rows, known = [], list(BUNDESLIGA)
    for match in known[:known.index(name)] if name in known else []:
        try:
            clubs, normals = load_normals(os.path.join(folder, f"{match}.json"))
        except (FileNotFoundError, ValueError):  # not there, or saved by an older version of the program
            if club in BUNDESLIGA[match]:
                rows.append((match, None, np.nan))
            continue
        for team, who in clubs.items():
            if who == club:
                rows.append((match, clubs[OPPONENT[team]], maps_apart(places, whole_match(normals, team))))
    return pd.DataFrame(rows, columns=["match", "against", "apart"])
