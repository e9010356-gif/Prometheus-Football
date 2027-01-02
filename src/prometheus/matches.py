"""The open matches this system can read, by their names (Day 27).

  full_name()  "2" -> "Sample_Game_2". An error when there is no such match
  find()       the same, and also an error when it has not been downloaded
  load()       its positions and events in the common formats, and who plays
  is_here()    has it been downloaded? (get_data.py does that)
  title()      the clubs and the date, for a headline
  source()     who has published it. Whoever shows something that is made of this data has to say so

The rest of the system does not know where a match comes from, and it does not have to.
"""
import os
from typing import NamedTuple

import pandas as pd

from prometheus import dfl_adapter, dfl_events, metrica_adapter, metrica_events

RAW = "data/raw"
METRICA = ["Sample_Game_1", "Sample_Game_2"]  # nobody knows which clubs these are
SOURCES = {  # of both, for whoever shows something that is made of their data
    "Metrica": "Metrica Sports sample data, https://github.com/metrica-sports/sample-data",
    "DFL": "Deutsche Fußball Liga (DFL), CC BY 4.0: Bassek et al. 2025, https://doi.org/10.1038/s41597-025-04505-y"}
BUNDESLIGA = {  # Fortuna Düsseldorf at home, in time order: what is usual for this team is known from the matches before
    "J03WOH": "Fortuna Düsseldorf - Jahn Regensburg, 26 August 2022",
    "J03WOY": "Fortuna Düsseldorf - Hansa Rostock, 10 September 2022",
    "J03WPY": "Fortuna Düsseldorf - 1. FC Nürnberg, 15 October 2022",
    "J03WQQ": "Fortuna Düsseldorf - FC St. Pauli, 5 November 2022",
    "J03WR9": "Fortuna Düsseldorf - 1. FC Kaiserslautern, 11 November 2022",
}
# The same data has two more matches, Köln - Bayern (J03WMX) and Bochum - Leverkusen (J03WN1). They are left out on
# purpose. All settings of this system are chosen on the matches above, so it says little when it does well there. Those
# two are the last test before the release, and nobody looks at them before that.


class Match(NamedTuple):
    name: str
    positions: pd.DataFrame
    events: pd.DataFrame
    clubs: dict  # {"home": name, "away": name}; empty when nobody knows
    exact: bool  # is every event in its own frame? People write the ones of DFL down, and some stay a second off


def paths(name):
    """The files of a match: three of Metrica, or the small one that get_data.py makes from the three of DFL."""
    return [f"{RAW}/{name}.zip"] if name in BUNDESLIGA else metrica_events.sample_paths(name)


def is_here(name):
    return all(os.path.exists(path) for path in paths(name))


def full_name(short):
    """The full name of a match. "1" and "2" are the two sample matches, and small letters are fine too."""
    names = {name.lower(): name for name in [*METRICA, *BUNDESLIGA]} | {name[-1]: name for name in METRICA}
    if short.lower() not in names:
        raise ValueError(f"There is no match {short!r}. These are the matches: {', '.join([*METRICA, *BUNDESLIGA])}")
    return names[short.lower()]


def find(short):
    """The full name of a match whose files are here."""
    name = full_name(short)
    if not is_here(name):
        raise FileNotFoundError(f"{name} is not here yet. This command gets it: "
                                f"python get_data.py{' bundesliga' if name in BUNDESLIGA else ''}")
    return name


def title(name):
    """The clubs and the date of a match, or its name when nobody knows them."""
    return BUNDESLIGA.get(name, name.replace("_", " "))


def source(name):
    """Who has published the data of a match. None: it is not one of the open matches."""
    return SOURCES["Metrica"] if name in METRICA else SOURCES["DFL"] if name in BUNDESLIGA else None


def load(short):
    """Read a match. short: its name, as for find()."""
    name = find(short)
    if name in BUNDESLIGA:
        path, = paths(name)
        clubs = dfl_adapter.unpack(path).clubs
        return Match(name, dfl_adapter.load_match(path), dfl_events.load_events(path), clubs, exact=False)
    home, away, events = paths(name)
    positions = metrica_adapter.load_match(home, away)
    return Match(name, positions, metrica_events.load_events(events, positions), {}, exact=True)
