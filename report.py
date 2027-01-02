"""The evidence for every change of a match, in pictures (Day 39).

    python main.py J03WPY      finds what changes, and saves it: reports/J03WPY.json
    python report.py J03WPY    draws it: reports/J03WPY/1a.png, and so on

The number is that of the change in the list of main.py. Its picture "a" shows what has changed, the others say more about
it. All of them come from the saved record alone: the match itself is not needed any more.
"""
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")  # files, and no windows

import matplotlib.pyplot as plt

from prometheus.charts import draw, pictures, said
from prometheus.matches import full_name
from prometheus.record import load_record


def main(short):
    """Draw every picture of a match, short: its name, as for main.py.

    The pictures of an earlier record go away. They may show what is not said any more.
    """
    name = full_name(short)
    saved, folder = f"reports/{name}.json", f"reports/{name}"
    if not os.path.exists(saved):
        raise FileNotFoundError(f"Nobody has looked at {name} yet. This command does that: python main.py {name}")
    try:
        record = load_record(saved)
    except ValueError as problem:
        raise ValueError(f"{problem}. This command makes a new one: python main.py {name}") from None
    os.makedirs(folder, exist_ok=True)
    for old in os.listdir(folder):
        if re.fullmatch(r"\d+[a-z]\.png", old):
            os.remove(f"{folder}/{old}")
    print(f"{record['title']}: {'what changes, in pictures' if record['changes'] else 'nothing changes'}")
    for picture, change, fact in pictures(record):
        figure = draw(record, change, fact)
        figure.savefig(f"{folder}/{picture}.png", dpi=150)
        plt.close(figure)
        print(f"  {folder}/{picture}.png  {said(record, change, fact)[0].replace('→', '->')}", flush=True)


if __name__ == "__main__":
    try:
        main(sys.argv[1] if len(sys.argv) > 1 else "1")
    except (ValueError, FileNotFoundError) as problem:
        sys.exit(str(problem))
