"""The report of a match: one page that tells what changes, with the evidence in pictures (Day 39 and 40).

    python main.py J03WPY               finds what changes, and saves it: reports/J03WPY.json
    python report.py J03WPY             tells it: reports/J03WPY.html
    python report.py J03WPY --no-llm    the same page without the language model

The page opens in every browser, and all pictures are inside. So this one file can be sent to anybody. The pictures are also
saved on their own, reports/J03WPY/1a.png and so on. The number is that of the change in the list of main.py. Its picture "a"
shows what has changed, the others say more about it.

At the top of the page a language model tells the match in plain words (get_model.py brings it). What it has told, and what it
got wrong, is in reports/J03WPY.told.json, so the same question is not asked twice. The list below it is always in ready-made
words (PLAIN in src/prometheus/words.py).

All of it comes from the saved record alone: the match itself is not needed any more.
"""
import argparse
import json
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")  # files, and no windows

import matplotlib.pyplot as plt

from prometheus.charts import draw, pictures, said
from prometheus.language_model import LanguageModel, find_model, title_of
from prometheus.matches import full_name
from prometheus.page import make_page
from prometheus.record import load_record
from prometheus.teller import Told, holds, questions, tell


def tell_it(record, path):
    """The match in plain words: (the story, the name of the model), or nothing when there is no model here.

    path: the file with what has been told before. It is used again when the model and everything that it gets are the same, and
    when all of it is still right
    """
    found = find_model()
    if not record["changes"]:
        return [], ""
    if not found:
        print("No language model is here, so nobody tells the page in plain words. This command gets one: python get_model.py")
        return [], ""
    model, asked = title_of(found[1]), questions(record)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as file:
            before = json.load(file)
        story = [Told(**one) for one in before["story"]]
        if (before["model"], before["asked"]) == (model, asked) and holds(record, story):
            return story, model
    print(f"{model} tells it in plain words. This may take a few minutes...", flush=True)
    try:
        with LanguageModel(*found) as running:
            story = tell(record, running)
    except (RuntimeError, OSError) as problem:  # the report does not need it
        print(f"  It did not work, so the page goes without them: {problem}")
        return [], ""
    with open(path, "w", encoding="utf-8") as file:
        json.dump({"model": model, "asked": asked, "story": [vars(one) for one in story]}, file, ensure_ascii=False, indent=1)
    return story, model


def main(short, with_model=True):
    """Draw every picture of a match, and write its page. short: its name, as for main.py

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
    drawn = []
    for picture, change, fact in pictures(record):
        path, (title, more, when) = f"{folder}/{picture}.png", said(record, change, fact)
        figure = draw(record, change, fact)
        figure.savefig(path, dpi=150)
        plt.close(figure)
        print(f"  {path}  {title.replace('→', '->')}", flush=True)
        with open(path, "rb") as file:
            drawn.append((int(picture[:-1]), file.read(), ". ".join([title, *more, *when])))
    story, model = tell_it(record, f"{folder}.told.json") if with_model else ([], "")
    for one in story:
        print(f"  {one.number}: {one.text}{'' if one.by_model else '  (ready-made words)'}")
    with open(f"{folder}.html", "w", encoding="utf-8") as file:
        file.write(make_page(record, drawn, story, model))
    print(f"The report, one page with everything inside: {folder}.html")


def wishes(words):
    """What stands behind the command: (the match, with the language model?). It stops at a word that it does not know."""
    command = argparse.ArgumentParser(description="One page that tells what changes in a match, with the evidence in pictures.")
    command.add_argument("match", nargs="?", default="1", help="its name, as for main.py")
    command.add_argument("--no-llm", action="store_true", help="make the page without the language model")
    read = command.parse_args(words)
    return read.match, not read.no_llm


if __name__ == "__main__":
    try:
        main(*wishes(sys.argv[1:]))
    except (ValueError, FileNotFoundError) as problem:
        sys.exit(str(problem))
