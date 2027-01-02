"""Day 40: what does a language model make of the changes, and does checker.py do its job?

    python checks/check_teller.py

Every model in models/ (get_model.py brings them) tells every change of every match that main.py has looked at. Behind each
answer stands what the checker says. At the end come all answers that went through, one below the other, next to the facts.
Somebody has to read those: a program can compare words, but only a person sees whether a sentence sounds right.

Everything is also written to figures/day40_<model>.txt
"""
import glob
import sys
import time
from pathlib import Path

from prometheus.language_model import FOLDER, LanguageModel, find_model, title_of
from prometheus.record import load_record
from prometheus.teller import facts_of, tell_one


def records_here():
    """Every match that main.py has looked at."""
    records = []
    for path in sorted(glob.glob("reports/*.json")):
        if not path.endswith(".told.json"):
            try:
                records.append(load_record(path))
            except ValueError as problem:  # an earlier version has written it
                print(f"{problem}. This command makes a new one: python main.py {Path(path).stem}")
    return records


def main():
    found, records = find_model(), records_here()
    if not found or not records:
        sys.exit("This needs a language model (python get_model.py) and the record of a match (python main.py)")
    for path in sorted(Path(FOLDER).glob("*.gguf")):
        out = open(f"figures/day40_{path.stem}.txt", "w", encoding="utf-8")

        def say(text):
            print(text, flush=True)
            out.write(f"{text}\n")

        begin, told, first = time.perf_counter(), [], 0
        say(f"================ {title_of(path)}")
        with out, LanguageModel(found[0], str(path)) as model:
            say(f"ready after {time.perf_counter() - begin:.1f} s")
            begin = time.perf_counter()
            for record in records:
                say(f"\n---- {record['title']}")
                for number, change in enumerate(record["changes"], start=1):
                    facts = facts_of(record, change)
                    if facts:
                        one = tell_one(record, number, model)
                        for answer, wrong in one.tries:
                            say(f"{number:3} {'NO ' if wrong else 'OK '} {answer}" + (f"   <- {wrong}" if wrong else ""))
                        told.append((facts, one))
                        first += one.by_model and len(one.tries) == 1
            seconds = (time.perf_counter() - begin) / max(len(told), 1)
            own = sum(one.by_model for _, one in told)
            say(f"\n{own} of {len(told)} changes are told in its words, {first} of them at once. {seconds:.1f} s for each")
            say("\n---- to read: the facts in ready-made words, and below them the model")
            for facts, one in told:
                if one.by_model:
                    say(f"{facts.ready}\n    {one.text}\n")


if __name__ == "__main__":
    main()
