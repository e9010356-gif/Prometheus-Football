"""Get the open matches. This has to be done once:

    python get_data.py               the two sample matches of Metrica Sports, 130 MB
    python get_data.py bundesliga    five matches of the German Bundesliga, 1.8 GB

What is already there is not downloaded again, and a download that was interrupted goes on where it stopped. A
Bundesliga match is then packed into one small file of about 3 MB, data/raw/<match>.zip. Only that one is needed later.
"""
import os
import subprocess
import sys
import time

from prometheus.dfl_adapter import file_names, pack, unpack
from prometheus.matches import BUNDESLIGA, METRICA, is_here, paths

METRICA_SITE = "https://raw.githubusercontent.com/metrica-sports/sample-data/master/data"
DFL_SITE = "https://huggingface.co/datasets/pysport/idsse-data/resolve/main"
DFL_FOLDER = "data/raw/dfl"  # the large files
TRIES = 10  # a lost connection is tried again so often, from where it stopped
SILENT = 30  # seconds without any data: the connection is lost


def download(address, path):
    """Get one file, if it is not there yet."""
    if os.path.exists(path):
        return
    print(f"  {os.path.basename(path)}", flush=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    command = ["curl", "-L", "--fail", "-#", "--speed-limit", "1", "--speed-time", str(SILENT), "-C", "-",
               "-o", f"{path}.part", address]
    for _ in range(TRIES):
        try:
            failed = subprocess.run(command).returncode
        except FileNotFoundError:
            sys.exit("This needs the program curl. Windows, macOS and most Linux systems have it.")
        if not failed:
            os.replace(f"{path}.part", path)  # only a complete file gets its name
            return
        time.sleep(3)
    sys.exit("\nThe download was interrupted. Run the same command again: it goes on where it stopped.")


def get_metrica():
    for name in METRICA:
        print(f"{name}{': already here' if is_here(name) else ''}")
        for path in paths(name):
            download(f"{METRICA_SITE}/{name}/{os.path.basename(path)}", path)
    print("\nDone. The whole system runs with:  python main.py    and for the second match:  python main.py 2")


def get_bundesliga():
    for number, (name, title) in enumerate(BUNDESLIGA.items(), start=1):
        print(f"{name} ({number} of {len(BUNDESLIGA)}), {title}{': already here' if is_here(name) else ''}")
        if is_here(name):
            continue
        for file in file_names(name):
            download(f"{DFL_SITE}/{file}", f"{DFL_FOLDER}/{file}")
        print("  packing it, this takes some seconds...", flush=True)
        small, = paths(name)
        pack(DFL_FOLDER, name, small)
        match = unpack(small)
        print(f"  {small}: {os.path.getsize(small) / 1e6:.1f} MB, {match.clubs['home']} - {match.clubs['away']} "
              f"{match.result}, {sum(match.lengths.values()):,} frames")
    print(f"\nDone. The large files in {DFL_FOLDER} are not needed any more and can be deleted."
          f"\nThe whole system runs with, for example:  python main.py {next(iter(BUNDESLIGA))}")


if __name__ == "__main__":
    if sys.argv[1:] == ["bundesliga"]:
        get_bundesliga()
    elif sys.argv[1:]:
        sys.exit(__doc__)
    else:
        get_metrica()
