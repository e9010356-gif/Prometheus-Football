"""Get the language model that tells the report in plain words. This has to be done once:

    python get_model.py          Qwen3.5 4B, 3.0 GB
    python get_model.py gemma    Gemma 4 E2B, 3.1 GB: twice as fast, but it needs a second try more often

Everything goes into the folder models/, and nothing is installed. To get rid of it, delete this folder: the report also works
without a model. The model runs on this computer, without the internet, and nothing is sent to anybody.

What is already there is not downloaded again, and a download that was interrupted goes on where it stopped.
"""
import hashlib
import os
import platform
import sys
import tarfile
import zipfile

from get_data import download
from prometheus.language_model import FOLDER, MODELS, find_model

# The program that runs the model: llama.cpp (MIT License), the build of its stable version 1.0.0
BUILD = "b12359"
PROGRAM_SITE = f"https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}"
PROGRAMS = {  # (system, processor) -> its file there
    ("Windows", "x64"): "win-cpu-x64.zip", ("Windows", "arm64"): "win-cpu-arm64.zip",
    ("Darwin", "x64"): "macos-x64.tar.gz", ("Darwin", "arm64"): "macos-arm64.tar.gz",
    ("Linux", "x64"): "ubuntu-x64.tar.gz", ("Linux", "arm64"): "ubuntu-arm64.tar.gz"}


def this_computer():
    """("Windows", "x64")"""
    return platform.system(), "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"


def get_program():
    """Download the program for this computer and unpack it."""
    folder = f"{FOLDER}/llama.cpp-{BUILD}"
    if os.path.isdir(folder):
        return
    if this_computer() not in PROGRAMS:
        sys.exit(f"llama.cpp has no ready-made program for {' '.join(this_computer())}")
    file = f"{FOLDER}/llama-{BUILD}-bin-{PROGRAMS[this_computer()]}"
    download(f"{PROGRAM_SITE}/{os.path.basename(file)}", file)
    unpacked = f"{folder}.part"
    if file.endswith(".zip"):
        with zipfile.ZipFile(file) as archive:
            archive.extractall(unpacked)
    else:
        with tarfile.open(file) as archive:
            archive.extractall(unpacked, filter="data")
    os.replace(unpacked, folder)  # only a complete one gets its name
    os.remove(file)


def get_model(name):
    """Download a model, and make sure that it is the right one and complete."""
    model = MODELS[name]
    path = f"{FOLDER}/{os.path.basename(model.address)}"
    if os.path.exists(path):
        return
    download(model.address, path)
    print("  checking it, this takes some seconds...", flush=True)
    found = hashlib.sha256()
    with open(path, "rb") as file:
        while block := file.read(1 << 20):
            found.update(block)
    if found.hexdigest() != model.sha256:
        os.replace(path, f"{path}.wrong")
        sys.exit(f"This is not the file that was expected, so it is not used: {path}.wrong\n"
                 "Perhaps the download went wrong. Delete it and run the same command again.")


if __name__ == "__main__":
    wanted = sys.argv[1].lower() if len(sys.argv) > 1 else next(iter(MODELS))
    if wanted not in MODELS:
        sys.exit(__doc__)
    print(f"{MODELS[wanted].title}, {MODELS[wanted].size}")
    get_program()
    get_model(wanted)
    print(f"\nDone. {' and '.join(find_model() or ['Nothing'])} are here. The report uses them from now on: python report.py")
