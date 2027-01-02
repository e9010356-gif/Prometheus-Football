"""Does Python use the engine of this folder?"""
import os
import subprocess
import sys
from pathlib import Path

import prometheus


def use_it(folder):
    """Import the engine in this folder: (did it work?, what was said)."""
    here = os.environ | {"PYTHONPATH": str(Path(prometheus.__file__).parents[1])}
    done = subprocess.run([sys.executable, "-c", "import prometheus.words"], cwd=folder, env=here, capture_output=True, text=True)
    return done.returncode == 0, done.stderr


def test_it_says_when_there_are_two_copies_of_the_project(tmp_path):
    (tmp_path / "src/prometheus").mkdir(parents=True)                             # a second one, and Python knows the first one
    worked, said = use_it(tmp_path)
    assert not worked and "uses the engine of another folder" in said and "pip install --no-deps -e ." in said
    assert use_it(tmp_path / "src") == (True, "") and use_it(Path(prometheus.__file__).parents[2]) == (True, "")
