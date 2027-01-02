"""Is the program of a language model started, asked and stopped in the right way? It is a fake one (fake_llama.py)."""
import hashlib
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

import pytest

import get_model
from prometheus import language_model
from prometheus.language_model import MODELS, PROGRAM, LanguageModel, Model, find_model, title_of

FAKE = [sys.executable, str(Path(__file__).with_name("fake_llama.py"))]


def test_a_question_goes_to_the_model_with_rules_and_examples():
    with LanguageModel(FAKE, "some/folder/a model.gguf") as model:
        assert model.title == "a model"
        assert model.ask("be short", [("one?", "1"), ("two?", "2")], "thrée?", seed=7, freedom=0.5) == (
            "/v1/chat/completions system: be short / user: one? / assistant: 1 / user: two? / assistant: 2 / user: thrée? "
            "/ seed 7, freedom 0.5")
        assert model.address.startswith("http://127.0.0.1:")                     # only this computer can reach it
    assert model.running.poll() is not None                                      # it does not go on after us
    with pytest.raises(OSError):  # refused or reset: that depends on the moment
        urllib.request.urlopen(f"{model.address}/health", timeout=5)


def test_it_also_stops_when_something_goes_wrong():
    with pytest.raises(KeyError):
        with LanguageModel(FAKE, "model.gguf") as model:
            raise KeyError
    assert model.running.poll() is not None


def test_an_answer_that_breaks_off():
    with LanguageModel(FAKE, "falls asleep.gguf") as model, pytest.raises((RuntimeError, OSError)):  # report.py knows both
        model.ask("be short", [], "one?")


def test_a_model_that_cannot_be_loaded():
    with pytest.raises(RuntimeError, match="stopped at once .code 3.*python get_model.py"):
        LanguageModel(FAKE, "broken.gguf")


def test_a_model_that_does_not_get_ready(monkeypatch):
    started, start = [], language_model.subprocess.Popen

    def and_remember(*command, **more):
        started.append(start(*command, **more))
        return started[-1]

    monkeypatch.setattr(language_model.subprocess, "Popen", and_remember)
    monkeypatch.setattr(language_model, "LONGEST", 1)
    begin = time.monotonic()
    with pytest.raises(RuntimeError, match="was not ready after 1 s"):
        LanguageModel(FAKE, "slow.gguf")
    assert started[0].poll() is not None and time.monotonic() - begin < 8        # it does not stay, and it is stopped at once


def test_windows_without_a_part_that_the_program_needs(monkeypatch):
    monkeypatch.setattr(language_model, "NOT_FOUND", 3)                          # the code of Windows does not fit on Linux
    with pytest.raises(RuntimeError, match="Windows misses a part.*aka.ms"):
        LanguageModel(FAKE, "broken.gguf")


def test_both_files_have_to_be_here(tmp_path):
    assert find_model(tmp_path / "nothing") is None
    (tmp_path / "b.gguf").touch()
    assert find_model(tmp_path) is None
    (tmp_path / "llama" / "bin").mkdir(parents=True)
    (tmp_path / "llama" / "bin" / PROGRAM).touch()
    (tmp_path / "a.gguf").touch()
    assert find_model(tmp_path) == (str(tmp_path / "llama" / "bin" / PROGRAM), str(tmp_path / "a.gguf"))


def test_the_name_of_a_model():
    assert title_of("models/Qwen_Qwen3.5-4B-Q4_K_M.gguf") == "Qwen3.5 4B" and title_of("models/mine.gguf") == "mine"


# ---------------------------------------------------------------- get_model.py

@pytest.fixture
def the_internet(monkeypatch, tmp_path):
    """Everything that can be downloaded: {address: bytes}. Returns also the addresses that were asked for."""
    monkeypatch.chdir(tmp_path)
    there, asked = {}, []

    def download(address, path):
        asked.append(address)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(there[address])

    monkeypatch.setattr(get_model, "download", download)
    return there, asked


def packed(path, as_zip):
    """The program in an archive, as llama.cpp publishes it: on Windows without a folder, elsewhere in one."""
    inside = path.with_name(PROGRAM)
    inside.write_text("the program")
    if as_zip:
        with zipfile.ZipFile(path, "w") as archive:
            archive.write(inside, PROGRAM)
    else:
        with tarfile.open(path, "w:gz") as archive:
            archive.add(inside, f"llama-b1/{PROGRAM}")
    inside.unlink()
    return path.read_bytes()


@pytest.mark.parametrize("computer, file", [(("Windows", "x64"), "win-cpu-x64.zip"), (("Linux", "arm64"), "ubuntu-arm64.tar.gz")])
def test_the_program_and_the_model_are_downloaded_once(the_internet, monkeypatch, tmp_path, computer, file):
    there, asked = the_internet
    program = f"{get_model.PROGRAM_SITE}/llama-{get_model.BUILD}-bin-{file}"
    there |= {program: packed(tmp_path / "archive", file.endswith("zip")), "https://x/y/tiny.gguf": b"a model"}
    monkeypatch.setattr(get_model, "this_computer", lambda: computer)
    monkeypatch.setitem(MODELS, "tiny", Model("Tiny", "7 bytes", "https://x/y/tiny.gguf", hashlib.sha256(b"a model").hexdigest()))
    for _ in range(2):
        get_model.get_program()
        get_model.get_model("tiny")
        assert asked == [program, "https://x/y/tiny.gguf"]
    here = find_model()
    assert [Path(path).read_bytes() for path in here] == [b"the program", b"a model"]
    assert {path.name for path in Path("models").iterdir()} == {f"llama.cpp-{get_model.BUILD}", "tiny.gguf"}  # no archive


def test_another_file_than_the_expected_one_is_not_used(the_internet, monkeypatch):
    there, _ = the_internet
    there["https://x/tiny.gguf"] = b"something else"
    monkeypatch.setitem(MODELS, "tiny", Model("Tiny", "7 bytes", "https://x/tiny.gguf", hashlib.sha256(b"a model").hexdigest()))
    with pytest.raises(SystemExit, match="not the file that was expected"):
        get_model.get_model("tiny")
    assert not list(Path("models").glob("*.gguf"))


def test_every_model_says_where_it_comes_from():
    for model in MODELS.values():
        assert model.address.startswith("https://huggingface.co/") and model.address.endswith(".gguf") and len(model.sha256) == 64
