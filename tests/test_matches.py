"""Matches by name, and the script that downloads them (without the internet)."""
import subprocess

import pytest

import dfl_files
import get_data
from prometheus import matches
from prometheus.dfl_adapter import file_names
from prometheus.schema import validate, validate_events


@pytest.fixture
def empty_folder(tmp_path, monkeypatch):
    """A project folder without any data."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


def put(path, text="x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_a_match_has_a_short_name(empty_folder):
    for path in matches.paths("Sample_Game_2"):
        put(empty_folder / path)
    assert matches.find("2") == matches.find("sample_game_2") == "Sample_Game_2"


def test_the_name_of_a_match_needs_no_files(empty_folder):  # report.py only reads the record of a match
    assert matches.full_name("2") == "Sample_Game_2" and matches.full_name("j03wpy") == "J03WPY"
    with pytest.raises(ValueError, match="There is no match '7'"):
        matches.full_name("7")


def test_a_match_that_is_not_here_says_how_to_get_it(empty_folder):
    with pytest.raises(FileNotFoundError, match=r"python get_data.py$"):
        matches.find("1")
    with pytest.raises(FileNotFoundError, match=r"python get_data.py bundesliga$"):
        matches.find("j03woh")
    with pytest.raises(ValueError, match="There is no match '7'"):
        matches.find("7")


def test_the_last_test_stays_closed():
    # Köln - Bayern and Bochum - Leverkusen are only looked at once, right before the release.
    assert not {"J03WMX", "J03WN1"} & {*matches.BUNDESLIGA, *matches.METRICA}


@pytest.fixture
def fake_internet(monkeypatch):
    """Instead of curl: writes the small DFL files of the tests, and remembers what was asked for."""
    asked = []

    def curl(command):
        address, path = command[-1], command[command.index("-o") + 1]
        asked.append(address)
        texts = dict(zip(file_names("J03WOH"), (dfl_files.INFORMATION, dfl_files.events(), dfl_files.positions())))
        with open(path, "w", encoding="utf-8") as file:
            file.write(texts.get(address.rsplit("/", 1)[1], "x"))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(get_data.subprocess, "run", curl)
    return asked


def test_only_what_is_missing_is_downloaded(empty_folder, fake_internet):
    there = empty_folder / matches.paths("Sample_Game_1")[0]
    put(there, "already here")
    get_data.get_metrica()
    assert len(fake_internet) == 5 and there.read_text(encoding="utf-8") == "already here"
    assert fake_internet[0] == ("https://raw.githubusercontent.com/metrica-sports/sample-data/master/data/"
                                "Sample_Game_1/Sample_Game_1_RawTrackingData_Away_Team.csv")
    get_data.get_metrica()
    assert len(fake_internet) == 5


def test_a_bundesliga_match_becomes_one_small_file(empty_folder, fake_internet, monkeypatch, capsys):
    monkeypatch.setattr(get_data, "BUNDESLIGA", {"J03WOH": "a match"})
    get_data.get_bundesliga()
    assert [address.rsplit("/", 1)[1] for address in fake_internet] == file_names("J03WOH")
    assert "Fortuna Düsseldorf - Gäste 1:0, 350 frames" in capsys.readouterr().out
    match = matches.load("J03WOH")
    assert validate(match.positions) and validate_events(match.events)
    assert match.clubs["home"] == "Fortuna Düsseldorf" and not match.exact
    for file in file_names("J03WOH"):  # the large files may be deleted then
        (empty_folder / get_data.DFL_FOLDER / file).unlink()
    get_data.get_bundesliga()
    assert len(fake_internet) == 3  # not again


@pytest.mark.parametrize("breaks, arrives", [(3, True), (get_data.TRIES, False)])
def test_a_lost_connection_is_tried_again(empty_folder, monkeypatch, breaks, arrives):
    part, tries = empty_folder / "data" / "raw" / "a.csv.part", []

    def curl(command):
        assert command[command.index("-C") + 1] == "-"  # go on where it stopped
        put(part, "half of it")
        tries.append(command)
        return subprocess.CompletedProcess(command, 18 if len(tries) <= breaks else 0)

    monkeypatch.setattr(get_data.subprocess, "run", curl)
    monkeypatch.setattr(get_data.time, "sleep", lambda seconds: None)
    if arrives:
        get_data.download("https://example.org/a.csv", "data/raw/a.csv")
    else:
        with pytest.raises(SystemExit, match="goes on where it stopped"):
            get_data.download("https://example.org/a.csv", "data/raw/a.csv")
    assert len(tries) == min(breaks + 1, get_data.TRIES)
    assert (empty_folder / "data" / "raw" / "a.csv").exists() == arrives and part.exists() != arrives
