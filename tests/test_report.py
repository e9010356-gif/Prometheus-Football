"""report.py: the pictures, the page, and the language model when there is one."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

import report
from hand_made_record import a_record
from prometheus import teller
from prometheus.record import save_record

@pytest.fixture
def record(monkeypatch, tmp_path):
    """The record of a match, where report.py looks for it. There is no match here, no data and no language model."""
    monkeypatch.chdir(tmp_path)
    save_record("reports/J03WPY.json", a_record())
    return a_record()


def test_the_program_only_needs_the_record(record, capsys):
    folder = Path("reports/J03WPY")
    folder.mkdir()
    for old in ("7a.png", "12c.png", "mine.png", "7a.txt"):                      # the first two come from an earlier record
        (folder / old).write_text("old")
    report.main("j03wpy")
    assert sorted(path.name for path in folder.iterdir()) == ["1a.png", "2a.png", "3a.png", "3b.png", "7a.txt", "mine.png"]
    assert capsys.readouterr().out.splitlines() == [
        "FC Eins - SV Zwei, 2 January 2027: what changes, in pictures",
        "  reports/J03WPY/1a.png  SV Zwei stands in another way since half-time",
        "  reports/J03WPY/2a.png  SV Zwei: width 40.0 m -> 30.0 m without the ball",
        "  reports/J03WPY/3a.png  FC Eins: 2 players go to another place",
        "  reports/J03WPY/3b.png  FC Eins is not as usual from 30:00 to 36:00",
        "No language model is here, so nobody tells the page in plain words. This command gets one: python get_model.py",
        "The report, one page with everything inside: reports/J03WPY.html"]
    page = Path("reports/J03WPY.html").read_text(encoding="utf-8")
    assert page.count("data:image/png;base64,iVBOR") == 4 and "In plain words" not in page
    assert 'alt="SV Zwei: width 40.0 m → 30.0 m without the ball. ' in page
    assert not plt.get_fignums()                                                 # nothing stays in memory


def test_the_program_says_what_is_wrong(record, capsys):
    with pytest.raises(FileNotFoundError, match="Nobody has looked at J03WQQ yet.*python main.py J03WQQ"):
        report.main("J03WQQ")
    save_record("reports/J03WPY.json", record | {"changes": []})
    report.main("J03WPY")
    assert capsys.readouterr().out.splitlines() == [
        "FC Eins - SV Zwei, 2 January 2027: nothing changes", "The report, one page with everything inside: reports/J03WPY.html"]
    path = Path("reports/J03WPY.json")
    path.write_text(path.read_text(encoding="utf-8").replace('"version": 2', '"version": 1'), encoding="utf-8")
    with pytest.raises(ValueError, match="format 1, but this program reads format 2.*python main.py J03WPY"):
        report.main("J03WPY")
    with pytest.raises(ValueError, match="There is no match 'J03WMX'"):           # that one stays closed
        report.main("J03WMX")


# ---------------------------------------------------------------- with a language model

class OneSentence:
    """A model that always says the same. It is right about the second change of the record, and wrong about the third."""
    asked = []

    def __init__(self, program, path):
        assert (program, path) == ("the program", "models/tiny.gguf")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def ask(self, rules, examples, question, seed, freedom):
        self.asked.append(question)
        return "Around the 65th minute Zwei is 0–1 behind and plays narrower."


@pytest.fixture
def model(monkeypatch):
    OneSentence.asked.clear()
    monkeypatch.setattr(report, "find_model", lambda: ("the program", "models/tiny.gguf"))
    monkeypatch.setattr(report, "LanguageModel", OneSentence)
    return OneSentence


def test_the_model_tells_the_page(record, model, capsys):
    report.main("J03WPY")
    lines = capsys.readouterr().out.splitlines()
    assert lines[5:] == [
        "tiny tells it in plain words. This may take a few minutes...",
        "  1: At half-time: Zwei stands in another way since half-time.  (ready-made words)",
        "  2: Around the 65th minute Zwei is 0–1 behind and plays narrower.",
        "  3: In the 70th minute Eins is 1–0 ahead. Van Berg goes from the defence into the left of the attack, and Tal goes "
        "from the defence into the left of the attack.  (ready-made words)",
        "The report, one page with everything inside: reports/J03WPY.html"]
    page = Path("reports/J03WPY.html").read_text(encoding="utf-8")
    assert "In plain words" in page and "on this computer (tiny)" in page and "plays narrower.&nbsp;<a" in page
    # What it has told, and what it got wrong, can be read again.
    told = json.loads(Path("reports/J03WPY.told.json").read_text(encoding="utf-8"))
    assert told["model"] == "tiny" and [one["by_model"] for one in told["story"]] == [False, True, False]
    assert told["story"][2]["tries"][0] == ["Around the 65th minute Zwei is 0–1 behind and plays narrower.",
                                            'the facts do not say "65th"']


def test_the_same_question_is_not_asked_twice(record, model, monkeypatch):
    report.main("J03WPY")
    page, asked = Path("reports/J03WPY.html").read_bytes(), len(model.asked)
    report.main("J03WPY")
    assert len(model.asked) == asked and Path("reports/J03WPY.html").read_bytes() == page
    record["changes"][1]["minute"] = 21                                           # now it gets something else
    save_record("reports/J03WPY.json", record)
    report.main("J03WPY")
    assert len(model.asked) > asked
    for what in ((report, "title_of", lambda path: "another model"), (teller, "RULES", "Now there are other rules.")):
        asked = len(model.asked)
        monkeypatch.setattr(*what)
        report.main("J03WPY")
        assert len(model.asked) > asked


def test_the_page_can_also_go_without_the_model(record, model, capsys):
    def page(*words):
        report.main(*report.wishes(words))
        return Path("reports/J03WPY.html").read_text(encoding="utf-8")
    told, asked = page("J03WPY"), len(model.asked)
    for words in (("J03WPY", "--no-llm"), ("--no-llm", "J03WPY")):
        assert "In plain words" in told and "In plain words" not in page(*words)
        assert "Zwei plays narrower: 40 m wide before" in page(*words)            # the list is always there
    assert page("J03WPY") == told and len(model.asked) == asked                   # what it has told is not forgotten
    assert report.wishes([]) == ("1", True)
    with pytest.raises(SystemExit):                                               # not the page with the model, without a word
        report.wishes(["J03WPY", "--no-lm"])
    assert "--no-lm" in capsys.readouterr().err


def test_what_was_told_before_is_read_again(record, model):
    # A later version of the checker may find a mistake that an earlier one has let through.
    report.main("J03WPY")
    path, asked = Path("reports/J03WPY.told.json"), len(model.asked)
    told = path.read_text(encoding="utf-8").replace("behind and plays narrower", "behind and plays wider")
    path.write_text(told, encoding="utf-8")
    report.main("J03WPY")
    assert len(model.asked) > asked and "plays wider" not in Path("reports/J03WPY.html").read_text(encoding="utf-8")


def test_a_model_that_does_not_work_does_not_stop_the_report(record, model, monkeypatch, capsys):
    def broken(*_):
        raise RuntimeError("the file is not complete")
    monkeypatch.setattr(report, "LanguageModel", broken)
    report.main("J03WPY")
    lines = capsys.readouterr().out.splitlines()
    assert lines[6] == "  It did not work, so the page goes without them: the file is not complete"
    assert "In plain words" not in Path("reports/J03WPY.html").read_text(encoding="utf-8")
    assert not Path("reports/J03WPY.told.json").exists()                          # it is asked again the next time


def test_when_nothing_changes_nobody_is_asked(record, model):
    save_record("reports/J03WPY.json", record | {"changes": []})
    report.main("J03WPY")
    assert not model.asked
