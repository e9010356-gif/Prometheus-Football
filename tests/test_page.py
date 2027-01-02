"""Does the page say what the record says, and nothing else? And is it one file that needs nothing from anywhere?"""
import base64
from html.parser import HTMLParser

import pytest

from hand_made_record import a_change, a_record, metric, players
from prometheus.page import APART, lanes, make_page
from prometheus.teller import Told

ALONE = {"meta", "img", "br"}  # they have no end


class Page(HTMLParser):
    """A page as a list of elements: {"tag", "text": everything inside, and all its attributes}."""

    def __init__(self, page):
        super().__init__()
        self.all, self.open = [], []
        self.feed(page)
        self.close()
        assert not self.open, f"never closed: {[one['tag'] for one in self.open]}"

    def handle_starttag(self, tag, attributes):
        self.all.append({"tag": tag, "text": "", **dict(attributes)})
        if tag not in ALONE:
            self.open.append(self.all[-1])

    def handle_endtag(self, tag):
        assert self.open.pop()["tag"] == tag

    def handle_data(self, text):
        for one in self.open:
            one["text"] += text

    def find(self, tag, kind=None):
        return [one for one in self.all if one["tag"] == tag and (kind is None or kind in one.get("class", "").split())]

    def text(self, tag, kind=None):
        return [" ".join(one["text"].split()) for one in self.find(tag, kind)]


@pytest.fixture
def record():
    return a_record()


def drawn(record):
    """Two pictures of every change. What is in them does not matter here."""
    return [(number, f"{number}{one}".encode(), f"picture {one} of change {number}")
            for number in range(1, len(record["changes"]) + 1) for one in "ab"]


def read(record, *story):
    return Page(make_page(record, drawn(record), *story))


def test_the_whole_page(record):
    page = read(record)
    assert page.text("title") == ["FC Eins 1–0 SV Zwei: what changes"] and page.text("h1") == ["FC Eins 1–0 SV Zwei"]
    assert page.text("p", "soft")[0] == "2 January 2027"
    assert page.text("h2") == ["3 changes", "The evidence", "What this page does not know"]
    # Every change is a flag in the match, a line in the list and a part of the evidence. All of them have the same number.
    flags = page.find("a", "flag")
    assert [(one["text"], one["href"]) for one in flags] == [
        (str(number), f"#change-{number}") for number in (3, 1, 2, 1, 2, 3, 1, 2, 3)]           # the home team stands above
    assert [one["id"] for one in page.find("article")] == ["change-1", "change-2", "change-3"]
    assert page.text("li") == [
        "1half-timeZwei stands in another way since half-time.",
        "2about 65'Zwei plays narrower: 40 m wide before, 30 m after, without the ball.",
        "370'Eins: van Berg (5) goes from the defence into the left of the attack, and Tal (31) goes from the defence into the "
        "left of the attack."]
    # All pictures are inside, and somebody who cannot see them gets their words.
    pictures = page.find("img")
    assert [(base64.b64decode(one["src"].removeprefix("data:image/png;base64,")), one["alt"]) for one in pictures] == [
        (png, words) for _, png, words in drawn(record)]


def test_nothing_comes_from_anywhere_else(record):
    page = read(record)
    assert not page.find("script") and not page.find("link") and not page.find("iframe")
    style, = page.text("style")
    assert "url(" not in style and "@import" not in style
    assert [one["href"] for one in page.find("a") if not one["href"].startswith("#")] == [
        "https://github.com/e9010356-gif/Prometheus-Football"]


def test_the_evidence_of_a_change(record):
    record["changes"][2]["after"] = {"play": 12.6, "shots": {"home": 4, "away": 5}, "balls_won": {"home": 6, "away": 7}}
    first, second, third = read(record).text("article")
    assert "At half-time, at 1–0. Confidence high. At the same time: substitution for SV Zwei (14 K for 10 J). During the " \
           "match it would be known at 85'." in first
    assert "Second half, 20:00 (possible from 18:00 to 23:00), suddenly, at 1–0. Confidence high." in second
    assert "With the ball: 50 m wide before, 45 m after." in second
    assert "before, in 10 min of playafter, in 13 min Shots, FC Eins14 Shots, SV Zwei05 Balls won, FC Eins26 Balls won, SV " \
           "Zwei37 This comes after the change. That does not prove that it comes from it." in third


@pytest.mark.parametrize("more, said", [
    ({"unseen_since": 12}, "Or before that: in the first half nobody could have seen it after 12:00"),
    ({"unseen_since": 0}, "Or before that: in the first half nobody could have seen it"),
    ({"known": None}, "Confidence high. At the same time")])
def test_what_else_is_said_about_a_change(record, more, said):
    record["changes"][0] |= more
    first = read(record).text("article")[0]
    assert said in first and ("it would be known" in first) == (more.get("known", 1) is not None)


def test_the_clock(record):
    page = read(record)
    # The first half is the left half of the pitch, whatever its length is: 30:00 of 45.5 minutes, and 5:12 of 47.9.
    goals = [(one["text"], one["style"]) for one in page.find("span") if "–" in one["text"] and "top" in one.get("style", "")]
    assert goals == [("0–0", "left:32.97%;top:-0.0rem"), ("1–0", "left:55.43%;top:-0.0rem")]
    events = page.find("span", "event")
    assert [(one["text"], one["class"], one["title"]) for one in events] == [
        ("▲", "event away", "substitution"), ("■", "event away", "red_card")]                 # and no yellow card
    assert "▲ = substitution. ■ = red card. Hatched = no decision" in page.text("figcaption")[0]
    assert page.text("div", "minutes") == ["0'15'30'60'75'90'half-time"]
    unseen = [one["style"] for one in page.find("div", "unseen")]
    assert unseen == ["left:0.0%;width:5.49%", "left:43.96%;width:6.04%", "left:50.0%;width:5.22%", "left:91.75%;width:8.25%"]
    assert page.find("div", "maybe")[0]["style"].startswith("left:68.79%;width:5.22%")          # from 18:00 to 23:00
    for seen, rest in (([0, 47.9], []), (None, ["left:50.0%;width:50.0%"])):                     # all of it, and nothing
        record["halves"][1] |= {"would_see": {"team": seen, "home": seen, "away": seen}}
        assert [one["style"] for one in read(record).find("div", "unseen")] == [*unseen[:2], *rest]


@pytest.mark.parametrize("places, rows", [
    ([], []), ([1, 50, 90], [0, 0, 0]), ([10, 12, 14, 30], [0, 1, 2, 0]), ([10, 12, 20, 22], [0, 1, 0, 1]),
    ([10, 10 + APART], [0, 0]), ([10, 9.9 + APART], [0, 1])])
def test_marks_do_not_lie_on_each_other(places, rows):
    assert lanes(places, APART) == rows


def test_many_changes_at_the_same_time(record):
    record["changes"] = [a_change("players", "home", minute, players()) for minute in (20, 21, 22, 46)]
    flags = read(record).find("a", "flag")[:4]
    assert len({one["style"] for one in flags}) == 4 and len({one["style"].split("top:")[1] for one in flags[:3]}) == 3
    assert ["west" in one["class"] for one in flags] == [False, False, False, True]             # it stays on the page


def test_a_white_flag_is_less_sure(record):
    record["changes"][1]["confidence"] = "medium"
    flags = read(record).find("a", "flag")
    assert {one["text"] for one in flags if "medium" in one["class"].split()} == {"2"}


def test_names_cannot_break_the_page(record):
    record["clubs"] = {"home": 'A & B <b>"FC"</b>', "away": "<script>"}
    page = read(record)
    assert not page.find("script") and page.text("h1") == ['A & B <b>"FC"</b> 1–0 <script>']


def test_without_any_change(record):
    page = read(record | {"changes": []})
    assert page.text("h2") == ["No change", "What this page does not know"]
    assert not page.find("a", "flag") and "Every flag" not in page.text("figcaption")[0]


def test_only_the_first_half(record):
    record["halves"], record["changes"] = record["halves"][:1], [a_change("team", "away", 20, metric(), period=1)]
    record["events"] = record["events"][:1]
    page = read(record)
    assert page.text("p", "soft")[0] == "2 January 2027, first half only" and page.find("div", "later")
    assert page.text("div", "minutes") == ["0'15'30'half-time"] and "▲" not in page.text("figcaption")[0]
    assert page.find("a", "flag")[0]["style"].startswith("left:21.98%")                         # 20:00 of 45.5 minutes


def test_without_the_names_of_the_clubs(record):
    page = read(record | {"clubs": None, "source": ""})
    assert page.text("h1") == ["Home team 1–0 Away team"] and page.text("p", "soft")[0] == "FC Eins - SV Zwei, 2 January 2027"
    assert "Data:" not in page.text("footer")[0]


def test_what_it_does_not_know(record):
    page = read(record)
    table = page.find("table")[-1]["text"]
    assert [line for line in table.split("\n") if line] == [
        "First halfSecond half", "A team drops back by 5 m5' to 40'50' to 85'",
        "A player of FC Eins goes 15 m somewhere else5' to 40'50' to 85'",
        "A player of SV Zwei goes 15 m somewhere elseno decisionno decision",
        "Everybody is in view20 of 20 min of play20 of 20 min of play"]
    assert "1 in 20 has something in it anyway, and 1 in 350 something with high confidence" in page.text("p")[-2]
    record["halves"][1]["would_see"]["team"] = [0, 40]
    assert "half-time to 85'" in read(record).find("table")[-1]["text"]


# ---------------------------------------------------------------- the story

def test_the_story_is_set_apart_from_the_evidence(record):
    story = [Told(1, "At half-time: ready & made.", False), Told(3, "He goes <up>.", True)]
    for told, wrong in ((story, "1 of these 2 changes right, so it is told"),
                        ([*story, Told(2, "", False)], "2 of these 3 changes right, so they are told")):
        assert f"It did not get {wrong} in ready-made words." in read(record, told, "Tiny 1").text("section", "story")[0]
    page = read(record, story, "Tiny 1")
    assert page.text("h2")[0] == "In plain words"                                               # before everything that it says
    told, notes = page.text("section", "story")[0].split("Told by")
    assert told.replace("\xa0", " ") == "In plain words At half-time: ready & made. 1 He goes <up>. 3 "
    assert "(Tiny 1), and not by a person" in notes and notes.endswith("1 more change is only in the list.")


def test_no_story_without_a_sentence_of_the_model(record):
    for story in ([], [Told(1, "Ready-made words.", False)]):
        page = read(record, story, "Tiny 1")
        assert not page.find("section") and "Tiny" not in "".join(page.text("body"))
