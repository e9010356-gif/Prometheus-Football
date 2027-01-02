"""What does the language model get, and what becomes of its answers? Whether they are true: test_checker.py"""
import pytest

from hand_made_facts import a_metric, another_formation, facts, moves, narrower
from hand_made_record import a_change, a_record, count, metric, players
from prometheus.checker import ANOTHER_WAY, NUMBERS, ORDINARY, words_of
from prometheus.teller import EXAMPLES, MOST, RULES, TOLD, TRIES, chosen, facts_of, minute_in_words, questions, tell, when_told
from prometheus.words import PLAIN


@pytest.mark.parametrize("period, minute, said", [
    (1, 0, "the 1st minute"), (1, 2, "the 2nd minute"), (1, 11, "the 11th minute"), (1, 23, "the 23rd minute"),
    (2, 0, "the 46th minute"), (2, 17.5, "the 62nd minute"), (2, 45, "the 90th minute"), (2, 47, "stoppage time"),
    (1, 46, "stoppage time of the first half")])
def test_a_minute_as_a_reporter_says_it(period, minute, said):
    assert minute_in_words(period, minute) == said


@pytest.mark.parametrize("more, said", [
    ({}, "in the 62nd minute"), ({"latest": 18}, "in the 62nd minute"),
    ({"earliest": 14, "latest": 18}, "around the 62nd minute"), ({"minute": 0, "earliest": 0, "latest": 0}, "at half-time"),
    ({"minute": 1, "earliest": 0, "latest": 3}, "around the 46th minute")])
def test_when_it_was(more, said):
    assert when_told(a_record(), a_change("players", "home", 17, players()) | more) == said


def test_what_the_model_gets():
    about = facts(moves(("back left", "middle", ""), names=["8 M. Karbownik"]), team="away", same_time=[
        "3 substitutions, away", "substitution, home"])
    assert about.sheet.splitlines() == [
        "Team: Zwei", "When: in the 62nd minute", "Score: Zwei is 0–1 behind",
        "What changes: Karbownik goes from the left of the defence into midfield.",
        "At the same time: Zwei makes three substitutions"]                           # and not what the other team does
    assert about.ready == ("In the 62nd minute Zwei is 0–1 behind. Karbownik goes from the left of the defence into midfield.")
    about = facts(a_metric("width", 40.0, 33.8), kind="team", earliest=8.5, latest=33.5, minute=16)
    assert about.sheet.splitlines() == [
        "Team: Eins", "When: around the 61st minute", "Score: Eins is 1–0 ahead",
        "What changes: Eins plays narrower. Without the ball it was 40 m wide before, and now 34 m."]
    assert "Score: Eins is level at 2–2" in facts(moves(("back", "middle", "")), score={"home": 2, "away": 2}).sheet.splitlines()
    assert narrower().sheet.splitlines() == [                                         # the score may change in such a long time
        "Team: Eins", "When: between the 51st minute and the 87th minute",
        "What changes: Eins plays narrower little by little. Without the ball it was 41 m wide before, and now 34 m."]
    assert another_formation(("middle", "back", ""), ("front", "back", ""), ("back", "middle", "")).sheet.splitlines()[2:] == [
        "Score: Eins is 1–0 ahead", "What changes: Eins stands in another way from now on. Van Berg goes from midfield into the "
        "defence, and two teammates move, too."]


def test_without_clubs():
    record = a_record() | {"clubs": None}
    about = facts_of(record, a_change("players", "away", 17, moves(("back", "front", ""), names=["24"])))
    assert about.ready == "In the 62nd minute the away team is 0–1 behind. Number 24 goes from the defence into the attack."


def test_what_it_does_not_get():
    team = metric() | {"metric": "line_opp_gap"}
    assert facts(team, team, kind="both", team="both", farther=True) is None
    assert facts(count(), kind="team") is None                                        # nobody knows what exactly has changed
    assert facts(moves(("back", "middle", ""), ("middle", "back", ""), names=["3 A. Ott", "4 B. Ott"])) is None


def test_every_metric_has_a_sentence():
    assert {*TOLD} == {*PLAIN} and all("{}" in said for said in TOLD.values())
    assert len(NUMBERS) == 12                                                         # a team has eleven players


def test_the_examples_keep_the_rules():
    # A model does what the examples do, more than what the rules say.
    assert "Never say why" in RULES and len(EXAMPLES) == 4
    for sheet, answer in EXAMPLES:
        words, known = {*words_of(answer)}, {*words_of(sheet)} | ORDINARY | {*ANOTHER_WAY.split()} | {"substitutes"}
        assert len(words_of(answer)) <= 40 and words <= known, words - known


# ---------------------------------------------------------------- the story of a match

class Parrot:
    """A model that gives these answers, one after the other."""

    def __init__(self, *answers):
        self.answers, self.asked = [*answers], []

    def ask(self, rules, examples, question, seed, freedom):
        assert rules == RULES and examples == EXAMPLES
        self.asked.append((question, seed, freedom))
        return self.answers.pop(0)


def test_a_wrong_answer_gets_another_try():
    record = a_record() | {"changes": [a_change("players", "home", 17, moves(("back", "front", "")))]}
    right = "In the 62nd minute Eins is 1–0 ahead.\n  Van Berg goes into the attack."
    parrot = Parrot("He is tired.", "In the 62nd minute van Berg scores.", right)
    told, = tell(record, parrot)
    assert told.number == 1 and told.by_model and told.text == " ".join(right.split())
    sheet = facts_of(record, record["changes"][0]).sheet
    assert parrot.asked == [(sheet, seed, freedom) for seed, freedom in TRIES[:3]]
    assert [wrong is None for _, wrong in told.tries] == [False, False, True]


def test_after_the_last_try_it_is_told_in_ready_made_words():
    record = a_record()
    told = tell(record, Parrot(*["Nobody knows."] * (len(TRIES) * 2)))
    # The model does not get the first one: the team stands in another way, and nobody knows who has moved.
    assert [(one.number, one.by_model, len(one.tries)) for one in told] == [
        (1, False, 0), (2, False, len(TRIES)), (3, False, len(TRIES))]
    assert [one.text for one in told] == [
        "At half-time: Zwei stands in another way since half-time.",
        "Around the 65th minute Zwei is 0–1 behind, and it plays narrower. Without the ball it was 40 m wide before, and now 30 "
        "m.",
        "In the 70th minute Eins is 1–0 ahead. Van Berg goes from the defence into the left of the attack, and Tal goes from the "
        "defence into the left of the attack."]
    assert questions(record)[-3:] == ["", *(facts_of(record, change).sheet for change in record["changes"][1:])]


def test_only_the_clearest_changes_are_told():
    def one(clear, confidence="high"):
        return a_change("players", "home", 17, moves(("back", "front", "")), clear=clear, confidence=confidence)
    changes = [one(1.1), one(9.0, "medium"), one(3.0), one(2.0), one(1.0), one(1.5), one(1.2)]
    assert chosen(changes) == [1, 3, 4, 6, 7] and len(chosen(changes)) == MOST
    assert chosen(changes[:4]) == [1, 2, 3, 4] and chosen(changes[4:] + changes[:2]) == [1, 2, 3, 4, 5]
    assert chosen(changes[:3]) == [1, 2, 3] and chosen([]) == []
