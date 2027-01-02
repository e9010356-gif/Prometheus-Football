"""Does the checker let the true sentences through, and no other one?

Nobody can try all sentences that a language model may write. But most mistakes are of a few kinds: two numbers or two places
change their places, it is another team, something is added. So all of them are made here out of sentences that are true, for
every metric and for every way that a player can go.
"""
import itertools
import re

import pytest

from hand_made_facts import a_metric, another_formation, facts, moves, narrower
from prometheus.checker import GROWS, ORDINARY, SAYS, WAYS, problem, words_for, words_of
from prometheus.normal_profile import METRICS

LINES, SIDES = ("back", "middle", "front"), (" left", "", " right")
PLACES = [line + side for line in LINES for side in SIDES]
WAYS_TO_GO = [(old, new, f"from {old} to {new}, 20 m") for old, new in itertools.permutations(PLACES, 2)] + [
    (place, place, words) for place in ("back", "middle left", "front") for words in (
        "5 m to the left", "8 m to the right", "9 m up the pitch", "6 m back")]
TURNED = [("left", "right"), ("defence", "midfield"), ("defence", "attack"), ("midfield", "attack"), ("ahead", "behind"),
          ("level", "ahead"), ("before", "after"), (" up ", " back "), ("farther", "closer"), ("wider", "narrower"),
          ("longer", "shorter"), ("more", "less"), ("before, and now", "now, and before"), ("farther up", "farther back"),
          ("from", "into"), ("Without", "With"),
          ("spreads out", "moves closer together"), ("stands farther up", "drops back")]
UNCLEAR = [("the team's centre", "the centre"), ("the opponents' centre", "the centre"), ("opponents' centre", "opponents"),
           ("on average ", ""), ("it was", "the ball was"), ("there were", "the ball was"),
           *((f"{part} was", "team was") for part in ("back line", "goalkeeper", "ball", "nearest player"))]
ADDED = ["It is tired.", "This is a good idea.", "It wants to protect the lead.", "So it is safer.", "It does not work.",
         "The coach is happy.", "It scores a goal.", "It is the first time.", "Now it plays better."]


def swapped(text, one, other):
    """Every `one` becomes the other, and the other way round."""
    return re.sub(f"{re.escape(one)}|{re.escape(other)}", lambda found: other if found[0] == one else one, text)


def lies(text, about):
    """Sentences that are nearly the same, but wrong."""
    for one, other in TURNED:
        if "room between" not in text or one not in ("defence", "midfield"):  # between two places the order says nothing
            yield swapped(text, one, other)
    yield swapped(text, "Eins", "Zwei")
    yield re.sub(r"(\d)–(\d)", r"\2–\1", text)
    for number in {*re.findall(r"\d+", text)}:
        yield re.sub(rf"\b{number}", str(int(number) + 1), text)
    for number, _ in {*re.findall(r"(\d+(?:\.\d+)?)( m)\b", text)}:
        more = [f"by {number} m", f"for {number} minutes", f"{number} players", f"than {number} m"]
        more += [f"{number} m closer", f"{number} m farther", f"decreases {number} m"] if about.values else []
        yield from (re.sub(rf"\b{number} m\b", one, text) for one in more)
    if about.values:
        yield swapped(text, *(re.search(r"[\d.]+", value)[0] for value in about.values))
        yield from (text.replace(full, unclear) for full, unclear in UNCLEAR)
    for (one, _), (other, _) in itertools.combinations(about.moves, 2):
        yield swapped(text, one, other)
        yield text.replace(one, other)
    yield from (f"{text} {more}" for more in ADDED)
    yield text.replace(" goes ", " does not go ", 1).replace(" plays ", " does not play ", 1)
    _, _, minute = about.when.partition(" ")                                       # "in", "around", "at" or "between"
    yield text.replace(minute, "the 11th minute")
    yield re.sub(rf"\w+ {minute}", f"Before {minute}", text)


def check_all(every):
    """Every true sentence goes through, and no lie that is made of it. Returns how many lies there were."""
    count = 0
    for about in every:
        assert problem(about.ready, about) is None, about.ready
        for lie in {*lies(about.ready, about)} - {about.ready}:
            assert problem(lie, about), f"{lie}   [{about.ready}]"
            count += 1
    return count


def test_one_player_goes_somewhere():
    assert check_all(facts(moves(way)) for way in WAYS_TO_GO) > 1500


def test_two_players_go_somewhere():
    some = WAYS_TO_GO[::7]
    assert check_all(facts(moves(*two), minute=0, earliest=0, latest=0) for two in itertools.permutations(some, 2)) > 2500


@pytest.mark.parametrize("phase", ["with", "without"])
def test_a_team_plays_in_another_way(phase):
    values = {"hull_area": (900, 1200), "centroid_x": (-12.0, -5.0), "centroid_y": (-3.0, 4.0), "ball_distance": (5.3, 5.8)}
    every = [facts(a_metric(name, *order, phase), kind="team", **when) for name in METRICS
             for order in (values.get(name, (15.0, 24.0)), values.get(name, (15.0, 24.0))[::-1])
             for when in ({}, {"earliest": 10, "latest": 30}, {"period": 1, "minute": 46})]
    assert check_all(every) > 1500


def test_a_slow_change_and_another_formation():
    every = [narrower(), another_formation(*WAYS_TO_GO[10:13]),
             another_formation(*WAYS_TO_GO[20:25], same_time=["substitution, home"])]
    assert [one.ready for one in every[:2]] == [
        "Between the 51st minute and the 87th minute Eins plays narrower little by little. Without the ball it was 41 m wide "
        "before, and now 34 m.",
        "At half-time Eins is 1–0 ahead, and it stands in another way from now on. Van Berg goes from the defence into the left "
        "of midfield, and two teammates move, too."]
    assert check_all(every) > 60


# ---------------------------------------------------------------- the words of a real model

KARBOWNIK = facts(moves(("back left", "middle", ""), names=["8 M. Karbownik"]), team="away", same_time=["3 substitutions, away"])
NARROWER = facts(a_metric("width", 40.0, 33.8), kind="team", earliest=8.5, latest=33.5, minute=16)
TWO = facts(moves(("back", "front", ""), ("middle", "back", ""), names=["5 C. Klarer", "31 M. Sobottka"]), minute=44)
SHAPE = another_formation(("middle", "back right", ""), ("front", "middle", ""), ("back", "middle", ""))
NUMBER_12 = facts(moves(("middle", "middle", "9 m up the pitch"), names=["12"]), score={"home": 1, "away": 1})


def lines(text):
    """One sentence, or more, in every line."""
    return [line.strip() for line in text.strip().splitlines()]


@pytest.mark.parametrize("about, text", [(about, text) for about, texts in ((KARBOWNIK, """
    In the 62nd minute, with Zwei 0–1 behind, Karbownik moves from the left of the defence to midfield. Three substitutes come on.
    Zwei is 0-1 behind when three substitutes come on in the 62nd minute. Karbownik leaves the left of the defence for midfield.
    Trailing 0–1, Zwei makes three substitutions in the 62nd minute, and Karbownik moves up from left defence into midfield.
    At the 62-minute mark Zwei is 0–1 behind. Karbownik goes into midfield from the left of the defence.
    In the 62nd minute Zwei is 0–1 behind. Karbownik goes into midfield and leaves the left of the defence.
    Zwei is 0–1 behind in minute 62. Zwei’s Karbownik leaves the left of the defense. He is now in midfield.
    In the 62nd minute Zwei is 0–1 behind. Karbownik was in the left of the defence before, and now he is in midfield.
    In the 62nd minute Zwei, trailing 0–1, brings on three substitutes. Karbownik plays in midfield instead of the left defence.
    Karbownik takes up a new position in midfield in the 62nd minute. Previously he was in the left of Zwei's defence."""),
    (NARROWER, """
    Around the 61st minute, 1–0 ahead, Eins starts to play narrower. Without the ball it was 40 metres wide, now only 34 metres.
    Leading 1–0, Eins becomes narrower around the 61st minute: without the ball the team shrinks from 40 to 34 m wide.
    About the 61st minute Eins, 1–0 ahead, begins to play more compact.
    Around the 61st minute the width of Eins without the ball decreases from 40 m to 34 m. Meanwhile the team is 1–0 ahead.
    Around the 61st minute Eins is 1–0 ahead and plays more narrowly: 34 m wide without the ball, down from 40 m.
    Around the 61st minute Eins is only 34 m wide without the ball, compared to 40 m before.
    Around the 61st minute Eins is 34 m wide without the ball, previously 40 m.
    Around the 61st minute Eins is 1–0 ahead and plays narrower, 40 m to 34 m wide without the ball.
    Around the 61st minute Eins is 1–0 ahead and tightens. It is now 34 m wide without the ball, and it was 40 m before."""),
    (TWO, """
    In the 89th minute Eins moves Klarer up front from the defence, while Sobottka drops from midfield into the defence.
    Eins is 1–0 ahead in the 89th minute. Sobottka drops back into the defence, and Klarer leaves the defence for the attack.
    In the 89th minute Klarer leaves Eins's back line for the front line. Sobottka drops down from midfield into the defence."""),
    (SHAPE, """
    Leading 1–0 at half-time, Eins changes its formation. Van Berg drops into the right of the defence. Two teammates move, too.
    At half time Eins stands in a different way. Van Berg leaves midfield for the right of the defence. Two teammates also move.
    At half-time van Berg takes up a position in the right of the defence of Eins. Two team-mates move as well.
    """), (NUMBER_12, """
    In the 62nd minute Eins is level at 1–1. Player number 12 goes 9 m up the pitch.
    With the score level at 1–1, number 12 pushes up in the 62nd minute for Eins.""")) for text in lines(texts)])
def test_other_words_for_the_same(about, text):
    assert problem(text, about) is None


MOVES = "Karbownik goes from the left of the defence into midfield"


@pytest.mark.parametrize("said", lines("""
    Karbownik goes into the left of the defence from midfield
    Karbownik drops back into midfield
    Karbownik moves
    Karbownik goes from the left of the defence into the left of midfield
    Karbownik goes into midfield and the attack
    Karbownik was in midfield before, and now he is in the left of the defence
    Karbownik is now in the left of the defence, and before he was in midfield
    Karbownik is in the left of the defence and was in midfield
    MOVES as a forward
    MOVES to join the attack
    MOVES, and not into the attack
    MOVES or the attack
    MOVES, where he takes the ball
    MOVES, and makes a goal
    MOVES, and Zwei moves up
    Zwei moves up. MOVES
    The team moves up. MOVES
    MOVES. The team moves up, too
    Zwei is a different team now. MOVES
    Team: Zwei. MOVES
    MOVES. They now play in the attack
    MOVES, and three substitutes go into the attack
    MOVES, and three teammates go with him
    MOVES with three substitutes
    Karbownik comes on. MOVES
    Karbownik comes in. MOVES
    Three substitutes play for Karbownik. MOVES
    Karbownik and three substitutes come on. MOVES
    Three substitutes come on for Karbownik. MOVES
    Three substitutes come on with Karbownik. MOVES
    Three substitutes make him move. MOVES
    Karbownik joins the team. MOVES
    Karbownik takes the place of three substitutes. MOVES
    Karbownik plays behind the substitutes. MOVES
    MOVES, in the same role as before
    Three substitutes take Karbownik's place. MOVES
    Three substitutes come on instead of Karbownik. MOVES
    Zwei brings on Karbownik. MOVES
    Zwei brings Karbownik on. MOVES
    MOVES as three substitutes take his place
    Three substitutes make Karbownik go from the left of the defence into midfield
    Zwei goes 0–1 behind. MOVES
    Zwei takes the lead. MOVES
    Zwei comes from behind. MOVES
    It is 0–2. MOVES
    Karbownik makes way for three substitutes. MOVES
    Karbownik is the player of the match. MOVES
    Zwei plays for time. MOVES
    Karbownik leaves the pitch. MOVES
    Karbownik leaves. MOVES
    Karbownik changes sides. MOVES
    MOVES. He is another player now
    MOVES. It is another game now
    MOVES, and Zwei changes its formation
    MOVES, and three substitutes come on. Now in midfield
    Only MOVES
    MOVES, because Zwei is behind
    MOVES to stop the opponents
    MOVES, and Zwei plays better now
    Clever: MOVES
    What changes: MOVES
    MOVES for 62 minutes
    MOVES, 62 m away
    MOVES. He is number 8
    MOVES, and two substitutes come on"""))
def test_what_a_model_may_think_of(said):
    assert problem(f"In the 62nd minute Zwei is 0–1 behind. {MOVES}.", KARBOWNIK) is None
    assert problem(f"In the 62nd minute Zwei is 0–1 behind. {said.replace('MOVES', MOVES)}.", KARBOWNIK)


NUMBERS = "Without the ball it is 40 m wide before, and 34 m after"


@pytest.mark.parametrize("said", lines("""
    It is 40 m wide before, and 34 m after
    With the ball it is 40 m wide before, and 34 m after
    Without the ball it is 40 m wide
    Without the ball it is now 40 m wide, and it was 34 m before
    Without the ball it goes to 40 m from 34 m
    Without the ball it is 34 m wide, then 40 m
    Without the ball it was 34 m wide before
    Without the ball it is narrower by 34 m
    Without the ball it is 40 m long before, and 34 m after
    Without the ball it is 40 m wide before, and 35 m after
    NUMBERS, as it goes in the lead
    Without the ball it is 34 m narrower
    Without the ball it decreases 34 m
    Without the ball it is 34 m wide before, instead of 40 m
    Without the ball it is 40 m wide instead of 34 m
    Without the ball it is 40 m wide after, and 34 m
    NUMBERS. The substitutes are tighter
    NUMBERS. Two substitutions lead to this
    NUMBERS. This makes the team narrower
    NUMBERS, and also with the ball
    NUMBERS, narrower than the other team
    NUMBERS, so nobody gets through
    Two substitutes play narrower
    Now it plays wide
    It plays long"""))
def test_what_a_model_may_think_of_a_team(said):
    about = facts(a_metric("width", 40.0, 33.8), kind="team", earliest=8.5, latest=33.5, minute=16,
                  same_time=["2 substitutions, home"])
    begin = "Around the 61st minute Eins is 1–0 ahead and plays narrower."
    assert problem(f"{begin} {NUMBERS}.", about) is None and problem(f"{begin} {said.replace('NUMBERS', NUMBERS)}.", about)


def of_metric(name, was, now, phase, same_time=()):
    return facts(a_metric(name, was, now, phase), kind="team", same_time=[*same_time])


@pytest.mark.parametrize("about, said, unclear", [  # all of this is from real models, and a part of it would mislead a coach
    (of_metric("line_height", 31, 40, "with"), "The back line stands farther up. With the ball it is 31 m from the goal before, "
     "and 40 m after", ["The back line stands farther up, with the ball 31 m from its own goal before, and 40 m after",
                        "The back line stands farther up. With the ball the team was 31 m from its own goal before, and now 40 m",
                        "It stands farther up. With the ball it was 31 m from its own goal before, and now 40 m",
                        "The back line stands farther up. With the ball it was 31 m before, and now 40 m"]),
    (of_metric("line_opp_gap", 17, 24, "without"), "Its back line stands 24 m away from the opponents' centre without the ball, "
     "instead of 17 m", ["Without the ball its back line was 17 m from the centre before, and now it is 24 m",
                         "Without the ball its back line was 17 m from its centre before, and now it is 24 m",
                         "Without the ball its back line was 17 m from the opponents before, and now it is 24 m"]),
    (of_metric("def_mid_gap", 11, 16, "with"), "With the ball the space between defence and midfield grows from 11 m to 16 m",
     ["There are 11 m between defence and midfield with the ball, and 16 m after", "With the ball there were 11 m between them "
      "before, and now 16 m", "The space between defence and midfield grows from 11 m to 16 m"]),
    (of_metric("stretch_index", 17, 13, "without"), "Without the ball its players were on average 17 m from the centre of the "
     "team before, and now they are 13 m", [
         "Without the ball players were on average 17 m from the centre before, and now they are 13 m",
         "Without the ball players were 17 m from the team's centre before, and now they are 13 m",
         "It moves closer to the centre"]),
    (of_metric("hull_area", 900, 1200, "with"), "With the ball they cover 900 m² before and 1200 m² after",
     ["With the ball it has 900 m² before, and 1200 m² after"]),
    (of_metric("centroid_x", -4.5, -12.5, "with"), "With the ball their centre moves from 48 m to 40 m from their own goal",
     ["They stand farther back, with the ball's centre 48 m from their goal before, and 40 m after",
      "With the ball it was 48 m from its own goal before, and now it is 40 m"]),
    (of_metric("centroid_y", 4, -3, "without"), "Without the ball its centre shifts from 4.0 m left to 3.0 m right",
     ["Without the ball it shifts from 4.0 m left to 3.0 m right"]),
    (of_metric("width", 45, 38, "with"), "With the ball the team was 45 m wide before, and now it is 38 m",
     ["They play narrower, with the ball 45 m wide before and 38 m after", "With the ball it is 45 m wide, and 38 m after",
      "They play narrower, with the ball's width 45 m before and 38 m after",
      "With the ball it was 45 m before, and now it is 38 m", "They play narrower as the ball goes to the other side"]),
    (of_metric("gk_depth", 11, 21, "without"), "Its goalkeeper moves from 11 m to 21 m from the goal without the ball",
     ["Without the ball it was 11 m from its goal before, and now it is 21 m",
      "Its goalkeeper stands farther away. Without the ball he was 11 m from it before, and now it is 21 m"]),
    (of_metric("ball_distance", 6.4, 5.1, "with"), "With the ball the nearest player was 6 m away before, and is now 5 m away",
     ["With the ball it was 6 m away before, and is now 5 m away"])])
def test_everybody_understands_the_numbers(about, said, unclear):
    begin = "In the 62nd minute Eins is 1–0 ahead."
    assert problem(f"{begin} {said}.", about) is None
    assert [text for text in unclear if problem(f"{begin} {text}.", about) is None] == []


def test_a_substitution_is_at_the_same_time_and_not_before():
    for said in ("while three substitutions happen", "as three substitutions occur", "and three substitutions are made by Zwei",
                 "plus three substitutions"):
        assert problem(f"In the 62nd minute Zwei is 0–1 behind. {MOVES}, {said}.", KARBOWNIK) is None, said
    for said in ("after three substitutions", "after the three changes", "before three new substitutes come on", "by Zwei"):
        assert problem(f"In the 62nd minute Zwei is 0–1 behind. {MOVES} {said}.", KARBOWNIK), said


def test_to_make_changes_means_substitutions():
    begin, goes = "In the 62nd minute Zwei is 0–1 behind", "Karbownik goes from the left of the defence into midfield."
    alone = facts(moves(("back left", "middle", ""), names=["8 M. Karbownik"]), team="away")
    for said in (" and makes changes.", " and makes a change.", ". The changes happen at the same time.", " with new changes."):
        assert problem(f"{begin}{said} {goes}", KARBOWNIK) is None or "change" not in problem(f"{begin}{said} {goes}", KARBOWNIK)
        assert "change" in problem(f"{begin}{said} {goes}", alone)
    assert problem(f"{begin}. Karbownik changes position and goes from the left of the defence into midfield.", alone) is None


@pytest.mark.parametrize("about, text, wrong", [
    (KARBOWNIK, f"In the 62nd minute {MOVES}.", "about Zwei"),
    (KARBOWNIK, f"Zwei is 0–1 behind. {MOVES}.", "in the 62nd minute"),
    (KARBOWNIK, "In the 62nd minute Zwei is 0–1 behind.", "where Karbownik goes"),
    (KARBOWNIK, "In the 62nd minute Messi goes into midfield for Zwei.", 'do not say "messi"'),
    (KARBOWNIK, f"In the 63rd minute Zwei is 0–1 behind. {MOVES}.", 'do not say "63rd"'),
    (KARBOWNIK, "**Zwei** is 0–1 behind.", "one or two sentences"), (KARBOWNIK, "", "one or two sentences"),
    (KARBOWNIK, "Zwei is 0–1 behind", "one or two sentences"),
    (KARBOWNIK, "Zwei is behind. " * 20 + "So.", "one or two sentences"),
    (NARROWER, "In the 61st minute Eins is 1–0 ahead and plays narrower.", "around the 61st minute"),  # nobody knows it exactly
    (TWO, "In the 89th minute Eins is 1–0 ahead. Klarer drops back into the defence, and Sobottka goes up front.", "Klarer goes"),
    (TWO, "In the 89th minute Eins is 1–0 ahead. Klarer and Sobottka go into the attack.", "Klarer goes from the defence into"),
    (SHAPE, "At half-time Van Berg and two teammates of Eins go from midfield into the right of the defence.", "nobody knows"),
    (SHAPE, "At half-time van Berg goes into the right of the defence of Eins with two teammates.", "with two teammates"),
    (SHAPE, "At half-time van Berg goes into the right of the defence of Eins. Two teammates go with him.", "teammates go with"),
    (TWO, "In the 89th minute Eins is 1–0 down. Klarer goes into the attack, and Sobottka into the defence.", '"down"'),
    (NUMBER_12, "In the 62nd minute Eins is level at 1–1. Number 12 moves up, and then they score.", '"score"')])
def test_it_says_what_is_wrong(about, text, wrong):
    assert wrong in problem(text, about)


@pytest.mark.parametrize("name, was, now, said", [
    ("line_height", 24, 15, "Eins drops back from its own goal"), ("line_height", 15, 24, "Eins goes to its own goal"),
    ("line_opp_gap", 15, 24, "Eins moves to the opponents"), ("stretch_index", 24, 15, "Eins moves from the centre"),
    ("line_height", 15, 24, "Eins makes a goal"), ("width", 24, 15, "Eins plays wide"), ("depth", 24, 15, "Eins plays long"),
    ("centroid_y", -3, 4, "Eins moves to the right"),
    ("centroid_x", 4, -3, "Eins stands farther from its own goal"), ("gk_depth", 24, 15, "Eins's goalkeeper leaves his goal")])
def test_a_team_does_not_go_the_other_way(name, was, now, said):
    about = facts(a_metric(name, was, now), kind="team")
    does, _, numbers = about.ready.removeprefix("In the 62nd minute ").partition(". ")
    assert problem(f"In the 62nd minute {does}. {numbers}", about) is None
    assert problem(f"{said} in the 62nd minute. {does}.", about)


def test_everybody_has_his_own_way():
    begin = "In the 89th minute Eins is 1–0 ahead."
    assert problem(f"{begin} Klarer goes up into the attack, and Sobottka drops into the defence.", TWO) is None
    assert problem(f"{begin} Klarer drops into the attack, and Sobottka goes up into the defence.", TWO)
    for where in ("inside", "outside"):
        assert problem(f"{begin} Klarer goes {where} into the attack, and Sobottka drops into the defence.", TWO)
    begin = "In the 62nd minute Eins is level at 1–1."
    assert problem(f"{begin} Number 12 moves up.", NUMBER_12) is None
    for said in ("moves", "moves back", "moves up from the left", "moves up into the attack", "moves up on the left of midfield",
                 "moves 9 m", "is a different player", "is the player who moves up"):
        assert problem(f"{begin} Number 12 {said}.", NUMBER_12), said
    about = facts(moves(("middle", "middle", "5 m to the left"), names=["12"]), score={"home": 1, "away": 1})
    assert problem(f"{begin} Number 12 goes 5 m to the left.", about) is None
    assert problem(f"{begin} Number 12 goes 5 m from the left.", about)


def test_a_minute_is_not_the_number_of_a_player():
    about = facts(moves(("back", "front", ""), names=["18"]), minute=18, period=1)
    assert problem("In the 18th minute Eins is 1–0 ahead. Number 18 goes into the attack.", about) is None
    assert "18th minute" in problem("Eins is 1–0 ahead. Number 18 goes into the attack.", about)


def test_a_slow_change_has_no_score():
    about, text = narrower(), "Little by little, Eins plays narrower between the 51st and the 87th minute"
    assert problem(f"{text}.", about) is None and "Score" not in about.sheet
    assert problem(f"{text}, at 1–0.", about) == "that was not the score"         # it may be another one at the end
    assert problem(text.replace("51st", "88th").replace("87th", "51st").replace("88th", "87th") + ".", about)


# ---------------------------------------------------------------- the words

@pytest.mark.parametrize("word", """because so therefore tired not no never better good bad well wins first last again still down
or if may match game pitch ball without by until since moment goal both score""".split())
def test_words_that_can_claim_something_are_not_ordinary(word):
    assert word not in ORDINARY


def test_the_words_of_one_thing_are_not_said_about_another_one():
    assert {*SAYS} == {*METRICS}
    for grows, shrinks in [*SAYS.values(), GROWS]:  # what a metric says when it grows is not said when it shrinks
        both = {"width", "area", "cover", "covering", "line", "space", "gap", "keeper"}
        assert not {*grows.split()} & {*shrinks.split()} - both
    assert not any(one & other for one, other in itertools.combinations(WAYS.values(), 2))
    assert "narrower" in words_for(NARROWER) and "narrower" not in words_for(KARBOWNIK)
    assert words_of("Zwei’s 2 m² (62nd)".replace("’", "'")) == ["zwei", "m²", "nd"]
