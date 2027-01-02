"""The changes of a match in plain words, by a language model that is checked word by word (Day 40).

The model is not asked what happens in a match: it would answer, and nobody could say where that comes from. The change list
has the answer already. The model only says it in other words, one change at a time:

  1. It gets a few short facts (facts_of), and no data.
  2. A program reads its answer, and compares every word and number with these facts (checker.py).
  3. When something is wrong, it gets another try. After the last one the facts are told in ready-made words.

So a bad model does no harm: then the page only reads a little drier. checks/check_teller.py shows every answer of a model.

  facts_of()   one change as facts
  tell()       the clearest changes of a match, each with its text
  questions()  all that the model gets for that
  holds()      is a story from before still good enough?
"""
import re
from dataclasses import dataclass, field

from prometheus.checker import NUMBERS, Facts, problem
from prometheus.schema import OPPONENT
from prometheus.words import (EXACT, WITH, capital, club_in_short, does, facts_about, half_of, name_of, plainly, span_of,
                              values_in_short, way_in_short)

MOST = 5                                          # changes in one story: it has to be read in 30 seconds
TRIES = [(0, 0.0), (1, 0.5), (2, 0.8), (3, 1.0)]  # seed and freedom of every try (LanguageModel.ask)
RULES = """You tell people who love football what happens in a match. They never look at data.
Say the facts again in one or two short and simple sentences, with 35 words at most.
Use the same names, numbers and minutes, and say whether it is with or without the ball when the facts say so.
Never say why something happens, never judge it, and add nothing."""
EXAMPLES = [
    ("""Team: Rovers
When: around the 70th minute
Score: Rovers is 2–1 ahead
What changes: Rovers plays wider. Without the ball it was 38 m wide before, and now 45 m.""",
     "Around the 70th minute, 2–1 ahead, Rovers begins to play wider. Without the ball the team was 38 m wide before, and "
     "now it is 45 m."),
    ("""Team: City
When: in the 30th minute
Score: City is level at 0–0
What changes: City's back line drops back. With the ball the back line was 41 m from its own goal before, and now 33 m.
At the same time: City makes a substitution""",
     "In the 30th minute City is level at 0–0 and makes a substitution, and its back line drops back. With the ball the back "
     "line was 41 m from its own goal before, and now it is only 33 m."),
    ("""Team: United
When: in the 58th minute
Score: United is 0–2 behind
What changes: Okoye goes from the right of midfield into the attack.
At the same time: United makes two substitutions""",
     "United is 0–2 behind when two substitutes come on in the 58th minute. At the same time Okoye leaves the right of midfield "
     "and goes into the attack."),
    ("""Team: Athletic
When: at half-time
Score: Athletic is level at 1–1
What changes: Athletic stands in another way from now on. Silva goes from midfield into the defence, and two teammates \
move, too.""",
     "At half-time Athletic is level at 1–1 and changes its shape. Silva goes from midfield into the defence, while two "
     "teammates take new positions, too.")]
# The value of a metric before the change, in a sentence for the facts. Everything goes by its full name there: out of "it was
# 40 m from its own goal" a model makes "the team was 40 m", but that is the back line
TOLD = {
    "width": "it was {} wide", "depth": "it was {} long from back to front",
    "stretch_index": "its players were on average {} from the team's centre", "hull_area": "it covered {}",
    "line_height": "the back line was {} from its own goal", "line_opp_gap": "the back line was {} from the opponents' centre",
    "def_mid_gap": "there were {} between them", "mid_att_gap": "there were {} between them",
    "centroid_x": "the team's centre was {} from its own goal", "centroid_y": "the team's centre was {}",
    "gk_depth": "the goalkeeper was {} from it", "ball_depth": "the ball was {} from it",
    "ball_distance": "the nearest player was {} from it"}


# ---------------------------------------------------------------- the facts

def minute_in_words(period, minute):
    """"the 62nd minute", or "stoppage time"."""
    if minute > 45:
        return "stoppage time" if period == 2 else "stoppage time of the first half"
    minute = 45 * (period - 1) + max(int(minute), 1)
    ending = "th" if minute % 100 in (11, 12, 13) else {1: "st", 2: "nd", 3: "rd"}.get(minute % 10, "th")
    return f"the {minute}{ending} minute"


def is_slow(change):
    return any(fact["pace"] == "little by little" for fact in facts_about(change, "metric")[:1])


def when_told(record, change):
    """When a change was: "in the 62nd minute", "around the 61st minute", "at half-time"."""
    period, (begin, end) = change["period"], span_of(change, half_of(record, change)["minutes"])
    if end == 0:
        return "at half-time"
    if is_slow(change):
        return f"between {minute_in_words(period, begin)} and {minute_in_words(period, end)}"
    return f"{'around' if end - begin > EXACT else 'in'} {minute_in_words(period, change['minute'])}"


def score_told(name, own, other):
    """"Nürnberg is 1–0 ahead"."""
    if own == other:
        return f"{name} is level at {own}–{other}"
    return f"{name} is {own}–{other} {'ahead' if own > other else 'behind'}"


def facts_of(record, change):
    """One change as facts for the model.

    None: it is a change of both teams, or only the count has seen it. Or two players have the same last name. All of that
    is hard to say in other words
    """
    team, (metrics, players, places) = change["team"], (facts_about(change, about) for about in ("metric", "players", "places"))
    moves = sorted(players[0]["moves"] if players and not metrics else [], key=lambda move: -move["meters"])
    moved = [(name_of(move["player"]).partition(" (")[0], move) for move in (moves if len(moves) < 3 else moves[:1])]
    if team == "both" or not (metrics or moves) or len({name.split()[-1] for name, _ in moved}) < len(moved):
        return None
    name, slow, score = club_in_short(record, team), is_slow(change), (change["score"][team], change["score"][OPPONENT[team]])
    facts = Facts("", "", name, when_told(record, change), score, shape=bool(places), moves=moved)

    said = [f"{name} stands in another way from now on."] if places else []
    for metric in metrics[:1]:
        facts.phase = next(phase for phase in WITH if metric[phase])
        was, now = metric[facts.phase]["was"], metric[facts.phase]["now"]
        facts.metric, facts.values = (metric["metric"], now > was), values_in_short(metric["metric"], was, now)
        before, after = facts.values
        said += [f"{does(metric['metric'], was, now).format(name)}{' little by little' if slow else ''}.",
                 f"{capital(WITH[facts.phase])} {TOLD[metric['metric']].format(before)} before, and now {after}."]
    if moves:
        ways = [f"{player} goes {way_in_short(move)}" for player, move in moved]
        if len(moves) > 2:  # only the one who goes farthest is told, and how many others there are
            facts.people.append((len(moves) - 1, "teammates"))
            ways.append(f"{NUMBERS[len(moves) - 1]} teammates move, too")
        said.append(f"{', and '.join(ways)}.")
    made = []
    for event in change["same_time"]:  # only what this team does itself
        found = re.match(rf"(?:(\d+) )?substitutions?, {team}\b", event)
        if found:
            count = int(found[1] or 1)
            facts.people.append((count, "substitution" if count == 1 else "substitutions"))
            made = [f"At the same time: {name} makes {'a substitution' if count == 1 else f'{NUMBERS[count]} substitutions'}"]

    state, what = score_told(name, *score), " ".join([said[0], *map(capital, said[1:])])
    if slow:  # it goes on for a while, and the score may be another one at its end
        facts.score, facts.ready = (), what
    elif what.startswith(name):  # "Nürnberg is 1–0 ahead, and it plays narrower. ..."
        facts.ready = f"{state}, and " + re.sub("^it's", "its", "it" + what.removeprefix(name))
    else:
        facts.ready = f"{state}. {capital(what)}"
    facts.ready = f"{capital(facts.when)} {facts.ready}"
    facts.sheet = "\n".join([f"Team: {name}", f"When: {facts.when}", *([] if slow else [f"Score: {state}"]),
                             f"What changes: {' '.join(map(capital, said))}", *made])
    return facts


# ---------------------------------------------------------------- the story of a match

@dataclass
class Told:
    """What is told about one change."""
    number: int                                   # of the change in the list
    text: str
    by_model: bool                                # False: these are ready-made words
    tries: list = field(default_factory=list)     # [(answer, what was wrong with it, or None)]


def chosen(changes):
    """The numbers of the changes that are told, in time order: with high confidence first, and then the clearest ones."""
    order = sorted(enumerate(changes, start=1), key=lambda one: (one[1]["confidence"] != "high", -one[1]["clear"]))
    return sorted(number for number, _ in order[:MOST])


def tell_one(record, number, model):
    """One change, by the model or in ready-made words."""
    change, tries = record["changes"][number - 1], []
    facts = facts_of(record, change)
    for seed, freedom in TRIES if facts else ():
        answer = " ".join(model.ask(RULES, EXAMPLES, facts.sheet, seed, freedom).split())
        tries.append((answer, problem(answer, facts)))
        if tries[-1][1] is None:
            return Told(number, answer, True, tries)
    ready = facts.ready if facts else f"{capital(when_told(record, change))}: {plainly(record, change)[0]}"
    return Told(number, ready, False, tries)


def questions(record):
    """Everything that the answers of a model depend on. As long as it is the same, it does not have to be asked again."""
    sheets = [facts_of(record, record["changes"][number - 1]) for number in chosen(record["changes"])]
    return [RULES, *(text for example in EXAMPLES for text in example), *(facts.sheet if facts else "" for facts in sheets)]


def holds(record, story):
    """Does the checker let all sentences of the model through? It may know more now than on the day when they were told."""
    return all(problem(one.text, facts_of(record, record["changes"][one.number - 1])) is None for one in story if one.by_model)


def tell(record, model):
    """The story of a match: a list of Told, one for each of its clearest changes. model: a LanguageModel"""
    return [tell_one(record, number, model) for number in chosen(record["changes"])]
