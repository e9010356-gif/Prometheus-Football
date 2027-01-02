"""Is a sentence about a change true? (Day 40)

A language model writes well, but now and then it mixes up two numbers, or it knows why somebody did something. Nobody can
know that from positions. So a program reads every sentence before it gets into the report. The program understands nothing.
It only lets through what it can compare with the facts:

  words    Only those of the facts, some 160 that claim nothing on their own (ORDINARY), and a few more for what really
           happens (SAYS, WAYS). "Because", "tired" and "clever" are not among them, so nobody can even say why. Some of the
           ordinary ones can claim something together, like "he takes the lead". These are known, too (NEVER)
  numbers  Each one has to stand for the same thing as in the facts: a minute, the score, so many meters, so many players. And
           everybody has to understand it: "17 m from the centre" could also be the centre of the pitch (NEEDS)
  who      Every place and every direction belongs to the one who is named last before it
  when     What was before and what is now must not change their places

In doubt it says no, so some good sentences are lost, too. Then the model gets another try (teller.py).

  Facts      one change, with everything that is known about it
  problem()  what is wrong with a sentence about it. None: nothing, it can be used
"""
import re
from dataclasses import dataclass, field

from prometheus.words import LINES, WITH, way_in_short

LONGEST = 50  # words
NUMBERS = "zero one two three four five six seven eight nine ten eleven".split()


@dataclass
class Facts:
    """One change for a language model, and for the checker."""
    sheet: str                                  # the facts that the model gets, one in a line: "Score: Zwei is 0–1 behind"
    ready: str                                  # the same in ready-made words
    team: str                                   # whose change it is
    when: str                                   # "in the 62nd minute"
    score: tuple = ()                           # the goals of this team, and those of the opponents. (): it is not told
    metric: tuple = ()                          # of a team: (which metric, does it grow?), or nothing
    values: tuple = ()                          # of this metric, before and after: ("40 m", "34 m")
    phase: str = "without"                      # these are its values without the ball, or with it
    shape: bool = False                         # the team stands in another way
    moves: list = field(default_factory=list)   # who goes somewhere: [(last name, move of a record)]
    people: list = field(default_factory=list)  # who else is counted: [(3, "substitutions"), (2, "teammates")]


# ---------------------------------------------------------------- the words

MOTION = {*"""go goes went going move moves moved moving come comes came coming take takes took taking get gets getting
become becomes became becoming change changes changed changing shift shifts shifted shifting switch switches switched
switching begin begins began beginning start starts started starting make makes made making join joins joined joining
find finds found leave leaves leaving""".split()}
# These claim nothing on their own. Whoever adds one has to ask: what can it say together with the others? So "match" is not
# here (the player of the match), "since" is not (that can be a reason), and "or" says that nobody knows
ORDINARY = MOTION | {*"""a an the this that these those it its he his him they their them who whose which where there here
himself itself themselves is are was were be been being has have had having stand stands stood standing play plays played playing
see sees seen of in on at to from into with for and but as while when then than now also too only just around about before after
between during meanwhile simultaneously previously instead onwards plus same other another new different way team side player
position positions place places role minute minutes time happen happens happened happening occur occurs occurred
occurring""".split()}
GROWS = "increases increased increasing grows grew growing", "decreases decreased decreasing shrinks shrank shrinking down"
SAYS = {  # metric -> what may be said when it grows, and when it shrinks, besides the words of the facts
    "width": ("wide wider widens widened widening width spread spreads spreading stretches stretched apart",
              "narrower narrow narrowly narrows narrowed narrowing width tighter tightens tightened compact closer together"),
    "depth": ("longer stretched stretches stretching apart", "shorter closer together tighter tightens compact"),
    "stretch_index": ("spread spreads spreading apart farther further", "closer together tighter tightens compact"),
    "hull_area": ("more larger bigger cover covering area spread", "less smaller cover covering area tighter compact"),
    "line_height": ("line up higher forward farther further pushes pushed pushing",
                    "line back deeper closer nearer drops dropped dropping"),
    "line_opp_gap": ("line farther further away", "line closer nearer"),
    "def_mid_gap": ("more larger bigger space gap apart", "less smaller closer space gap"),
    "mid_att_gap": ("more larger bigger space gap apart", "less smaller closer space gap"),
    "centroid_x": ("up higher forward farther further", "back deeper closer nearer drops dropped dropping"),
    "centroid_y": ("left", "right"),
    "gk_depth": ("farther further up higher forward away keeper", "closer nearer back deeper keeper"),
    "ball_depth": ("farther further away", "closer nearer"), "ball_distance": ("farther further away", "closer nearer")}
NEEDS = {  # metric -> what a text has to name, and what else when it gives the numbers: "40 m before" alone could be anything
    "width": ("", "wide|wid|narrow"), "depth": ("", "long|short|length"), "hull_area": ("", "cover|area"),
    "stretch_index": ("", "average centre|center"), "line_height": ("defence|line", r"goal\b"),
    "line_opp_gap": ("defence|line", "centre|center"), "def_mid_gap": ("defence midfield", ""),
    "mid_att_gap": ("midfield attack", ""), "centroid_x": ("", r"centre|center goal\b"), "centroid_y": ("", "centre|center"),
    "gk_depth": ("goalkeeper|keeper", r"goal\b"), "ball_depth": ("", r"goal\b"), "ball_distance": ("", "nearest|closest")}
AFTER_METERS = {"width": " wide", "depth": " long", "def_mid_gap": " apart", "mid_att_gap": " apart"}  # the others: "40 m away"
PARTS = "defence|line|goalkeeper|keeper|ball|player"  # only a part of the team, or the ball, is so many meters from there:
ONLY_A_PART = {"line_height", "line_opp_gap", "gk_depth", "ball_depth", "ball_distance"}
WAYS = {  # where somebody goes -> what may be said then
    "up": {*"up front forward forwards higher pushes pushed pushing steps stepped".split()},
    "back": {*"back deeper drops dropped dropping down".split()}, "left": {"left"}, "right": {"right"},
    "over": {*"across over sides opposite crosses crossed swaps swapped".split()},
    "inside": {*"inside infield inwards".split()}, "outside": {*"outside wide".split()}}
CLAIMS = set().union(*WAYS.values())
CENTRE = {"centre", "center", "central", "centrally"}
SCORES = {"ahead": "ahead lead leads leading", "behind": "behind trailing trails", "level": "level score"}
ANOTHER_WAY = "shape formation differently reshuffles reorganises rearranges"
PEOPLE = {"substitution": "substitution|change", "substitutions": "substitutions|substitutes|changes|players",
          "teammates": "teammates|players"}  # what is counted -> what it may be called
BRING = "bring|brings|brought|bringing"
ONE_WORD = {  # without them "its back line" goes back, and "as well" says that something is good
    "’": "'", r"\b(?:back|defensive) ?line\b": "defence", r"\bdefense\b": "defence", r"\b(?:front|forward) ?line\b": "attack",
    r"\bfrom back to front\b": "lengthways", r"\bf[au]rther back\b": "deeper",
    r"\blittle by little\b": "gradually", r"\bas well\b(?! as)": "too", r"\bmore (?=compact|narrow)": "",
    r"\bteam-mates\b": "teammates", r"\bcompared (?:to|with)\b": "instead of", r"\b(tak(?:e|es|ing)|took) up\b": r"\1"}

WORD, NUMBER, METERS = r"[^\W\d_]+", r"\d+(?:\.\d+)?", r" ?(?:m²|m\b|met(?:er|re)s?\b)"
SCORE = r"(\d+) ?[–—-] ?(\d+)"
HAS_IT = {"without": r"\bwithout the ball\b", "with": r"\b(?:with|has|have|had|having|on) the ball\b"}
GO, MAKE, TAKE, COME = "|".join(MOTION), "make|makes|made|making", "take|takes|took|taking", "come|comes|came|coming"
HERE = "left|right|centre|center|central|defence|midfield|attack|front|positions?|places?|roles?"
OTHERS = "teammates|substitutes|players"  # of whom nobody knows where they go
NEVER = (  # what ordinary words can say together, although nobody knows it, or although it is not in the facts:
    rf"\b(?:{GO}|{BRING}) (?:(?:a|an|the|to|in|into|it|from) )*(?:{SCORE}|(?:ahead|behind|lead|level|score|ball|side)\b)",
    r"\ban? (?:own )?goal\b",                                             # like the line above: somebody scores
    r"\blead\w* to\b", rf"\b(?:{MAKE}) (?:it|him|them|the team)\b",      # the reason
    rf"\bleav\w+\b(?!(?: [\w']+){{0,3}} (?:{HERE})\b)",                   # he is not there any more
    r"\b(?:join\w*|into|from) (?:the |his |its |this )?(?:team|side|players)\b(?!'s )",
    r"\bwith (?:\w+ )?teammates\b", r"\bteammates\b[^.,;:]*\bwith\b",  # they go to the same place
    r"\bwith (?:\w+ ){0,2}substitutes\b(?! (?:com|on\b))",
    r"(?<!\bsame )(?<!\bthis )(?<!\bthat )(?<!\bhalf.)(?<!\bstoppage )\btime\b",  # he plays for time
    rf"\b(?:{GO}|the) way\b",                                            # he makes way for somebody
    r"\bonly\b(?! (?:around |about |just )?\d)",                         # nobody else does
    r"\bsame\b(?! (?:time|minute))", r"\bthan\b(?! before)",             # as the other team
    rf"\b(?:another|other|different|new)\b(?! (?:{HERE}|way|shape|formation|changes|{OTHERS})\b)",  # he is another player now
    r"\b(?:place|position|role)s? of\b", r"(?<!\bnearest )\bplayer\b(?! (?:number )?\d)", r"(?<!\bthe )\bscore\b",
    r"\bball's\b", rf"\bthe ball (?:at )?{NUMBER}",                          # "with the ball 40 m wide": a ball is not wide
    rf"\b(?:before|after|until) (?:(?:an?|the|its|these|those|this|that|new|other|\d+|{'|'.join(NUMBERS[1:])}) )*"
    r"(?:substitut\w+|changes)\b",                                       # it was at the same time
    r"\ba (?:forward|back)\b", r"\b(?:closer|nearer) (?:up|back)\b", r"\bdown\b(?! (?:from|to|into)\b)",
    r"\bup line\b",
    r"\b(?:ahead of|behind) (?:the|a|his|its|their|him|them)\b",
    r"\b(?:team|when|score|changes|time):")                              # that is a form, and no sentence
CHANGES = (  # "they make changes" means in football that somebody comes on. Without a substitution only the verb can be used
    rf"\b(?:{MAKE}|with|an?|the|its|their|these|those|this|that|some|new|other|more) changes?\b"
    r"|\bchanges? (?:is|are|was|were|being|happen|happens|occur|occurs|take|takes|come|comes)\b")
NEVER_HIM = (  # the same about a player: he is a substitute, or one of them comes for him. NAME: his last name
    rf"\b(?:{COME}) on with NAME\b", rf"\b(?:{BRING}) on NAME\b", r"\b(?:NAME|him) on\b(?! the\b)",
    rf"\b(?:{OTHERS}|they)\b[^.,;:]* for (?:NAME|him)\b", r"\binstead of NAME\b",
    rf"\b(?:{TAKE}) NAME's", rf"\b(?:{OTHERS}|they)\b[^.,;:]* (?:{TAKE}) his\b",
    rf"\bNAME,? (?:and|with) (?:\w+ )?(?:{OTHERS})\b", rf"\b(?:{MAKE}) NAME\b")


def is_in(pattern, text):
    return re.search(pattern, text, re.IGNORECASE)


def words_of(text):
    return [word.lower() for word in re.findall(WORD, re.sub(r"'s\b", "", text))]


def in_one_word(text):
    """A text in which some things that are called by two words have only one."""
    for words, one in ONE_WORD.items():
        text = re.sub(words, one, text, flags=re.IGNORECASE)
    return text


def words_for(facts):
    """All words that may be used."""
    lines = (in_one_word(line.partition(": ")[2]) for line in facts.sheet.splitlines())
    words = ORDINARY | {word for line in lines for word in words_of(without_numbers(line, facts))}
    words |= {word for state, some in SCORES.items() if state in words for word in some.split()}
    words |= {word for _, what in facts.people for word in f"{PEOPLE[what]}|{BRING}".split("|")}
    words |= {word for _, move in facts.moves for way in ways_of(move) for word in WAYS[way]}
    words |= CENTRE if any(" " not in move[place] for _, move in facts.moves for place in ("from", "to")) else set()
    words |= {*ANOTHER_WAY.split()} if facts.shape else set()
    return (words | says(facts)) - {"into"} if facts.metric else words  # a team goes nowhere


def says(facts):
    """What may be said about a team when this metric grows, or when it shrinks."""
    metric, grows = facts.metric
    return {"distance", "average", *SAYS[metric][not grows].split(), *GROWS[not grows].split()}


# ---------------------------------------------------------------- the numbers

def minute_as(minute):
    """All ways to write a minute: "62nd", "62'", "62-minute mark", "minute 62"."""
    return rf"(?:\b{minute}(?:(?:st|nd|rd|th)\b|'|-minute mark\b)|\bminute {minute}\b)"


def without_numbers(text, facts, values=True):
    """A text without the score, and without every number that stands for the same thing as in the facts.

    values: also without those of the metric
    """
    uses = [SCORE, *map(minute_as, re.findall(r"\d+", facts.when))]
    if values and facts.values:
        long = AFTER_METERS.get(facts.metric[0], " away")  # "40 m wide" is not "it plays wide"
        (was, old_side), (now, side) = (re.match(rf"({NUMBER}){METERS}(.*)", value).groups() for value in facts.values)
        uses += [rf"\b{re.escape(value)}{METERS}{its.replace(' to the ', '(?: to the)? ')}(?:{long})?"
                 for value, its in ((was, old_side), (now, side))]
        uses += [rf"\b{re.escape(was)}(?= to (?:\w+ )?{re.escape(now)}{METERS})"] if not side else []  # "from 40 to 34 m"
    for name, move in facts.moves:
        uses += [name.replace("number ", r"\b(?:number|player) ")] if name[-1].isdigit() else []  # "number 12"
        uses += [rf"\b{move['words'].split()[0]}{METERS}"] if move["from"] == move["to"] else []  # "5 m to the left"
    uses += [rf"\b(?:{count}|{NUMBERS[count]}) (?=(?:new |other )?(?:{PEOPLE[what]})\b)" for count, what in facts.people]
    uses += [rf"(?<=\bmade )by (?:the )?{re.escape(facts.team.removeprefix('the '))}\b"]  # and not "by 40 m"
    return re.sub("|".join(uses), " ", text, flags=re.IGNORECASE)


def wrong_time(text, facts):
    """Does a text say when it was? "Before the 62nd minute" is not "in the 62nd minute"."""
    place = 0
    for time in re.findall(r"\d+|half-time|stoppage", facts.when):
        how = minute_as(time) if time.isdigit() else rf"\b{time.replace('-', '.?')}\b"
        before = r"\b(?:around|about) (?:the )?" if "around" in facts.when else r"(?<!\bbefore )(?<!\bbefore the )"
        found = re.compile(before + how, re.IGNORECASE).search(text, place)
        if not found:
            return f"it does not say that this was {facts.when}"
        place = found.end()
    return None


# ---------------------------------------------------------------- before and now

CLAUSE = r"[,.;:](?=\s|$)|\b(?:and|but|while|when|then|as)\b"
TIMES = (({"before", "previously"}, "old"), ({"now", "after"}, "new"), ({"was", "were", "been"}, "old"))  # of a whole clause
MARKS = {**dict.fromkeys("from leave leaves leaving instead".split(), "old"),  # of what comes after them
         **dict.fromkeys("to into for up back forward join joins joined joining".split(), "new")}


def marked(text, marks):
    """Every word and number of a text: [(word, "old", "new" or None)]. Is it about the time before, or about now?"""
    found = []
    for clause in re.split(CLAUSE, text.lower()):
        words = re.findall(f"{NUMBER}|{WORD}", clause)
        mark = next((mark for some, mark in TIMES if some & {*words}), None)
        for word in words:
            mark = marks.get(word, mark)
            found.append((word, mark))
    return found


def old_or_new(found):
    """[(what, mark)] -> [(what, is it new?)]. Without a mark the old one comes first, and the last one is new."""
    return [(what, mark == "new" or (mark is None and all(other == "old" for _, other in found[place:])))
            for place, (what, mark) in enumerate(found, start=1)]


# "34 m narrower" and "it shrinks 34 m" do not say how wide a team is, but how much that has changed
BY_SO_MUCH = (rf"{METERS} (?:farther|further|closer|nearer|wider|narrower|longer|shorter|higher|deeper|larger|bigger|smaller"
              rf"|tighter|more|less|up|back)\b|\b(?:{GO}|drops|dropped|pushes|pushed|widens|widened|narrows|narrowed|tightens"
              rf"|tightened|{'|'.join(' '.join(GROWS).split())}) (?:(?:only|just|about|around) )?{NUMBER}{METERS}")


def whose_centre(facts):
    """How a text says whose centre it is. "17 m from the centre" could also be the centre of the pitch."""
    if facts.metric[0] == "line_opp_gap":
        whose, short = "opponents|other team|other side", r"\b(?!)"
    else:
        whose, short = f"team|side|{re.escape(facts.team.removeprefix('the '))}", r"\b(?:its|their)(?: own)? cent(?:re|er)\b"
    return rf"\bcent(?:re|er) of (?:(?:the|its|their|this) )?(?:{whose})\b|\b(?:{whose})'s? cent(?:re|er)\b|{short}"


def wrong_values(text, facts):
    """Is the metric told as it was, as it is, and in the right phase? And does everybody understand what the numbers are?"""
    (metric, grows), values = facts.metric, [re.match(NUMBER, value)[0] for value in facts.values]
    if is_in(HAS_IT["with" if facts.phase == "without" else "without"], text):
        return f"this is {WITH[facts.phase]}"
    if not metric.startswith("ball") and is_in(r"\bball\b", re.sub("|".join(HAS_IT.values()), " ", text, flags=re.IGNORECASE)):
        return "nobody knows where the ball is"
    there = "to" if grows else "from"  # nobody goes to a place when he gets farther away from it
    if metric != "centroid_y" and is_in(rf"\b(?:{'|'.join(MOTION | CLAIMS)}) {there} (?:the|its|his|it)\b", text):
        return f"nobody goes {there} there"
    others = "substitutes" if metric == "stretch_index" else OTHERS  # the metric itself is about the players
    if is_in(rf"\b(?:{others})\b[^.,;:]*\b(?:{'|'.join(says(facts))})\b", text):
        return "nobody knows that about the substitutes"
    if is_in(BY_SO_MUCH, text):
        return f"it is {facts.values[1]}, and that is not how much it has changed"
    told = [(word, mark) for word, mark in marked(without_numbers(text, facts, values=False),
                                                  {"from": "old", "instead": "old", "to": "new"}) if word in values]
    if any(value != values[new] for value, new in old_or_new(told)):
        return f"it was {facts.values[0]} first, and then {facts.values[1]}"
    if (values[0], None) in told and not is_in(rf"\b{re.escape(values[0])}(?:{METERS})? to\b", text):
        return f"it does not say that {facts.values[0]} was before"  # "it is 40 m wide, and 34 m after": after what?
    if told and not is_in(HAS_IT[facts.phase], text):
        return f"these numbers are {WITH[facts.phase]}"
    whole = rf"\b(?:team|side|{re.escape(facts.team.removeprefix('the '))})(?: (?!{PARTS})\w+){{1,3}} {NUMBER}{METERS}"
    if metric in ONLY_A_PART and is_in(whole, text):
        return "only a part of the team is so many meters from there"
    always, with_numbers = NEEDS[metric]
    for needed in f"{always} {with_numbers if told else ''}".split():
        if not is_in(rf"\b(?:{needed})", text):
            return f'it does not say "{re.match(WORD, needed)[0]}"'
    if is_in(r"\bcent(?:re|er)\b", text) and not is_in(whose_centre(facts), text):
        return "it does not say whose centre that is"
    return None


# ---------------------------------------------------------------- who goes where

LINE_OF = {"defence": "back", "midfield": "middle", "attack": "front", "front": "front"}
SIDE_OF = {"left": "left", "right": "right", **dict.fromkeys(CENTRE, "")}


def line_and_side(place):
    """"back left" -> ("back", "left"), "middle" -> ("middle", "")."""
    line, _, side = place.partition(" ")
    return line, side


def ways_of(move):
    """In which directions somebody goes: some of the keys of WAYS."""
    (line, side), (new_line, new_side) = line_and_side(move["from"]), line_and_side(move["to"])
    if move["from"] == move["to"]:  # "5 m to the left", "8 m back", "9 m up the pitch"
        return {way for way in ("up", "back", "left", "right") if way in move["words"].split()}
    along = [*LINES].index(new_line) - [*LINES].index(line)
    across = {("left", "right"): "over", ("right", "left"): "over", (side, ""): "inside", ("", new_side): "outside"}
    return {"up" if along > 0 else "back" if along else "", side, new_side,
            across.get((side, new_side), "") if side != new_side else ""} - {""}


def places_in(text):
    """The places in a part of a text, in order: [((line, side), mark)].

    "from the left of the defence into midfield" -> [(("back", "left"), "old"), (("middle", None), "new")]
    None: no side is said. And when no line comes after a side, the line is None
    """
    found, sides = [], []
    for word, mark in marked(text, MARKS):
        if word in SIDE_OF:
            sides.append((SIDE_OF[word], mark))
        elif word in LINE_OF:
            found += [((LINE_OF[word], side), its) for side, its in sides or [(None, mark)]]
            sides = []
    return found + [((None, side), mark) for side, mark in sides]


def goes_that_way(text, move):
    """Does a part of a text say where somebody really goes, and from where?"""
    claimed, ways = CLAIMS & {*words_of(text)}, ways_of(move)
    if not claimed <= set().union(*(WAYS[way] for way in ways)):
        return False
    found, old, new = places_in(text), line_and_side(move["from"]), line_and_side(move["to"])
    if old == new:  # he stays in his part of the team, so only the direction can be said
        return bool(claimed) and all(mark != "old" if line is None else line == old[0] and side in (None, old[1])
                                     for (line, side), mark in found)
    told = old_or_new(found)
    if any(one not in (None, real) for place, is_new in told for one, real in zip(place, new if is_new else old)):
        return False
    return any(is_new and (side if old[0] == new[0] else line) is not None for (line, side), is_new in told)


def parts_of(text, facts):
    """Who is every part of a text about? {last name: part}. None: the team, or others of whom nobody knows where they go."""
    called = {name.split()[-1].lower(): name for name, _ in facts.moves}
    names = [f"(?:number|player) {name}" if name.isdigit() else re.escape(name) for name in called]
    others = [*{*words_of(facts.team)} - ORDINARY, "team", "it", "they", OTHERS]
    who = re.compile(rf"(?:\b(?:{'|'.join(CLAIMS)}) )?\b(?P<name>{'|'.join(names)}|he|his|him)\b"  # "pushes X up"
                     rf"|\b(?:{'|'.join(others)})\b(?!'s)", re.IGNORECASE)
    parts, player, now = {None: ""}, facts.moves[0][0] if len(names) == 1 else None, None
    for sentence in re.split(r"(?<=\.)\s+", text):
        found = [*who.finditer(sentence)]
        begins = [0, *(one.start() for one in found[1:]), None]
        for begin, end, one in zip(begins, begins[1:], found or [None]):
            if one and one["name"]:
                player = called.get(one["name"].split()[-1].lower(), player)
            now = now if one is None else player if one["name"] else None
            parts[now] = f"{parts.get(now, '')} {sentence[begin:end]} ."
    return parts


def wrong_ways(text, facts):
    """Does everybody go where he really goes?"""
    parts = parts_of(text, facts)
    if (CLAIMS | {*LINE_OF}) & {*words_of(parts[None])}:
        return f"nobody knows that about {facts.team} or others"
    for name, move in facts.moves:
        if name not in parts:
            return f"it does not say where {name} goes"
        if is_in(rf"\b(?:{COME}) (?:on\b|in\b(?! (?:from|to)\b))", parts[name]) or any(
                is_in(claim.replace("NAME", re.escape(name.split()[-1])), text) for claim in NEVER_HIM):
            return f"nobody knows what {name} has to do with others"
        if not goes_that_way(parts[name], move):
            return f"{name} goes {way_in_short(move)}"
    return None


def problem(text, facts):
    """What is wrong with a sentence, in words? None: nothing, it says what the facts say."""
    if len(words_of(text)) > LONGEST or not re.fullmatch(r"[^\n*#\"“”()\[\]!?]+\.", text):
        return "these are not one or two sentences"
    text = in_one_word(text)
    bare, known = without_numbers(text, facts), words_for(facts)
    unknown = re.findall(rf"{NUMBER}\w*", bare) + [word for word in words_of(bare) if word not in known]
    if unknown:
        return f'the facts do not say "{unknown[0]}"'
    nobody_comes_on = not any("substitution" in what for _, what in facts.people)
    claim = next(filter(None, (is_in(claim, text) for claim in (*NEVER, *[CHANGES] * nobody_comes_on))), None)
    if claim:
        return f'the facts do not say "{claim[0]}"'
    if any((int(own), int(other)) != facts.score for own, other in re.findall(SCORE, text)):  # () is no score at all
        return "that was not the score"
    if not ({*words_of(facts.team)} - ORDINARY) & {*words_of(text)}:
        return f"it does not say that this is about {facts.team}"
    return wrong_time(text, facts) or (wrong_values if facts.metric else wrong_ways)(text, facts)
