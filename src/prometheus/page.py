"""The report: one page that a coach can read in 30 seconds, and everything that proves it below (Day 40).

It is one HTML file with all pictures inside. So it opens in every browser, also on a phone and without the internet, and
it can be sent to somebody as it is. Like the pictures it is made from the record alone (record.py): the page cannot say
anything that has not been found.

At the top a language model tells the match in plain words (teller.py). That is set apart from the rest: what it says is
checked, but it is a comment and no evidence. Everything else answers four questions, in the order in which they are asked:

  When does something change?  the match as a pitch. The clock runs from the left to the right, half-time is the halfway
                               line, and every change is a flag at its minute. Hatched: nobody could have seen one there
  What is it?                  one sentence for every flag (words.plainly)
  How do you know?             the pictures of charts.py, and how sure that is
  What did you miss?           when a large change would have been seen, and how often the list is wrong

  make_page()  the whole page as text
  lanes()      marks that would lie on each other get lanes of their own
"""
from base64 import b64encode
from html import escape

from prometheus.schema import TEAMS
from prometheus.words import (capital, club, half_of, minute_of_match, or_before_in_words, plainly, span_of, when_in_short,
                              when_in_words, with_clubs)

REPOSITORY = "https://github.com/e9010356-gif/Prometheus-Football"
HALVES = {1: "First half", 2: "Second half"}
SIGNS = {"substitution": ("▲", "substitution"), "red_card": ("■", "red card")}  # what else is drawn, and what it means
BAND = 15             # minutes: so wide is one stripe of the grass
LANE, EDGE = 36, 22   # pixels: one row of flags, and the grass around them
APART = 9             # % of the pitch: two flags that are nearer than that do not get into one lane, not even on a phone
NEAR_THE_END = 92     # % of the pitch: from here on a flag blows to the left, so that it stays in the picture

STYLE = """
:root { --ink: #191919; --soft: #595959; --line: #e7e7e7; --grass: #3a7d44; --stripe: #347040; --look: gold;
  --home: red; --away: deepskyblue; --both: #b48fd0; color-scheme: light;
  --signs: Bahnschrift, "DIN Alternate", "Roboto Condensed", "Arial Narrow", sans-serif; }
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body { margin: 0; background: white; color: var(--ink); font: 1rem/1.5 "Segoe UI", system-ui, sans-serif; }
main { max-width: 66rem; margin: 0 auto; padding: 2rem 1.25rem 4rem; }
h1, h2, h3 { font-family: var(--signs); line-height: 1.2; margin: 0; }
h1 { font-size: clamp(1.7rem, 5vw, 2.9rem); font-weight: 600; }
h1 b { font-weight: 700; white-space: nowrap; margin: 0 .2em; }
h1 span { border-bottom: .14em solid var(--team); }
h2 { font-size: 1.6rem; margin-top: 3.5rem; }
h3 { font-size: 1.3rem; font-weight: 600; display: flex; gap: .7rem; align-items: baseline; }
p { max-width: 46rem; margin: .5rem 0; }
.soft, figcaption, footer { color: var(--soft); }
.home { --team: var(--home); } .away { --team: var(--away); } .both { --team: var(--both); }

.flag { display: inline-block; flex: none; min-width: 1.75rem; height: 1.3rem; padding: 0 .35rem; text-align: center;
  font: 700 1rem/1.3rem var(--signs); color: black; text-decoration: none; background: var(--team);
  border-left: 3px solid var(--ink); }
.flag.medium { background: white; box-shadow: inset 0 0 0 2px var(--team); }
a:focus-visible, summary:focus-visible { outline: 3px solid var(--look); outline-offset: 2px; }

.clock { margin: 1.75rem 0 0; }
.goals, .minutes { position: relative; height: 1.6rem; font-family: var(--signs); }
.goals { font-weight: 700; } .minutes { color: var(--soft); font-size: .9rem; }
.goals span, .minutes span { position: absolute; transform: translateX(-50%); white-space: nowrap; }
.minutes span:first-child { transform: none; }
.pitch { position: relative; background: var(--grass); }
.pitch > * { position: absolute; }
.stripe { top: 0; bottom: 0; background: var(--stripe); }
.unseen { top: 0; bottom: 0; background: repeating-linear-gradient(45deg, #ffffff59 0 2px, transparent 2px 9px); }
.lines { inset: 5px; border: 2px solid white; }
.later { left: 50%; right: 0; top: 0; bottom: 0; background: #ffffffb8; }
.middle { left: 50%; top: 5px; bottom: 5px; width: 2px; margin-left: -1px; background: white; }
.circle { left: 50%; top: 50%; width: 74px; height: 74px; margin: -37px; border: 2px solid white; border-radius: 50%; }
.goal { top: 0; bottom: 0; border-left: 2px dotted #ffffffc0; }
.event { color: var(--team); font-size: .8rem; line-height: 1; transform: translateX(-50%); }
.pitch .flag { border-left-color: white; }
.pitch .flag::before { content: ""; position: absolute; left: -3px; top: 0; width: 3px; height: 31px; background: white; }
.pitch .flag.west { transform: translateX(calc(-100% + 3px)); border: 0 solid white; border-right-width: 3px; }
.pitch .flag.west::before { left: auto; right: -3px; }
.maybe { height: 4px; background: #ffffffa0; }

.story { margin-top: 2rem; padding: .2rem 0 .2rem 1.25rem; border-left: 6px solid var(--grass); }
.story h2 { margin: 0; } .story p:first-of-type { font-size: 1.2rem; line-height: 1.6; max-width: 50rem; }
.story .flag { min-width: 1.4rem; height: 1.15rem; font-size: .85rem; line-height: 1.15rem; margin-left: .15rem; }
.list { list-style: none; margin: 1rem 0 0; padding: 0; }
.list li { display: grid; grid-template-columns: 2.4rem 6.2rem 1fr; gap: .2rem .8rem; align-items: baseline;
  padding: .55rem 0; border-top: 1px solid var(--line); font-size: 1.1rem; }
.when { font-family: var(--signs); font-weight: 600; }
article { margin-top: 2.5rem; scroll-margin-top: 1rem; }
article:target h3 { box-shadow: -.6rem 0 0 var(--look); }
.picture { overflow-x: auto; margin: 1rem 0; } .picture img { display: block; width: 100%; min-width: 42rem; }
details { margin: .5rem 0; } summary { cursor: pointer; font-weight: 600; }
table { border-collapse: collapse; margin: 1rem 0; } .wide { overflow-x: auto; }
th, td { text-align: left; font-weight: 400; padding: .4rem 1.5rem .4rem 0; border-top: 1px solid var(--line); }
thead th { border: 0; color: var(--soft); } td { font-variant-numeric: tabular-nums; }
footer { margin-top: 4rem; font-size: .9rem; } footer a { color: inherit; }
@media (max-width: 40rem) { .list li { grid-template-columns: 2.4rem 1fr; } .list li > :last-child { grid-column: 1 / -1; } }
@media (prefers-reduced-motion: reduce) { html { scroll-behavior: auto; } }
@media print { article, figure { break-inside: avoid; } main { padding: 0; } }
"""


def lanes(places, apart):
    """Marks that would lie on each other get lanes of their own: one number for each. places: where they are, in order."""
    last, chosen = [], []
    for place in places:
        lane = next((number for number, before in enumerate(last) if place - before >= apart), len(last))
        last[lane:lane + 1] = [place]
        chosen.append(lane)
    return chosen


def sign(number, change, more="", place=""):
    """The flag of a change, and the way to its evidence. White: medium confidence."""
    return (f'<a class="flag {change["team"]} {change["confidence"]}{more}" href="#change-{number}"{place}>{number}</a>')


# ---------------------------------------------------------------- the match as a pitch

def the_clock(record):
    """When does something change, and what else happens? Above the home team, below the away team."""
    minutes = {half["period"]: half["minutes"] for half in record["halves"]}

    def across(period, minute):
        """Where a minute is, in % from the left. Every half has one half of the pitch, however long it is."""
        return round(50 * (period - 1) + 50 * min(minute / minutes[period], 1), 2)

    def part(period, begin, end, kind, more=""):
        left, right = across(period, begin), across(period, end)
        return f'<div class="{kind}" style="left:{left}%;width:{round(right - left, 2)}%{more}"></div>'

    grass, labels = [], ['<span style="left:0%">0\'</span>']
    for period, long in minutes.items():
        for begin in range(BAND, int(long), 2 * BAND):
            grass.append(part(period, begin, begin + BAND, "stripe"))
        labels += [f'<span style="left:{min(across(period, minute), 98)}%">{minute_of_match(period, minute)}</span>'
                   for minute in range(BAND, 46, BAND) if minute < long and (period, minute) != (1, 45)]
        seen = half_of(record, {"period": period})["would_see"]["team"]
        unseen = ((0, seen[0]), (seen[1], long)) if seen else ((0, long),)
        grass += [part(period, begin, end, "unseen") for begin, end in unseen if begin < end]
    labels.append('<span style="left:50%">half-time</span>')
    if 2 not in minutes:
        grass.append('<div class="later"></div>')  # nobody has played there yet

    goals = [(across(event["period"], event["minute"]), f'{event["score"]["home"]}–{event["score"]["away"]}')
             for event in record["events"] if event["kind"] == "goal"]
    row = lanes([place for place, _ in goals], APART * 0.7)
    above = "".join(f'<span style="left:{place}%;top:{-1.2 * lane}rem">{score}</span>'
                    for (place, score), lane in zip(goals, row))
    grass += [f'<div class="goal" style="left:{place}%"></div>' for place, _ in goals]

    flags, height, top = [], {}, EDGE
    for teams in (("home", "both"), ("away",)):
        here = [(number, change, across(change["period"], change["minute"]))
                for number, change in enumerate(record["changes"], start=1) if change["team"] in teams]
        rows = lanes([place for *_, place in here], APART)
        for (number, change, place), lane in zip(here, rows):
            ground = top + LANE * lane
            begin, end = span_of(change, minutes[change["period"]])
            if begin < end:
                flags.append(part(change["period"], begin, end, "maybe", f";top:{ground + 29}px"))
            when = when_in_short(change, minutes[change["period"]])
            flags.append(sign(number, change, " west" if place > NEAR_THE_END else "", f' style="left:{place}%;top:{ground}px" '
                              f'title="{escape(f"{when}: {plainly(record, change)[0]}")}"'))
        top += LANE * max([1, *(lane + 1 for lane in rows)])
        height[teams[0]] = top
        top += EDGE
    for event in record["events"]:
        if event["kind"] in SIGNS:
            place, side = across(event["period"], event["minute"]), "top" if event["team"] == "home" else "bottom"
            grass.append(f'<span class="event {event["team"]}" style="left:{place}%;{side}:8px" '
                         f'title="{escape(with_clubs(record, event["what"]))}">{SIGNS[event["kind"]][0]}</span>')
    deeper = 1.2 * max(row, default=0)
    words = [f"Every flag is a change: {club(record, 'home')} above, {club(record, 'away')} below. A white flag has medium "
             "confidence, and a line at its foot says when it may have been."] if flags else []
    there = {event["kind"] for event in record["events"]}
    words += [f"{mark} = {what}." for kind, (mark, what) in SIGNS.items() if kind in there]
    words.append("Hatched = no decision: there is too little play before it or after it.")
    return f"""<figure class="clock">
<div class="goals" style="margin-top:{deeper:.1f}rem">{above}</div>
<div class="pitch" style="height:{top + EDGE // 2}px">{"".join(grass)}
<div class="lines"></div><div class="middle"></div><div class="circle"></div>
{"".join(flags)}</div>
<div class="minutes">{"".join(labels)}</div>
<figcaption>{escape(" ".join(words))}</figcaption>
</figure>"""


# ---------------------------------------------------------------- what it is, and how we know

def the_story(record, story, model):
    """The match in plain words, by a language model. Behind every change stands its flag, the way to the evidence."""
    if not any(one.by_model for one in story):  # then the list says the same
        return ""
    told = " ".join(f"{escape(one.text)}&nbsp;{sign(one.number, record['changes'][one.number - 1])}" for one in story)
    wrong, left = sum(not one.by_model for one in story), len(record["changes"]) - len(story)
    notes = [f"Told by a language model on this computer ({model}), and not by a person. It gets nothing but the facts below, "
             "and a program checks every name, number and word that it uses."]
    if wrong:
        notes.append(f"It did not get {wrong} of these {len(story)} changes right, so {'it is' if wrong == 1 else 'they are'} "
                     "told in ready-made words.")
    if left:
        notes.append(f"{left} more {'change is' if left == 1 else 'changes are'} only in the list.")
    return f"""<section class="story"><h2>In plain words</h2>
<p>{told}</p>
<p class="soft">{escape(" ".join(notes))}</p></section>"""


def the_list(record):
    """What is it? One sentence for every flag."""
    count = len(record["changes"])
    if not count:
        return "<h2>No change</h2>\n<p>In this match nobody goes to another place, and no team plays in another way, as far as " \
               "the system can see. When it could have seen that stands below.</p>"
    lines = "\n".join(f'<li>{sign(number, change)}'
                      f'<span class="when">{escape(when_in_short(change, half_of(record, change)["minutes"]))}</span>'
                      f'<span>{escape(plainly(record, change)[0])}</span></li>'
                      for number, change in enumerate(record["changes"], start=1))
    return f'<h2>{count} {"change" if count == 1 else "changes"}</h2>\n<ol class="list">\n{lines}\n</ol>'


def before_and_after(record, change):
    """A small table: the shots and the balls won of both teams before a change, and after it."""
    def row(name, what):
        return f"<tr><th>{name}, {escape(club(record, what[1]))}</th>" + "".join(
            f"<td>{change[part][what[0]][what[1]]}</td>" for part in ("before", "after")) + "</tr>"
    rows = "\n".join(row(name, (what, team)) for what, name in (("shots", "Shots"), ("balls_won", "Balls won"))
                     for team in TEAMS)
    before, after = (f"{change[part]['play']:.0f} min" for part in ("before", "after"))
    return f"""<table><thead><tr><th></th><th>before, in {before} of play</th><th>after, in {after}</th></tr></thead>
{rows}</table>
<p class="soft">This comes after the change. That does not prove that it comes from it.</p>"""


def the_evidence(record, pictures):
    """How do you know? For every change when it was, how sure that is, and its pictures. The first one shows what it is."""
    parts = []
    for number, change in enumerate(record["changes"], start=1):
        minutes, (headline, *more) = half_of(record, change)["minutes"], plainly(record, change)
        when = [f"{when_in_words(change, minutes, HALVES[change['period']])}, at {change['score']['home']}–"
                f"{change['score']['away']}. Confidence {change['confidence']}.", *map(capital, or_before_in_words(change))]
        if change["same_time"]:
            when.append(f"At the same time: {with_clubs(record, '; '.join(change['same_time']))}.")
        if change["known"] is not None:
            when.append(f"During the match it would be known at {minute_of_match(change['period'], change['known'])}.")
        first, *others = [f'<div class="picture"><img src="data:image/png;base64,{b64encode(png).decode()}" '
                          f'alt="{escape(words)}"></div>' for place, png, words in pictures if place == number]
        parts.append(f"""<article id="change-{number}">
<h3>{sign(number, change)}<span>{escape(headline)}</span></h3>
<p class="soft">{escape(" ".join(capital(line) for line in when))}</p>
{"".join(f"<p>{escape(line)}</p>" for line in more)}
{first}
<details><summary>{"More pictures, and what" if others else "What"} happens before and after</summary>
{"".join(others)}
{before_and_after(record, change)}</details>
</article>""")
    return "<h2>The evidence</h2>\n<p>In every picture grey is how far it goes up and down when nothing changes, and a colour " \
           "is what there is.</p>\n" + "\n".join(parts) if parts else ""


def what_is_missing(record):
    """What did you miss? When a large change would have been seen, and how often the list is wrong."""
    large, wrong = record["large_change"], record["false_alarms"]
    names = {"team": f"A team drops back by {large['team']} m",
             **{team: f"A player of {club(record, team)} goes {large['player']} m somewhere else" for team in TEAMS}}

    def seen(half, what):
        there = half["would_see"][what]
        if there is None:
            return "no decision"
        begin, end = (minute_of_match(half["period"], minute) for minute in there)
        return f"{'half-time' if there[0] == 0 else begin} to {end}"

    rows = "\n".join(f"<tr><th>{escape(name)}</th>" + "".join(f"<td>{escape(seen(half, what))}</td>" for half in record["halves"])
                     + "</tr>" for what, name in names.items())
    head = "".join(f"<th>{HALVES[half['period']]}</th>" for half in record["halves"])
    view = "".join(f"<td>{half['in_view']} of {half['play']} min of play</td>" for half in record["halves"])
    return f"""<h2>What this page does not know</h2>
<p>Silence does not mean that nothing changes. A change can only be seen with enough play before it and after it. At these times a
large one would be in the list in 9 of 10 matches. At all other times there is no decision, and small changes stay hidden.</p>
<div class="wide"><table><thead><tr><th></th>{head}</tr></thead>
{rows}
<tr><th>Everybody is in view</th>{view}</tr></table></div>
<p>The list can also be wrong. In matches in which nothing changes, 1 in {wrong["any"]} has something in it anyway, and 1 in {
    wrong["high"]} something with high confidence. And it only says what changes. It does not know why.</p>"""


def make_page(record, pictures, story=(), model=""):
    """The page. pictures: [(number of the change, a PNG file as bytes, what it shows in words)], in the order of the record
    story: from teller.tell(), model: who has told it. Without them the page has no story
    """
    title, teams, score = record["title"], [club(record, team) for team in TEAMS], record["score"]
    under = title.rpartition(", ")[2] if record["clubs"] else title  # with the names of the clubs only the date is left
    result = f"{score['home']}–{score['away']}"
    if len(record["halves"]) == 1:
        under += ", first half only"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(f"{teams[0]} {result} {teams[1]}: what changes")}</title>
<style>{STYLE}</style>
</head>
<body>
<main>
<h1><span class="home">{escape(teams[0])}</span> <b>{result}</b> <span class="away">{escape(teams[1])}</span></h1>
<p class="soft">{escape(under)}</p>
{the_clock(record)}
{the_story(record, story, model)}
{the_list(record)}
{the_evidence(record, pictures)}
{what_is_missing(record)}
<footer>
<p>Found by <a href="{REPOSITORY}">Prometheus</a> from the positions of the players and the ball.
{f"Data: {escape(record['source'])}." if record["source"] else ""}</p>
</footer>
</main>
</body>
</html>
"""
