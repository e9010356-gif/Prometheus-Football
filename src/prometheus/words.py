"""What a record says about a change, in words: for the list of main.py, the pictures of charts.py and the report (page.py).

Only the record is asked (record.py). So all of them say the same, and nothing that was not found.

  club()                the name of a team, and club_in_short() what people call it
  half_of()             the half in which a change is
  facts_about()         what is said about one thing in a change
  when_in_words()       when it was, and how sure that is
  or_before_in_words()  that it may have been earlier, when nobody could see it then
  what_in_words()       what has changed, one line for each part of it
  seen_in_words()       from when to when a change would have been seen

These are exact. Whoever does not work with such data wants them shorter, and in the words of a football match (Day 40):

  minute_of_match()     "62'" and not "period 2, 17:00"
  span_of()             from when to when it goes, or may have been
  when_in_short()       when a change was, in this way
  name_of()             "Karbownik (8)" and not "8 M. Karbownik"
  with_clubs()          "goal for Hansa Rostock" and not "goal, away"
  plainly()             what has changed: a headline, and one sentence for everything else that belongs to it
"""
import math
import re

from prometheus.display import NAMES, in_words
from prometheus.lasting import PHASES, WORDS
from prometheus.match_context import WIDE
from prometheus.pitch import HALF_LENGTH


def clock_in_words(minute):
    """17 -> "17:00", 35.5 -> "35:30"."""
    return f"{int(minute)}:{'30' if minute % 1 else '00'}"


def club(record, team):
    """The name of a team, or "Home team" when nobody knows it."""
    return record["clubs"][team] if record["clubs"] else f"{team.capitalize()} team"


def half_of(record, entry):
    """What a record says about the half in which a change is."""
    return next(half for half in record["halves"] if half["period"] == entry["period"])


def facts_about(entry, about):
    """What is said about one thing in a change of a record: "places", "metric", "players" or "count" (record.py)."""
    return [fact for fact in entry["facts"] if fact["about"] == about]


def when_in_words(entry, minutes, half=None):
    """When a change was, and how sure that is: "period 2, 17:00 (possible from 16:00 to 18:00)".

    entry: one of the changes of a record, minutes: how long this half is, half: what to call it. None: "period 2"
    """
    half, metrics = f"{half or 'period ' + str(entry['period'])}, ", facts_about(entry, "metric")
    moves = [move for fact in facts_about(entry, "players") for move in fact["moves"]]
    pace = metrics[0]["pace"] if metrics and not moves else None
    if entry["latest"] == 0:  # that is before the first minute, and only the second half has something before it
        return "at half-time"
    if pace == "little by little":
        begin, end = metrics[0]["begin"], metrics[0]["end"]
        return half + f"{pace} from about {begin}:00 to " + ("the end" if end >= minutes else f"{end}:00")
    if not moves and not metrics:  # only the count has seen it
        return half + f"between {clock_in_words(entry['earliest'])} and {clock_in_words(entry['latest'])}"
    if len(moves) > 1 and entry["earliest"] < entry["latest"]:
        return half + f"{entry['earliest']}:00 to {entry['latest']}:00"
    one, = (moves or metrics)[:1]
    doubt = f" (possible from {math.floor(one['earliest'])}:00 to {math.ceil(one['latest'])}:00)"
    return half + clock_in_words(one["minute"]) + (doubt if one["earliest"] < one["latest"] else "") + {
        None: "", "": ", suddenly or little by little"}.get(pace, f", {pace}")


def or_before_in_words(entry):
    """What changes at half-time may have changed before that, when nobody could have seen it. One line, or none: a list."""
    since = entry["unseen_since"]
    return [] if since is None else ["or before that: in the first half nobody could have seen it"
                                     + (f" after {since}:00" if since else "")]


def what_in_words(entry):
    """What has changed, one line for each part of it. The first one goes on in the line that says when it was."""
    moves = [move for fact in facts_about(entry, "players") for move in fact["moves"]]
    said = [f"{one['player']} goes {one['words']}" for one in moves]
    places = facts_about(entry, "places")
    if entry["kind"] == "players":
        if len(moves) == 1:
            return said
        lines = [f"{len(moves)} players go to another place"]
    elif entry["kind"] == "both":
        lines = [f"the teams play {'farther apart' if entry['farther'] else 'closer together'}"]
    else:
        lines = ["the team stands in another way" if places else WORDS[entry["kind"]]]
    for one in places:
        lines.append("The ten places: moved by " + ", ".join(
            f"{one[phase]['moved']:.1f} m {words}" for phase, words in (("with", "with the ball"), ("without", "without it"))
            if one[phase]))
    for one in facts_about(entry, "metric"):
        levels = [f"{in_words(one['metric'], one[phase]['was'])} -> {in_words(one['metric'], one[phase]['now'])} "
                  f"{phase} the ball" for phase in PHASES if one[phase]]
        lines.append(f"{one['name']}{', ' + one['team'] if entry['kind'] == 'both' else ''}: {', '.join(levels)}"
                     + (f"; also {', '.join(NAMES[metric] for metric in one['also'])}" if one["also"] else ""))
    same_time = entry["earliest"] == entry["latest"] or not moves
    return lines + [words if same_time else f"{words} ({one['minute']}:00)" for one, words in zip(moves, said)]


def seen_in_words(there):
    """When a change would be seen. there: [from which minute, to which one], or None, as in a record. Only the second half
    has something to compare with from the first minute on"""
    if there is None:
        return "no decision"
    begin, end = there
    return f"{'half-time' if begin == 0 else clock_in_words(begin)} to {clock_in_words(end)}"


# ---------------------------------------------------------------- for everybody

# What a team does when a metric grows, when it shrinks, and what its value is. Nobody has to know the metric.
PLAIN = {
    "width": ("{} plays wider", "{} plays narrower", "{} wide"),
    "depth": ("{} is longer from back to front", "{} is shorter from back to front", "{} long"),
    "stretch_index": ("{} spreads out", "{} moves closer together", "on average {} from the centre of the team"),
    "hull_area": ("{} covers more of the pitch", "{} covers less of the pitch", "{}"),
    "line_height": ("{}'s back line stands farther up", "{}'s back line drops back", "{} from its own goal"),
    "line_opp_gap": ("{}'s back line stands farther from the opponents", "{}'s back line stands closer to the opponents",
                     "{} from the centre of the opponents"),
    "def_mid_gap": ("{} has more room between defence and midfield", "{} has less room between defence and midfield", "{}"),
    "mid_att_gap": ("{} has more room between midfield and attack", "{} has less room between midfield and attack", "{}"),
    "centroid_x": ("{} stands farther up the pitch", "{} stands farther back", "its centre {} from its own goal"),
    "centroid_y": ("{} moves to the left", "{} moves to the right", "its centre {}"),
    "gk_depth": ("{}'s goalkeeper stands farther from his goal", "{}'s goalkeeper stands closer to his goal", "{} from it"),
    "ball_depth": ("{} plays farther from its own goal", "{} plays closer to its own goal", "the ball {} from it"),
    "ball_distance": ("{} stays farther from the ball", "{} gets closer to the ball", "the nearest player {} from it")}
LINES = {"back": "the defence", "middle": "midfield", "front": "the attack"}  # of display.place_in_words()
WITH = {"without": "without the ball", "with": "with the ball"}               # without it a team is easier to read
EXACT = 1  # minute: when a change may have been at any time of more than that, its minute is only "about 61'"


def club_in_short(record, team):
    """What people call a team: "1. FC Nürnberg" -> "Nürnberg", "F.C. Hansa Rostock" -> "Hansa Rostock", "Hamburger SV".

    When nobody knows its name it is "the home team"
    """
    if not record["clubs"]:
        return f"the {team} team"
    names = []
    for name in club(record, team).split():
        letters = len(name) < 6 and sum(sign.isupper() for sign in name) > 1  # FC, F.C., VfL, TSG
        if not any(sign.isdigit() for sign in name) and (names or not letters):
            names.append(name)
    return " ".join(names) or club(record, team)


def with_clubs(record, text):
    """"3 substitutions, home" -> "3 substitutions for Fortuna Düsseldorf"."""
    names = record["clubs"] or {team: f"the {team} team" for team in ("home", "away")}
    return re.sub(r", (home|away)\b", lambda found: f" for {names[found[1]]}", text)


def minute_of_match(period, minute):
    """A minute of a half -> "62'", and "90+3'" when it is over time already."""
    minute = int(minute)
    return f"{45 * (period - 1) + minute}'" if minute <= 45 else f"{45 * period}+{minute - 45}'"


def span_of(change, minutes):
    """From which minute of the half to which one a change goes, or may have been. minutes: how long this half is"""
    slow = [fact for fact in facts_about(change, "metric")[:1] if fact["pace"] == "little by little"]
    return (slow[0]["begin"], min(slow[0]["end"], minutes)) if slow else (change["earliest"], change["latest"])


def when_in_short(change, minutes):
    """When a change was: "62'", "about 61'", "51'–87'" or "half-time". minutes: how long this half is"""
    period, players, (begin, end) = change["period"], facts_about(change, "players"), span_of(change, minutes)
    if end == 0:
        return "half-time"
    when = minute_of_match(period, change["minute"])
    if (begin, end) == (change["earliest"], change["latest"]):  # it does not go on for a while
        if end - begin > (WIDE if players else EXACT):
            return f"about {when}"
        if begin == end or not players:  # several players, one after the other, are told from when to when
            return when
    return f"{minute_of_match(period, begin)}–{minute_of_match(period, end)}"


def name_of(player):
    """What people call a player: "8 M. Karbownik" -> "Karbownik (8)", "12" -> "number 12"."""
    number, *names = player.split()
    if not number.isdigit():  # this source has names of another kind
        return player
    names = " ".join(name for name in names if not name.endswith("."))
    return f"{names} ({number})" if names else f"number {number}"


def way_in_short(move):
    """Where a player goes: "from the left of the defence into midfield", or "5 m to the left"."""
    if move["from"] == move["to"]:
        return move["words"]  # he stays in the same part of the team
    (line, side), (new_line, new_side) = ((LINES[name], where or "centre") for name, _, where in (
        move[place].partition(" ") for place in ("from", "to")))
    if line == new_line:
        return f"from the {side} to the {new_side} of {line}"
    return " into ".join(("from " if first else "") + ("" if where == "centre" else f"the {where} of ") + name
                         for first, name, where in ((True, line, side), (False, new_line, new_side)))


def values_in_short(metric, was, now):
    """Two values of a metric, in whole meters when that is enough to tell them apart: ("40 m", "34 m")."""
    if metric == "centroid_x":  # from its own goal, so that nobody has to think about a minus
        was, now = was + HALF_LENGTH, now + HALF_LENGTH
    if metric in ("hull_area", "centroid_y") or round(was) == round(now):
        return in_words(metric, was), in_words(metric, now)
    return f"{was:.0f} m", f"{now:.0f} m"


def does(metric, was, now):
    """What a team does when a metric goes from one value to another: "{} plays narrower"."""
    return PLAIN[metric][0 if now > was else 1]


def capital(text):
    return text[0].upper() + text[1:]


def plainly(record, change):
    """What has changed, for somebody who does not work with such data: [headline, another sentence, ...].

    The numbers are rounded to meters. The exact ones are in what_in_words(), and in the pictures
    """
    both, headline, more = change["team"] == "both", None, []
    whose = "The two teams" if both else club_in_short(record, change["team"])
    moves = sorted((move for fact in facts_about(change, "players") for move in fact["moves"]), key=lambda move: -move["meters"])
    ways = [f"{name_of(move['player'])} goes {way_in_short(move)}" for move in moves]
    in_short = ", and ".join(ways) if len(ways) < 3 else f"{ways[0]}, and {len(ways) - 1} teammates move, too"

    for fact in facts_about(change, "places"):
        headline = f"{whose} stands in another way since half-time" + (f": {in_short}" if ways else "")
        more.append("On average its ten places have moved by " + " and by ".join(
            f"{fact[phase]['moved']:.1f} m {words}" for phase, words in WITH.items() if fact[phase]) + ".")
    for fact in facts_about(change, "metric"):
        metric, team = fact["metric"], club_in_short(record, fact["team"])
        for phase, words in WITH.items():
            if fact[phase]:
                was, now = values_in_short(metric, fact[phase]["was"], fact[phase]["now"])
                levels = f"{PLAIN[metric][2].format(was)} before, {now} after"
                if headline is None and both:
                    headline = (f"{whose} play {'farther apart' if change['farther'] else 'closer together'}. "
                                f"{team}'s back line: {levels}, {words}")
                elif headline is None:
                    headline = f"{does(metric, fact[phase]['was'], fact[phase]['now']).format(whose)}: {levels}, {words}"
                else:
                    more.append(f"{capital(words)}{f', {team}' if both else ''}: {levels}.")
    if headline is None and ways:
        headline = f"{whose}: {in_short}"
    if len(ways) > 2 or (ways and in_short not in headline):
        more += [capital(f"{way}.") for way in ways]
    if headline is None:  # only the count has seen it
        count, = facts_about(change, "count")[:1]
        phase, words = next((phase, words) for phase, words in WITH.items() if count[phase])
        what, now, normal = (count[phase][name] for name in ("what", "now", "normal"))
        headline = f"{whose} stands in another way, {now:.0f} m from its usual places on average, {words}"
        if what != "places":
            usual, value = values_in_short(what, normal, now)
            headline = f"{does(what, normal, now).format(whose)}: {PLAIN[what][2].format(usual)} as a rule, {value} now, {words}"
    for fact in facts_about(change, "count"):
        begin, end = (minute_of_match(change["period"], fact[name]) for name in ("begin", "end"))
        more.append(f"{fact['points']} checks from {begin} to {end} say that {club_in_short(record, fact['team'])} does not play "
                    f"as usual. {'So it lasts.' if fact['lasts'] else 'Then the half is over.'}")
    return [f"{capital(headline)}.", *more]
