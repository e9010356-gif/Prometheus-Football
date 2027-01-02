"""What a record says about a change, in words: for the list of main.py and for the pictures of charts.py.

Only the record is asked (record.py). So the list and the pictures say the same, and nothing that was not found.

  facts_about()         what is said about one thing in a change
  when_in_words()       when it was, and how sure that is
  or_before_in_words()  that it may have been earlier, when nobody could see it then
  what_in_words()       what has changed, one line for each part of it
  seen_in_words()       from when to when a change would have been seen
"""
import math

from prometheus.display import NAMES, in_words
from prometheus.lasting import PHASES, WORDS


def clock_in_words(minute):
    """17 -> "17:00", 35.5 -> "35:30"."""
    return f"{int(minute)}:{'30' if minute % 1 else '00'}"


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
