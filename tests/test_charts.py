"""Do the pictures show what the record says? Nobody looks at them here. What is said is worked out again from their parts.

The record is made up (hand_made_record.py), so all of its numbers are known.
"""
import copy

import matplotlib

matplotlib.use("Agg")  # no windows

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import PathCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, Rectangle
from matplotlib.text import Annotation, Text

import report
from hand_made_record import MINUTES, MOVERS, a_record
from prometheus.charts import AS_USUAL, BEFORE, CENTRE, LOOK_HERE, USUAL, draw, pictures, said
from prometheus.drawing import COLORS
from prometheus.record import save_record, validate_record

HOME, AWAY = COLORS["home"], COLORS["away"]


@pytest.fixture
def record():
    """A new one for every test, so a test can change it."""
    return a_record()


@pytest.fixture(autouse=True)
def nothing_stays_open():
    yield
    plt.close("all")


def the_picture(record, number, fact=0):
    """The axes of one picture, after the program has said that the record is right."""
    validate_record(record)
    change = record["changes"][number - 1]
    return draw(record, change, change["facts"][fact]).axes


def same_color(one, other):
    return np.allclose(to_rgb(one[:3] if not isinstance(one, str) else one), to_rgb(other))


def texts(part):
    return [text.get_text() for text in part.findobj(Text) if text.get_text()]


# ---------------------------------------------------------------- a metric over the clock

def dots(ax):
    """Every dot of a chart: (minute, value, seconds of play, how strong its colour is)."""
    found = []
    for cloud in ax.findobj(PathCollection):
        spots = np.ma.filled(cloud.get_offsets(), np.nan)
        sizes, strong = (np.broadcast_to(one, len(spots)) for one in (cloud.get_sizes(), cloud.get_alpha()))
        found += [(*spot, (size - 6) / 2.5, alpha) for spot, size, alpha in zip(spots, sizes, strong)]
    return np.array(found)


def level_line(ax):
    """The thick line in the colour of the team: its corners."""
    line, = (line for line in ax.lines if line.get_linewidth() > 3)
    return line.get_xydata()


def grey_zone(ax):
    """What is usual: (from minute, to minute, lowest, highest), or None."""
    zones = [patch for patch in ax.patches if isinstance(patch, Rectangle) and same_color(patch.get_facecolor(), USUAL)]
    if not zones:
        return None
    zone, = zones
    return zone.get_x(), zone.get_x() + zone.get_width(), zone.get_y(), zone.get_y() + zone.get_height()


def test_the_dots_prove_the_two_levels(record):
    _, without, with_ball = the_picture(record, 2)
    for ax, was, now in ((without, 40, 30), (with_ball, 50, 45)):
        minute, value, play, strong = dots(ax).T
        corners = level_line(ax)
        known = ~np.isnan(value)
        for here, level, corner in ((minute < 20, was, corners[0]), (minute > 20, now, corners[-1])):
            assert np.average(value[known & here], weights=play[known & here]) == pytest.approx(level)
            assert corner[1] == level
        assert corners[1:3].tolist() == [[20, was], [20, now]] and corners[-1][0] == MINUTES
        assert (strong == 0.5).all() and known.sum() == MINUTES - 2 + (was == 40)
    # Only without the ball the half remembers the one before: 41.1 m, for four minutes of play. Its line begins there.
    assert dots(without)[-1].tolist() == [-BEFORE / 2, 41.125, 240, 0.5] and level_line(without)[0][0] == -BEFORE
    assert level_line(with_ball)[0][0] == 0
    assert with_ball.get_xlim() == without.get_xlim() == (-BEFORE, MINUTES)
    assert [label.get_text() for label in with_ball.get_xticklabels()] == ["first\nhalf", "0", "10", "20", "30", "40"]


def test_grey_is_what_is_usual_and_dashed_what_the_ball_explains(record):
    _, without, with_ball = the_picture(record, 2)
    assert grey_zone(without) == (20, MINUTES, 37.5, 42.5) and grey_zone(with_ball) == (20, MINUTES, 47, 53)
    dashed = [line for ax in (without, with_ball) for line in ax.lines if line.get_linestyle() == "--"]
    assert [line.get_xydata().tolist() for line in dashed] == [[[20, 38], [MINUTES, 38]]]
    assert {"40.0 m", "30.0 m", "38.0 m"} <= {*texts(without)} and {"50.0 m", "45.0 m"} <= {*texts(with_ball)}
    marks = [text.get_text() for text in without.figure.legends[0].get_texts()]
    assert marks == ["one minute (larger = more play)", "its level", "the usual ups and downs", "if only the ball had moved"]


def test_what_nobody_knows_is_not_drawn(record):
    for one in (record["changes"][1]["facts"][0][phase] for phase in ("with", "without")):
        one["usual"] = one["expected"] = None
    _, without, with_ball = the_picture(record, 2)
    assert grey_zone(without) is grey_zone(with_ball) is None
    assert [text.get_text() for text in without.figure.legends[0].get_texts()] == [
        "one minute (larger = more play)", "its level"]


def test_two_numbers_never_lie_on_each_other(record):
    # What the ball explains is exactly what it is: 30 m. But the two numbers stand apart.
    record["changes"][1]["facts"][0]["without"]["expected"] = 30.0
    _, without, _ = the_picture(record, 2)
    now, other = (text for text in without.texts if text.get_text() == "30.0 m")
    boxes = [text.get_window_extent() for text in (now, other)]
    assert not boxes[0].overlaps(boxes[1])
    line, = (line for line in without.lines if line.get_linestyle() == "--")
    assert line.get_ydata().tolist() == [30, 30]


def test_the_strip_shows_what_else_happens_and_when_it_was(record):
    strip, *_ = the_picture(record, 2)
    marks = {(line.get_marker(), *line.get_xydata()[0]): line.get_color() for line in strip.lines
             if line.get_marker() in "o^s"}
    # Only what happens in this half, and no yellow cards. At 20:00 is the best moment of the change.
    assert marks == {("o", 5.2, 2): HOME, ("^", 20.5, 1): AWAY, ("s", 33.3, 1): "darkred", ("o", 20, 0): "#d95f02"}
    assert "1–0" in texts(strip) and [label.get_text() for label in strip.get_yticklabels()] == [
        "FC Eins", "SV Zwei", "When it was"]
    wide, = (line for line in strip.lines if line.get_linewidth() == 6)
    assert [*wide.get_xdata()] == [18, 23]


def test_a_slow_change_takes_its_time_and_has_no_best_moment(record):
    # One meter less in every minute from 16:00 to 26:00.
    fact = record["changes"][1]["facts"][0] | {"begin": 16, "end": 26, "minute": 21, "pace": "little by little"}
    record["changes"][1]["facts"] = [fact]
    for phase, was in (("with", 50.0), ("without", 40.0)):
        fact[phase]["now"] = was - 10
        fact["chart"][phase] |= {"before": None, "values": [was - min(max(minute - 15.5, 0), 10) for minute in range(MINUTES)]}
    strip, without, _ = the_picture(record, 2)
    wide, = (line for line in strip.lines if line.get_linewidth() == 6)
    assert [*wide.get_xdata()] == [16, 26]
    assert not any(line.get_color() == "#d95f02" for line in strip.lines if line is not wide)
    assert level_line(without).tolist() == [[0, 40], [16, 40], [26, 30], [MINUTES, 30]]
    assert grey_zone(without)[0] == 16 and without.get_xlim() == (0, MINUTES)
    assert said(record, record["changes"][1], fact)[2][0].startswith("Second half, little by little from about 16:00 to 26:00")


def test_the_minutes_of_another_change_are_pale(record):
    # In the last eight minutes the team is as wide as before again. That is the next change, and not behind this one.
    fact = record["changes"][1]["facts"][0]
    fact["until"], fact["chart"]["behind"] = 40, [0, 40]
    for phase in ("with", "without"):
        fact["chart"][phase]["values"][40:] = [50.0] * 8
    _, without, with_ball = the_picture(record, 2)
    for ax in (without, with_ball):
        minute, *_, strong = dots(ax).T
        assert (strong == np.where(minute > 40, 0.15, 0.5)).all()
        assert level_line(ax)[-1][0] == grey_zone(ax)[1] == 40
        note, = (text for text in ax.texts if text.get_text() == "another\nchange")
        assert note.get_position()[0] == 44


# ---------------------------------------------------------------- the answers behind a count

def columns(ax):
    """Every column of a chart: {minute: (how high it is, its colour)}."""
    return {round(bar.get_x() + bar.get_width() / 2, 6): (bar.get_height(), bar.get_facecolor()[:3])
            for bars in ax.containers for bar in bars}


def test_the_points_can_be_counted_in_the_picture(record):
    _, without, with_ball = the_picture(record, 3, 1)
    strong = {ax: [minute for minute, (_, color) in columns(ax).items() if same_color(color, HOME)]
              for ax in (without, with_ball)}
    # At 32:00 nobody has played since 31:00, at 33:00 it is for another reason, and at 20:00 it was long ago.
    assert strong == {without: [34, 35, 36], with_ball: [30, 31]}
    assert sum(map(len, strong.values())) == record["changes"][2]["facts"][1]["points"]
    grey = [minute for minute, (_, color) in columns(with_ball).items() if same_color(color, AS_USUAL)]
    assert {*columns(with_ball)} - {*grey} == {20, 30, 31, 32, 33}
    assert 10 in grey and columns(with_ball)[10][0] == 1                       # exactly on the edge is still as usual
    assert columns(without)[36][0] == 1.01 and without.get_ylim()[1] > 2.6     # and the highest one fits in
    assert "The ten places: moved by 5.1 m" in texts(without)
    assert "Width: 41.0 m, normally 50.0 m" in texts(with_ball)
    assert "not as usual: these 5 count" in texts(without.figure)


def test_where_nobody_has_answered_it_is_hatched(record):
    _, without, with_ball = the_picture(record, 3, 1)
    for ax, hatched in ((without, [(0, 4.5)]), (with_ball, [(0, 4.5), (24.5, 25.5)])):
        assert [(patch.get_x(), patch.get_x() + patch.get_width()) for patch in ax.patches if patch.get_hatch()] == hatched
        assert ax.get_xlim() == (0, MINUTES)
    record["changes"][2]["facts"][1]["with"] = None                              # all points are without the ball
    record["changes"][2]["facts"][1]["points"] = 3
    for name in ("score", "what"):
        record["as_usual"][0][name] = [None] * len(record["as_usual"][0][name])
    assert len(the_picture(record, 3, 1)) == 2


# ---------------------------------------------------------------- on the pitch

def players_on(ax):
    """Everybody on a map: [(his number, meters ahead of the centre of the team, meters to the left, his colour)]."""
    spots = [(*cloud.get_offsets()[0], cloud.get_facecolor()[0][:3]) for cloud in ax.findobj(PathCollection)]
    return [(text.get_text(), x - CENTRE, y, color) for text, (x, y, color) in zip(ax.texts, spots)]


def circles(ax):
    """What is usual: [(meters ahead, meters to the left, how large)] of every grey circle."""
    return [(circle.center[0] - CENTRE, circle.center[1], circle.radius) for circle in ax.findobj(Circle)
            if same_color(circle.get_facecolor(), USUAL)]


def test_who_goes_where(record):
    before, after = the_picture(record, 3)
    fact = record["changes"][2]["facts"][0]
    for ax, name in ((before, "was"), (after, "now")):
        there = {one["player"].split()[0]: one[name]["without"] for one in fact["chart"]["players"] if one[name]}
        assert {number: [x, y] for number, x, y, _ in players_on(ax)} == there and len(there) == 10
        yellow = {number for number, *_, color in players_on(ax) if same_color(color, LOOK_HERE)}
        assert yellow == {"5", "31"} and all(same_color(color, HOME) for number, *_, color in players_on(ax)
                                             if number not in yellow)
    assert circles(before) == [] and not any(isinstance(text, Annotation) for text in before.texts)
    # The arrow begins in the middle of the grey, goes as far as it is said, and ends where he stands then.
    arrows = [text for text in after.texts if isinstance(text, Annotation)]
    for arrow, grey, (*_, meters, usual), move in zip(arrows, circles(after), MOVERS.values(), fact["moves"], strict=True):
        start, end = (np.subtract(spot, (CENTRE, 0)) for spot in (arrow.xyann, arrow.xy))
        assert start.tolist() == move["was"] == [*grey[:2]] and end.tolist() == move["now"] and grey[2] == usual
        assert np.hypot(*(end - start)) == pytest.approx(meters)
    assert [ax.get_title(loc="left") for ax in (before, after)] == ["Before, without the ball", "After, without the ball"]


def test_a_move_is_drawn_in_the_phase_in_which_it_was_measured(record):
    fact = record["changes"][2]["facts"][0]
    fact["moves"][1]["phase"], fact["moves"][1]["usual"] = "with", None
    axes = the_picture(record, 3)
    assert [ax.get_title(loc="left") for ax in axes] == ["Before, without the ball", "After, without the ball",
                                                         "Before, with the ball", "After, with the ball"]
    assert [[number for number, *_, color in players_on(ax) if same_color(color, LOOK_HERE)] for ax in axes] == [
        ["5"], ["5"], ["31"], ["31"]]
    assert [len(circles(ax)) for ax in axes] == [0, 1, 0, 0]                     # nobody knows how far he usually strays


def test_how_far_the_ten_places_are_away(record):
    axes = the_picture(record, 1)
    for first, second, usual in ((axes[0], axes[1], 3.5), (axes[2], axes[3], 4.1)):
        lines = [line.get_xydata() for line in second.lines if line.get_linewidth() == 2.2]
        assert np.mean([np.hypot(*(end - start)) for start, end in lines]) == pytest.approx(5) and len(lines) == 10
        # Every line begins at a place of the first half, in the middle of the grey, and ends at one of the second half.
        places = [[(x, y) for _, x, y, _ in players_on(ax)] for ax in (first, second)]
        assert [[tuple(point - (CENTRE, 0)) for point in ends] for ends in zip(*lines)] == places
        assert circles(second) == [(*place, usual) for place in places[0]] and circles(first) == []
        # Number 2 is the one who stands most on two of them. Both are there.
        assert [number for number, *_ in players_on(second)].count("2") == 2
    assert [ax.get_title(loc="left") for ax in axes[:2]] == [
        "First half, without the ball", "Second half, without the ball: 5.0 m away (usual: up to 3.5)"]
    assert not any(same_color(color, LOOK_HERE) for ax in axes for *_, color in players_on(ax))


def test_who_has_moved_for_another_formation_is_yellow(record):
    moves = copy.deepcopy(record["changes"][2]["facts"][0]) | {"team": "away"}
    record["changes"][0]["facts"].append(moves)
    for ax in the_picture(record, 1):
        assert {number for number, *_, color in players_on(ax) if same_color(color, LOOK_HERE)} == {"5", "31"}


def test_nobody_gets_lost_beside_the_picture(record):
    for one in record["changes"][2]["facts"][0]["chart"]["players"]:
        if one["player"] == "14 K":
            one["now"] = {"with": [40.0, 33.0], "without": [40.0, 33.0]}
    _, after = the_picture(record, 3)
    assert not any(cloud.get_clip_on() for cloud in after.findobj(PathCollection))


# ---------------------------------------------------------------- what is said

def test_the_headline_and_when_it_was(record):
    record["changes"][0]["unseen_since"] = 30
    told = [said(record, change, fact) for _, change, fact in pictures(record)]
    assert told == [
        ("SV Zwei stands in another way since half-time", ["The ten places: moved by 5.0 m with the ball, 5.0 m without it"],
         ["At half-time, at 1–0, confidence high", "or before that: in the first half nobody could have seen it after 30:00",
          "At the same time: substitution, away (14 K for 10 J)"]),
        ("SV Zwei: width 40.0 m → 30.0 m without the ball", ["50.0 m → 45.0 m with the ball"],
         ["Second half, 20:00 (possible from 18:00 to 23:00), suddenly, at 1–0, confidence high"]),
        ("FC Eins: 2 players go to another place",
         ["5 A. van Berg goes from back to front left, 30 m", "31 B. Tal goes from back to front left, 15 m"],
         ["Second half, 25:00, at 1–0, confidence high"]),
        ("FC Eins is not as usual from 30:00 to 36:00",
         ["5 answers \"not as usual\". It would last with 9, but the half is over"],
         ["Second half, at 1–0, confidence high"])]


def test_every_fact_says_its_own_time(record):
    # The players have moved at 25:00 and 27:00. The width has changed at 20:00. That all of it is one change does not matter.
    moves, width = record["changes"][2]["facts"][0], record["changes"][1]["facts"][0] | {"team": "home", "pace": ""}
    moves["moves"][1]["minute"] = 27
    change = record["changes"][2] | {"kind": "team", "earliest": 25, "latest": 27, "facts": [width, moves]}
    assert [said(record, change, fact)[2][0].split(", at")[0] for fact in change["facts"]] == [
        "Second half, 20:00 (possible from 18:00 to 23:00), suddenly or little by little", "Second half, 25:00 to 27:00"]
    assert said(record, change, moves)[1][1] == "31 B. Tal goes from back to front left, 15 m (27:00)"
    alone = moves | {"moves": moves["moves"][:1]}
    assert said(record, change, alone)[:2] == ("FC Eins: 5 A. van Berg goes from back to front left, 30 m", [])


def test_a_match_without_names(record):
    record |= {"clubs": None, "source": None}
    change = record["changes"][1]
    assert said(record, change, change["facts"][0])[0] == "Away team: width 40.0 m → 30.0 m without the ball"
    strip, *_ = the_picture(record, 2)
    assert [label.get_text() for label in strip.get_yticklabels()] == ["Home team", "Away team", "When it was"]
    assert not any("Data" in text for text in texts(strip.figure))
    *_, after = the_picture(a_record(), 3)
    assert any(text.endswith("It attacks to the right.   Data: nobody, it is made up") for text in texts(after.figure))


@pytest.mark.parametrize("number, fact", [(1, 0), (2, 0), (3, 0), (3, 1)])
def test_everything_fits_into_the_picture(record, number, fact):
    # The longest names, and many players who move.
    record["clubs"] = dict.fromkeys(("home", "away"), "1. Fußball-Club Kaiserslautern-Mönchengladbach")
    for change in record["changes"]:
        change["same_time"] = ["substitution, home (12 Kwadwo Duah-Hansen for 23 Shinta Appelkamp-Müller)"] * 4
    players = record["changes"][2]["facts"][0]
    for one in players["chart"]["players"][:9]:
        one["goes"] = True
    players["moves"] = [players["moves"][0] | {"player": one["player"], **{name: one[name]["without"] for name in (
        "was", "now")}} for one in players["chart"]["players"][:9]]
    figure = the_picture(record, number, fact)[0].figure
    figure.canvas.draw()
    for text in figure.findobj(Text):
        if text.get_text() and text.get_visible():
            box = text.get_window_extent()
            assert box.x0 >= 0 and box.y0 >= 0 and box.x1 <= figure.bbox.x1 and box.y1 <= figure.bbox.y1, text.get_text()


# ---------------------------------------------------------------- report.py

def test_the_program_only_needs_the_record(record, capsys, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)                                                  # there is no match here, and no data
    with pytest.raises(FileNotFoundError, match="Nobody has looked at J03WPY yet.*python main.py J03WPY"):
        report.main("j03wpy")
    save_record("reports/J03WPY.json", record)
    folder = tmp_path / "reports" / "J03WPY"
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
        "  reports/J03WPY/3b.png  FC Eins is not as usual from 30:00 to 36:00"]
    assert not plt.get_fignums()                                                 # nothing stays in memory


def test_the_program_says_what_is_wrong(record, capsys, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    save_record("reports/J03WPY.json", record | {"changes": []})
    report.main("J03WPY")
    assert capsys.readouterr().out == "FC Eins - SV Zwei, 2 January 2027: nothing changes\n"
    path = tmp_path / "reports" / "J03WPY.json"
    path.write_text(path.read_text(encoding="utf-8").replace('"version": 2', '"version": 1'), encoding="utf-8")
    with pytest.raises(ValueError, match="format 1, but this program reads format 2.*python main.py J03WPY"):
        report.main("J03WPY")
    with pytest.raises(ValueError, match="There is no match 'J03WMX'"):           # that one stays closed
        report.main("J03WMX")
