# Prometheus Football

**When does a team change its tactics, and how? Prometheus is being built to answer that from the positions of the players, with evidence.**

Big clubs have analyst teams for this. Lower-league and academy coaches usually have nobody. Prometheus aims to give them the same kind of analysis: from open data today, and later from a tactical camera, a phone recording or a TV broadcast.

The goal is not to put a label such as "4-3-3" on a team. It is to follow its shape through the match, tell lasting changes from short ups and downs, and back every conclusion with numbers and pictures on the pitch.

![Hansa Rostock without the ball in both halves: number 34 leaves the defence for midfield](docs/images/day27_half_time.png)
*A change of tactics, found from the positions alone: Hansa Rostock without the ball, 10 September 2022, attacking to the right. Yellow = stands on another place in the second half. [A local newspaper](https://www.ddorf-aktuell.de/2022/09/10/von-wegen-letztes-aufgebot-fortuna-duesseldorf-siegt-souveraen-ueber-hansa-rostock-mit-31-20/) saw the same: the coach took one of his three defenders into midfield at half-time.*

## What it has found so far

All from open data: two sample matches of Metrica Sports and five home matches of Fortuna Düsseldorf in the second Bundesliga. Checked on the pitch, against the event data, and where possible against what other people have written down. The numbers, more pictures and the doubts are in **[docs/findings.md](docs/findings.md)**.

### A coach changes his formation at half-time

That is the picture above. Rostock's ten places move by 4.8 m without the ball and by 8.5 m with it. No other of the ten teams in these five matches changes that much in both. In a live match the system knows it after 6 minutes of the second half, and it names the player who has moved up: number 34. Nine minutes later he scores.

### A team that leads 1–0 closes up at the end

In these five matches two changes of a team last. Both come in the last quarter of an hour, and both times it is the team that leads 1–0: without the ball Nürnberg is 32 m wide instead of 40, and Düsseldorf 32 instead of 41. That is not just because they are pushed back: from where the ball is then one would expect 38 to 39 m. No other of the five matches is a 1–0 at that time. Two cases are a first hint, not a rule: Kaiserslautern also closes up late, at 1–1, and St. Pauli, 0–1 down and with ten men, little by little through most of the second half.

![The count of both teams through the match Düsseldorf - Nürnberg](docs/images/day26_lasting_J03WPY.png)
*Düsseldorf – Nürnberg 0–1. Once per minute: does the team play as usual? One brick = one "no", with the ball or without it; a usual minute takes them all away. From nine bricks on the change is lasting.*

### A left back goes into midfield, a centre-back up front

Düsseldorf is 0–1 down against Nürnberg. At 17:00 of the second half number 8 leaves the left side of the defence for midfield, and at 44:00 the centre-back, number 5, goes up front. In the same minute number 31 drops back from midfield into his place. The system finds all of it, with the minute, from the positions alone. [A local newspaper](https://www.ddorf-aktuell.de/2022/10/15/duesseldorf-heimniederlage-kraftlose-fortuna-verliert-01-00-gegen-den-1-fc-nuernberg/) writes in one sentence about three substitutes and about the move of number 8, Karbownik, into the centre. The three came on at 17:32.

![The players who go to another place in the second half of Düsseldorf - Nürnberg](docs/images/day30_moves_J03WPY.png)
*Düsseldorf – Nürnberg, second half. Top: the team after each move, without the ball; the arrow begins at the old place. Bottom: where the player stands in every minute (light = with the ball, dark = without it), and the line with a step that is found.*

### A player seldom moves alone

In the seven matches 34 moves of players are clear without any help. 11 of them were made at half-time. 10 of the other 23 come in the very minute of a goal, a substitution of the same team, a red card or the end of a long stoppage; by luck it would be 4. And somebody has to take the place that a player leaves: six teammates go to another place at the same time, and by luck it would be less than one. The system uses all of this. With such company a move needs less proof, and a live match knows it sooner: when two players swap their places in the minute of a goal or a substitution, both are known after ten minutes in 79% of the tests instead of 56%.

![When players go to another place, and three times a teammate who moves with somebody else](docs/images/day33_company.png)
*Top left: the moves in the middle of a half, and how far each of them is from the nearest event. The other three: players who move together. Yellow = clear without any help, orange = found because a teammate moves, too.*

### One club, two formations

Four times Düsseldorf plays with a back four, and against St. Pauli with a back three. The system sees that this match is the odd one out, and the official team sheets say the same.

![The ten places of Fortuna Düsseldorf in five matches](docs/images/day27_matches.png)
*Düsseldorf without the ball in its five matches, from the positions alone. Yellow = a defender on the official team sheet, which the system does not read.*

### A team can change without a substitution

In one of the sample matches the ball goes out at 40:03, and until half-time three away players stand somewhere else. Of 182 comparisons of ten minutes with the next ten, this is where the places of a team move most.

![The ten places of a team before and after a change of tactics](docs/images/day20_before_and_after.png)
*The away team without the ball, attacking to the right, before and after 40:03.*

### A substitution can change more than one name

At five of the six home substitutions of the two sample matches the substitute plays 16 to 36 m from the place of the player he replaces, and teammates move over. At all four away substitutions he takes exactly that place.

![Every substitution of the match on the pitch](docs/images/day19_substitutions.png)
*Every substitution of the match (top: home, bottom: away). Yellow = the substitute, dashed = the place of the player he replaces, arrow = a teammate who moves over.*

### Closing takes five seconds, opening ten

That is how long a team needs to get narrow after losing the ball, and wide after winning it.

![All turnovers laid on top of each other](docs/images/day18_seconds_after.png)
*All 163 turnovers, lined up on the moment in which the ball changes hands. Top: how the width and the back line change from there. Bottom: what becomes of the lost balls.*

### One team has two shapes

With the ball it is about 10 m wider than without it. One average over the whole match belongs to neither.

![The whole match: who has the ball, the width of the home team, and the pressure on the ball](docs/images/day17_phases.png)
*Top: who has the ball (white = the game is stopped). Middle: the width of the home team with the ball, without it, and as one average. Bottom: how far the nearest player of each team is from the ball while the opponents have it.*

### A "change at half-time" can be dead time

One back line seemed to drop by 6 m. Without the stoppages, 45% of the match, 2 m of it are left.

### After half-time, one team is not the same any more

The same comparison in a sample match. The home team plays as before. The ten places of the away team have moved by 4.3 m, and four of its players have swapped them, although nobody has come on.

![Every metric in both halves, and the away team after half-time](docs/images/day23_half_time.png)
*Left: every metric in the first and in the second half. The darker, the farther apart; bold = more than the usual ups and downs. Right: the away team without the ball after half-time. Yellow = stands on another place than in the first half.*

### A camera has to show 60 m of the pitch

The seven matches were played again, seen by cameras that follow the ball and show only a part of the pitch. With 60 m of it in the picture 25 of the 28 changes are still found, with 50 m 23, and with 40 m 18. The system also says at which times it would have seen a large change. Everywhere else it says "no decision", because nobody should take silence for an answer. And when somebody zooms in during the match, every average is suddenly another one, although no player does anything else. So it only compares what was seen in about the same way.

![One match in the pictures of five cameras, and what is left of the list of changes](docs/images/day37_what_is_left.png)
*Düsseldorf – Nürnberg, seen by worse and worse cameras. Numbers = the changes that are found with the whole pitch in view. Blue = a change like this would be seen at this time, hatched = no decision.*

## How it works

1. **Read** the positions of all players and the ball, 25 times per second, into one common format. The rest does not care where they came from: the same match, written in the files of the German Bundesliga, gives the same answers.
2. **Sort the moments.** Who has the ball, and is the game on? Worked out from the positions alone; in the sample matches the event data agrees 98% and 99% of the time. In the Bundesliga somebody has written down in every frame who has the ball: 92%.

   ![Who has the ball, on the pitch and from the distances](docs/images/day16_who_has_the_ball.png)
   *32 seconds of the match. Left: the path of the ball in the colour of the team that has it. Right: the distances behind the answer.*

3. **Measure** both teams in every moment, with and without the ball: width, depth, compactness, back line, goalkeeper, pressure on the ball, and the ten places of the team with whoever stands there.

   ![Team shape in three random moments](docs/images/day10_shape_check.png)
   *Three random moments: the area of the home team (red), its centre (X), its depth and width (yellow box); the away team in blue.*

4. **Learn what is normal** for each team from the first 15 minutes of a half, and how far the last minutes may be from it. Most ups and downs mean nothing, and the system has to know how large those are.

   ![Three metrics of the away team without the ball, with what is normal for it](docs/images/day22_normal_range.png)
   *The away team without the ball: the last 5 minutes (blue) and its normal range (grey). The width stays normal nearly all the time. The back line leaves the range shortly before 40:00 of the first half, the pressure on the ball after the 3–1.*

5. **Score** the distance: does the team still play as usual? 1 is the edge. When nothing has changed, 19 of 20 moments are below it. Measured with shuffled versions of seven matches, in which nothing can have changed. Every score says how sure it is: high, medium or low confidence, or "no decision" with the reason.

   ![Both teams in the same minutes: one as usual, one not](docs/images/day23_score.png)
   *The same five minutes, without the ball. The home team (red) plays as usual, the away team (blue) does not: all its metrics are normal, but its ten places have moved.*

   ![The score of both teams with and without the ball through the whole match](docs/images/day25_score.png)
   *The whole match, one column per minute: grey = as usual, coloured = not. The two longest times also say why. At 38:00 of the first half both teams leave their normal at once: there [the game has moved, not the team](docs/how-it-works.md#the-score-through-the-match).*

6. **Decide whether it lasts.** Once per minute there are two answers, with the ball and without it. Every "not as usual" is a point, and a usual minute sets the count back to 0. 9 points are hardly a coincidence any more: in shuffled matches that happens in 1 of 36.

   ![How many known changes are called lasting within so many minutes](docs/images/day26_known_changes.png)
   *How much does it find? One team was made to play in another way from a known minute on: how often, and how soon, does the system say that it lasts?*

7. **Find the moment.** Through the averages of every minute goes a line that leaves its level as seldom as possible, in a step or on a slope. Every time it does is a change, of a team or of the place of one player. The system also says from when to when it may have been, and whether it came suddenly or little by little, if that can be told. A change has to be so clear that luck hardly ever makes one: in shuffled matches a team changes in 1 of 147, and a player goes to another place in 1 of 215.

   ![The four changes of a team in seven matches, minute by minute](docs/images/day31_slow.png)
   *Every change of a team in the seven matches. One dot per minute, the larger, the more play; pale = where the middle of the change may be. Triangle = substitution of this team, square = red card, circle = goal.*

   ![How often a known change is found, by the count and by the line, and how far a player has to go](docs/images/day30_known_changes.png)
   *How much does it find? Left: one team was made to play in another way from a known minute on. Grey = the count of step 6 calls it lasting, blue = the search for the moment finds it. Right: one player was put somewhere else.*

8. **Put everything into one list.** What belongs together becomes one entry: a formation and the players who have moved for it, a narrower team and the count that says it lasts. Every entry says when, who, from what to what, the score, what else happened then, how sure that is, and since when a live match has known it. At half-time the system does not wait: it compares the new half with the whole first one from the first minutes on. And below the list it says from when to when it could have seen a change at all.

   ![Every change of the match Düsseldorf - Rostock in one list, next to the clock of the match](docs/images/day34_list_J03WOY.png)
   *Düsseldorf – Rostock 3–1. Dot = when it was, black mark = when a live match knows it. The 2–1 is the goal of number 34.*

   How small may a change be? To find out, changes that were never there were put into the seven matches, 56 times for every size. In 9 of 10 real matches the list has a whole team that drops back by 3.4 m, a back four that does so by 4.5 m, or a player who goes 14 m somewhere else. A back line that creeps back by 20 or 30 cm per minute was found every time. But most changes of less than 2 m stay hidden: normal play moves as much.

   ![What if a back line had crept back by 30 cm per minute?](docs/images/day36_creeping_back.png)
   *What if? From the 60th minute on the back four of Düsseldorf creeps back by 30 cm per minute. Left: the last ten minutes, and where these four really stood. Right: the distance from the back line to the opponents, one dot per minute, and what the system makes of it.*

9. **Keep the evidence.** Every change is saved as a list of facts. A fact can be said in one sentence, and it brings the chart that proves it, with all numbers in it, and with what speaks against it. When a chart does not show what its fact says, the program refuses to save it. So a report, an app or a language model can only tell what has been found ([more](docs/how-it-works.md#one-record-for-the-report)). The report draws these charts. In all of them grey is how far it goes up and down when nothing changes, and a colour is what there is.

   ![Nürnberg becomes narrower: its width in every minute of the second half](docs/images/day39_width.png)
   *The evidence for one change, drawn by the system: Nürnberg closes up. One dot = one minute, dashed = how wide the team would be if only the ball had moved.*

10. **Tell it on one page** that a coach can read in 30 seconds. At the top is the match as a pitch: the clock runs from the left to the right, half-time is the halfway line, and every change is a flag. Then come the same in plain words, one line for each change, the evidence, and at the end what the system could not see. It is one file with all pictures inside, so it can be sent to anybody.

    ![The upper part of the report: the match as a pitch with six flags, and the same in plain words](docs/images/day40_report.png)
    *The upper part of the page about Düsseldorf – Nürnberg. White flag = medium confidence, line at the foot of a flag = when it may have been, hatched = no decision.*

    At the top of the page a small **language model** tells the match in plain words. It runs on the same computer, without the internet, and nothing is sent to anybody. It gets a few facts that are true already, and only says them in other words. A program compares every name, number and word with these facts, and what is wrong does not get on the page. In the seven matches the model told all 28 changes, and every sentence is true ([how](docs/how-it-works.md#in-plain-words)).

It is made to run during a match: played as if it were live, a recording gives the same numbers, and every number is there at most 8 s later. (A change takes some minutes: before that it could be luck.) At half-time the first half alone is enough. Every rule in detail: **[docs/how-it-works.md](docs/how-it-works.md)**

## Design rules

- Moments with and without the ball are never averaged together; each is compared with its own kind.
- Only fresh data feeds a decision. Missing data is never filled with the team's normal shape; estimates are marked as low-confidence context.
- Below a confidence threshold the system answers "no decision" instead of guessing.
- An LLM may turn the structured evidence into sentences, but it never makes the decision, and every sentence is checked. Evidence and interpretation are shown separately.

## Status

| version | input | |
|---|---|---|
| **V0** | open tracking and event data: the core engine | **now: week 6 of 6** |
| V1 | video of a fixed wide-angle tactical camera | planned |
| V2 | phone camera, for lower leagues and academies | planned |
| V3 | TV broadcast, wide shots only | planned |

Done in V0: reading, sorting, measuring, comparing, the normal profile of each half with and without the ball, the deviation score through the match, what is behind it, how sure it is, whether it lasts, when it changes, suddenly or little by little, who goes to another place then and who goes with him, what changes at half-time, how a team stands in its earlier matches, one list of all changes, how small a change it finds, when it could not see one, one record with the evidence for all of that, in numbers and in pictures, and one page that tells it, also in the words of a language model that is checked. All limits are set with seven matches. Two more Bundesliga matches stay closed until the last test before the release, and [what they have to show](docs/last-test.md) is written down already. Next: trying to break the system on purpose.

## Quick start

For a computer that does not have the project yet. It needs Python 3.10 or later.

```bash
git clone https://github.com/e9010356-gif/Prometheus-Football.git
cd Prometheus-Football
python -m venv .venv
```

Now switch this environment on: `.venv\Scripts\Activate.ps1` on Windows, `source .venv/bin/activate` on macOS and Linux. Then `(.venv)` stands at the beginning of the line, and everything else goes into this folder only:

```bash
pip install -e ".[dev]"   # the engine, its libraries and pytest

python get_data.py              # two open matches of Metrica Sports, 130 MB
python get_model.py             # the language model that tells the report, 3.0 GB
python main.py                  # the whole pipeline: load, check, measure, compare, learn, score, decide
python report.py                # one page with everything that was found: reports/Sample_Game_1.html
python main.py 2                # the same for the second match
python -m pytest                # automatic tests
python checks/plot_list.py      # figures, for example the list of all changes
```

Without the language model everything works as well. Then the page has the same facts and pictures, and only the story at the top is missing. `python report.py --no-llm` makes this page also when the model is there.

There are also five open matches of Fortuna Düsseldorf in the second Bundesliga. The files are large, but each match is packed into one of about 3 MB, and only that one is needed afterwards:

```bash
python get_data.py bundesliga   # 1.8 GB; an interrupted download goes on where it stopped
python main.py J03WOH           # Düsseldorf - Regensburg 4-0, 26 August 2022
python main.py J03WOY           # Düsseldorf - Rostock 3-1, 10 September 2022, and so on
python checks/plot_matches.py   # Düsseldorf from match to match, and the picture at the top
```

`python checks/check_bundesliga.py` compares what is read with what DFL and the paper about this data say: frames, goals, goalkeepers, sides, substitutions and red cards are right in all five matches.

Run everything from the project folder. On Windows it is `py` instead of `python`. Figures are saved to `figures/`, what is normal for each team to `profiles/`, and the record of every match, its pictures and its page to `reports/`. The language model is in `models/`, and nothing is installed: to get rid of it, delete this folder.

## What is where

| | |
|---|---|
| `main.py` | the whole pipeline in one command |
| `report.py` | one page that tells what it has found, and proves it |
| `get_data.py` | downloads the open matches |
| `get_model.py` | downloads the language model |
| `src/prometheus/` | the engine |
| `checks/` | figures and tables for checking the engine by eye |
| `tests/` | automatic tests |
| `first_days/` | the scripts of the first week |
| `docs/` | [findings](docs/findings.md), [how it works](docs/how-it-works.md), [the code and its data format](docs/code.md), [the last test](docs/last-test.md) |

## Data

The data is not included in this repository; `get_data.py` downloads it.

- [Metrica Sports sample data](https://github.com/metrica-sports/sample-data): tracking and event data of two anonymous matches. Thanks to Metrica Sports for publishing it.
- Tracking and event data of the German Bundesliga, season 2022/23, provided by the Deutsche Fußball Liga (DFL) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): Bassek, M., Rein, R., Weber, H., Memmert, D. (2025). An integrated dataset of spatiotemporal and event data in elite soccer. *Scientific Data* 12, 195. <https://doi.org/10.1038/s41597-025-04505-y>. Downloaded from the [copy of PySport](https://huggingface.co/datasets/pysport/idsse-data).
