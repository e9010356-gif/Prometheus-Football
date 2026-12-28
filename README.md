# Prometheus Football

**When does a team change its tactics, and how? Prometheus is being built to answer that from the positions of the players, with evidence.**

Big clubs have analyst teams for this. Lower-league and academy coaches usually have nobody. Prometheus aims to give them the same kind of analysis: from open data today, and later from a tactical camera, a phone recording or a TV broadcast.

The goal is not to put a label such as "4-3-3" on a team. It is to follow its shape through the match, tell lasting changes from short ups and downs, and back every conclusion with numbers and pictures on the pitch.

![The ten places of a team before and after a change of tactics](docs/images/day20_before_and_after.png)
*A change of tactics that no substitution announces: the away team of an open sample match without the ball, attacking to the right. At 40:03 the ball goes out, and until half-time three players stand somewhere else. Found from the positions alone.*

## What it has found so far

All from open data, checked on the pitch and against the event data. The numbers, more pictures and the doubts are in **[docs/findings.md](docs/findings.md)**.

### A team can change without a substitution

That is the picture above. Of 182 comparisons of ten minutes with the next ten, this is where the places of a team move most.

### A substitution can change more than one name

At all six home substitutions of two matches the substitute plays 15 to 36 m from the place of the player he replaces, and teammates move over. At all four away substitutions he takes exactly that place.

![Every substitution of the match on the pitch](docs/images/day19_substitutions.png)
*Every substitution of the match (top: home, bottom: away). Yellow = the substitute, dashed = the place of the player he replaces, arrow = a teammate who moves over.*

### Closing takes five seconds, opening ten

That is how long a team needs to get narrow after losing the ball, and wide after winning it.

![All turnovers laid on top of each other](docs/images/day18_seconds_after.png)
*All 130 turnovers, lined up on the moment in which the ball changes hands. Top: how the width and the back line change from there. Bottom: what becomes of the lost balls.*

### One team has two shapes

With the ball it is about 11 m wider than without it. One average over the whole match belongs to neither.

![The whole match: who has the ball, the width of the home team, and the pressure on the ball](docs/images/day17_phases.png)
*Top: who has the ball (white = the game is stopped). Middle: the width of the home team with the ball, without it, and as one average. Bottom: how far the nearest player of each team is from the ball while the opponents have it.*

### A "change at half-time" can be dead time

One back line seemed to drop by 6 m. Without the stoppages, 45% of the match, 2 m of it are left.

### After half-time, one team is not the same any more

The home team plays as before. The away team is farther from the ball, its places have moved, and four of its players have swapped them, although nobody has come on.

![Every metric in both halves, and the away team after half-time](docs/images/day23_half_time.png)
*Left: every metric in the first and in the second half. The darker, the farther apart; bold = more than the usual ups and downs. Right: the away team without the ball after half-time. Yellow = stands on another place than in the first half.*

### A camera has to show 60 m of the pitch

The match was played again, seen by cameras that follow the ball and show only a part of the pitch, and one team began to play 5 m deeper. With every player in view the system notices that in 84% of the moments, with 60 m in the picture still in 72%, and with 50 m only in 14%. It does not cry wolf then, it goes blind. And it says so: low confidence, or no decision.

![One moment in the pictures of two cameras, and what the system says when a team drops by 5 m](docs/images/day24_camera.png)
*Left: the same moment with 60 m and with 40 m of the pitch in the picture; dashed = out of view. Right: what the system says when one team drops by 5 m.*

## How it works

1. **Read** the positions of all players and the ball, 25 times per second, into one common format. The rest does not care where they came from: the same match, written in the files of the German Bundesliga, gives the same answers.
2. **Sort the moments.** Who has the ball, and is the game on? Worked out from the positions alone; the event data agrees 97% and 99% of the time.

   ![Who has the ball, on the pitch and from the distances](docs/images/day16_who_has_the_ball.png)
   *32 seconds of the match. Left: the path of the ball in the colour of the team that has it. Right: the distances behind the answer.*

3. **Measure** both teams in every moment, with and without the ball: width, depth, compactness, back line, goalkeeper, pressure on the ball, and the ten places of the team with whoever stands there.

   ![Team shape in three random moments](docs/images/day10_shape_check.png)
   *Three random moments: the area of the home team (red), its centre (X), its depth and width (yellow box); the away team in blue.*

4. **Learn what is normal** for each team from the first 15 minutes of a half, and how far the last minutes may be from it. Most ups and downs mean nothing, and the system has to know how large those are.

   ![Three metrics of the away team without the ball, with what is normal for it](docs/images/day22_normal_range.png)
   *The away team without the ball: the last 5 minutes (blue) and its normal range (grey). The width stays normal nearly all the time. The back line leaves the range shortly before 40:00 of the first half, the pressure on the ball after the 3–1.*

5. **Score** the distance: does the team still play as usual? 1 is the edge. When nothing has changed, 19 of 20 moments are below it. Measured with shuffled matches, in which nothing can have changed. Every score says how sure it is: high, medium or low confidence, or "no decision" with the reason.

   ![Both teams in the same minutes: one as usual, one not](docs/images/day23_score.png)
   *The same five minutes, without the ball. The home team (red) plays as usual, the away team (blue) does not: all its metrics are normal, but its ten places have moved.*

   ![The score of both teams with and without the ball through the whole match](docs/images/day25_score.png)
   *The whole match, one column per minute: grey = as usual, coloured = not. The home team stays normal, the away team leaves its normal again and again. At 38:00 of the first half both teams leave it at once: there [the game has moved, not the team](docs/how-it-works.md#the-score-through-the-match).*

6. **Decide whether it lasts.** Once per minute there are two answers, with the ball and without it. Every "not as usual" is a point, and a usual minute sets the count back to 0. 8 points are hardly a coincidence any more: in shuffled matches that happens in 1 of 41.

   ![The count of both teams through the whole match](docs/images/day26_lasting.png)
   *One brick = one answer "not as usual". Only one tower gets high enough: the away team after its change of tactics at 40:03, the one in the first picture above. Everything else is over after a few minutes. Grey = the game has moved, not the team.*

7. *Next:* find out **when exactly** a change begins, also a slow or a small one, and write a **report** with the evidence.

It is made to run during a match: played as if it were live, a recording gives the same numbers, at most 8 s later. Every rule in detail: **[docs/how-it-works.md](docs/how-it-works.md)**

## Design rules

- Moments with and without the ball are never averaged together; each is compared with its own kind.
- Only fresh data feeds a decision. Missing data is never filled with the team's normal shape; estimates are marked as low-confidence context.
- Below a confidence threshold the system answers "no decision" instead of guessing.
- An LLM may turn the structured evidence into sentences, but it never makes the decision. Evidence and interpretation are shown separately.

## Status

| version | input | |
|---|---|---|
| **V0** | open tracking and event data: the core engine | **now: week 4 of 6** |
| V1 | video of a fixed wide-angle tactical camera | planned |
| V2 | phone camera, for lower leagues and academies | planned |
| V3 | TV broadcast, wide shots only | planned |

Done in V0: reading, sorting, measuring, comparing, the normal profile of each half with and without the ball, the deviation score through the match, what is behind it, how sure it is, whether it lasts, and a reader for the open Bundesliga data. Next: five matches of the same Bundesliga team, the exact beginning of a change, and slow changes (CUSUM, EWMA, `ruptures`) → evidence report.

## Quick start

Python 3.10+.

```bash
git clone https://github.com/e9010356-gif/Prometheus-Football.git
cd Prometheus-Football
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"   # the engine, its libraries and pytest

python get_data.py              # two open matches of Metrica Sports, 130 MB
python main.py                  # the whole pipeline: load, check, measure, compare, learn, score, decide
python main.py 2                # the same for the second match
python -m pytest                # automatic tests
python checks/plot_places.py    # figures, for example the first one above
```

There are also five open matches of Fortuna Düsseldorf in the second Bundesliga. The files are large, but each match is packed into one of about 3 MB, and only that one is needed afterwards:

```bash
python get_data.py bundesliga   # 1.8 GB; an interrupted download goes on where it stopped
python main.py J03WOH           # Düsseldorf - Regensburg 4-0, 26 August 2022
```

This reader is new. So far it was tested with a few seconds of a real DFL file and with the two Metrica matches written in the same format. `python checks/check_bundesliga.py` compares what it reads with what DFL and the paper about this data say.

Run everything from the project folder. On Windows it is `py` instead of `python`. Figures are saved to `figures/`, and what is normal for each team to `profiles/`.

## What is where

| | |
|---|---|
| `main.py` | the whole pipeline in one command |
| `get_data.py` | downloads the open matches |
| `src/prometheus/` | the engine |
| `checks/` | figures and tables for checking the engine by eye |
| `tests/` | automatic tests |
| `first_days/` | the scripts of the first week |
| `docs/` | [findings](docs/findings.md), [how it works](docs/how-it-works.md), [the code and its data format](docs/code.md) |

## Data

The data is not included in this repository; `get_data.py` downloads it.

- [Metrica Sports sample data](https://github.com/metrica-sports/sample-data): tracking and event data of two anonymous matches. Thanks to Metrica Sports for publishing it.
- Tracking and event data of the German Bundesliga, season 2022/23, provided by the Deutsche Fußball Liga (DFL) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): Bassek, M., Rein, R., Weber, H., Memmert, D. (2025). An integrated dataset of spatiotemporal and event data in elite soccer. *Scientific Data* 12, 195. <https://doi.org/10.1038/s41597-025-04505-y>. Downloaded from the [copy of PySport](https://huggingface.co/datasets/pysport/idsse-data).
