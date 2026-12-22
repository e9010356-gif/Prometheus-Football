# Prometheus Football

Tactical intelligence from football tracking data: measure a team's shape, learn what is normal for that team, and show with evidence when and how its tactics change.

![Movement trails of both teams in the first minute](docs/images/day6_trails_p1.png)
*Metrica Sample_Game_1, first minute: movement trails of both teams (home red, away blue) and the ball. Right panel, 45–60 s: the home team wins the ball in its own half at 45 s and is in the away penalty area ten seconds later; all 20 outfield players move 30–75 m towards the away goal in 15 seconds. The attack ends in a corner, and from that corner the home team scores with a header at 1:31 (checked in the event data).*

## Why

Big clubs have analyst teams that turn tracking data into tactical insight. Lower-league and academy coaches usually have nobody to do this. Prometheus aims to give them the same kind of analysis: from open data today, and later from a tactical camera, a phone recording or a TV broadcast.

The goal is not to put a label such as "4-3-3" on a team. It is to follow how the team's shape moves during a match, separate short-term noise from real, lasting changes (including slow drifts), and back every conclusion with numbers and pictures on the pitch.

## Status

**V0, open Metrica Sports data. Week 2 of 6 done.**

Working now:
- Metrica tracking loader: coordinates in meters, a clock that restarts in every period
- A common data format for all future input sources, with a schema check
- Direction normalization: the analyzed team attacks to the right in both halves
- Team shape in every frame: depth, width, block height, flank, compactness (stretch index, convex hull area), back line height and the gaps between the lines
- Goalkeeper in every frame: distance to his goal and to his last defender
- Averages of the last 1, 3 and 5 minutes that only look back, so a live match gives the same numbers, and the normal ups and downs of every metric
- No Python loop over frames: all 145,006 frames of the sample match, both teams, in a few seconds
- One command for the whole pipeline (`main.py`), automatic tests, and every metric checked on a drawn pitch

Next: possession phases from event data, with dead balls left out → a normal profile for each half → deviation score → change detection (CUSUM, EWMA, `ruptures`) → evidence report.

## What it measures

Each metric has one value per frame (25 per second) for each team, in that team's own view: own goal on the left, attacking to the right. The goalkeeper is not part of the team shape; he has his own metrics.

| metric | column | meaning |
|---|---|---|
| depth, width | `depth`, `width` | distance between the outermost outfield players, along and across the pitch |
| block height | `centroid_x` | where the team's centre is along the pitch; above 0 = in the opponent's half |
| flank | `centroid_y` | the side the team leans to; above 0 = its left |
| stretch index | `stretch_index` | average distance of the players from the team's centre; small = compact |
| hull area | `hull_area` | area of the smallest polygon around the outfield players, in m² |
| back line height | `line_height` | distance of the back line (the 4 deepest outfield players) from its own goal line |
| gaps between the lines | `def_mid_gap`, `mid_att_gap` | back line → midfield → attack (the 2 most advanced players) |
| back line to the opponents | `line_opp_gap` | distance from the back line up to the centre of the opponents' outfield players; smaller = the line has pushed up |
| goalkeeper | `gk_goal_distance`, `gk_depth` | distance to the centre of his goal / to his goal line |
| goalkeeper to last defender | `gk_gap` | space between the goalkeeper and the deepest outfield player |

The lines are set by where the players stand in each frame, not by their names, because roles change during a match: in Sample_Game_1, home player 7 starts in midfield and plays at right back in the second half.

![Team shape in three random frames](docs/images/day10_shape_check.png)
*Home team in three random frames: convex hull (red area), centre (X), stretch index (dotted circle), depth × width (yellow box); away team in blue.*

![The three lines in the same frames](docs/images/day11_lines_check.png)
*The same frames: back line (gold), midfield (orange) and attack (red), with the back line's distance from its goal line and the gaps between the lines.*

![Two moments with the same gap between the back line and the opponents](docs/images/day13_line_opp_gap.png)
*Where the back line is on the pitch and how it stands relative to the play are two different questions. In these two moments the home back line (gold) is 40 m apart, but its distance to the opponents' centre (X) is the same 17.4 m.*

## First findings (Sample_Game_1)

The home team won 3–1 and was ahead for almost the whole match. Possession phases are not separated yet and dead balls are still included, so these are first looks, not conclusions.

![Goalkeeper to last defender gap](docs/images/day6_gk_gap_p1.png)

- **A rise in depth can be a defensive moment.** In the first minute the gap between the home goalkeeper and his last defender is 24.4 m on average. At 39 s it is smallest, 14.1 m: an away player has the ball in the home half, the back four has dropped to about 20 m from its goal line and the goalkeeper to the six-yard box. The home team's depth rises at that moment, but the team is defending.
- **The goalkeeper moves with his back line**: correlation 0.66 in the first minute and 0.92 up to 90 s; at 66 s he is 23 m from his goal line, outside the penalty area. Over the whole match, per half: home 0.83 and 0.67, away 0.89 and 0.80.
- **Half to half**: the home team's last defender is 37.6 m from his goal line on average in the first half and 32.3 m in the second, and its goalkeeper is beyond the penalty area line in 32% of the frames in the first half and 17% in the second. The away team moves the other way (last defender 30.9 → 36.6 m). Measured from the opponents' centre, both back lines hardly changed (home 17.8 → 16.8 m, away 17.0 → 17.0 m): the play moved towards the home goal, and the lines moved with it.
- **Normal play moves a lot.** Even as a 5-minute average, the home back line's distance from its own goal line changes by up to 15.4 m from one window to the next (95% of the time; away 15.1 m). Measured from the opponents' centre, the same line stays within 3.4 m, for both teams. This is not measurement jitter, which is only 1–2 mm from frame to frame; it is the game going up and down the pitch. A change only counts when it is larger than these normal ups and downs, or lasts long enough.
- **Without possession phases, block height mostly shows where the ball is.** The block heights of the two teams, each in its own view, mirror each other (correlation −0.98 over the whole match). Compactness is more team-specific: for hull area the correlation between the teams is only 0.20. In-possession and out-of-possession moments have to be separated.
- **A higher back line opens up the team**: the higher the back line, the larger the gap between it and the midfield (correlation 0.43 home, 0.37 away). The lines are closer together when the back line drops.
- **Most extreme values are dead balls.** Of 24 extreme values looked up in the event data (the smallest and largest value of six metrics, for both teams), 20 fall on corners, free kicks, goal kicks, goal celebrations or the end of a half. After each of the four goals, the gap between the scoring team's goalkeeper and its last defender jumps to 41–54 m (1-minute average; half averages 22–25 m): the outfield players celebrate far up the pitch while the goalkeeper stays near his goal. Dead balls will be left out before a normal profile is learned.

![Home back line as 1-, 3- and 5-minute averages](docs/images/day13_windows.png)
*Home back line, average of the last 1, 3 and 5 minutes, same scale in both rows. Top: distance from its own goal line. Bottom: distance to the opponents' centre; the two dips at about 2 and 13 minutes are goal celebrations.*

![Goalkeeper and last defender over the whole match](docs/images/day12_goalkeeper.png)
*Goalkeeper, last defender and the gap between them over the whole match, 1-minute moving averages (home red, away blue). The tall peaks in the bottom row come right after the four goals (first half 1:31; second half 10:48, an own goal that counts for the away team, 12:29 and 18:30 on the chart's clock) and at the end of the match.*

## Common data format

Every input adapter (Metrica now; camera, phone and broadcast video later) produces the same long table, one row per object per frame. The analysis core reads only this table, so it does not depend on where the data came from.

| column | meaning |
|---|---|
| `period` | 1 or 2 |
| `frame` | frame number (Metrica: 25 per second) |
| `timestamp` | seconds since the start of the period |
| `team` | `home`, `away` or `ball` |
| `player_id` | e.g. `Player11`; the ball is `ball` |
| `x`, `y` | meters, origin at the centre spot, x to the right (−52.5 … 52.5), y up (−34 … 34) |
| `confidence` | 0 … 1; Metrica positions are measured, so 1.0 |
| `is_visible` | `False` when the position is unknown |

- A player who is not on the pitch has no row. A missing ball keeps its row with `is_visible = False`. Gaps are never filled with the team's usual positions, because that would hide exactly the changes the system is looking for.
- For analysis, `normalize_direction()` rotates the periods in which the chosen team attacks to the left by 180°: (x, y) → (−x, −y). A rotation keeps the team's left and right flanks; flipping only x would swap them.

![Average positions per half, raw and normalized](docs/images/day7_direction_check.png)
*Average positions per half. Top: raw data, the teams change sides at half-time. Bottom: home team's view, home attacks to the right in both halves and every player stays on his flank (correlation of players' average y between halves: −0.89 raw, +0.89 normalized).*

## Design rules

The system is being built around these rules:
- In-possession and out-of-possession moments are never averaged together; each is compared with its own kind.
- Only fresh data feeds a decision. Missing data is never filled with the team's normal shape; estimates are marked as low-confidence context.
- Below a confidence threshold the system answers "no decision" instead of guessing.
- An LLM may turn the structured evidence into sentences, but it never makes the decision. Evidence and interpretation are shown separately.

## Quick start

Python 3.10+.

```bash
git clone https://github.com/e9010356-gif/Prometheus-Football.git
cd Prometheus-Football
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"   # the engine, its libraries and pytest

# Metrica Sample_Game_1 tracking data, about 33 MB per file
curl -L --create-dirs -o data/raw/Sample_Game_1_RawTrackingData_Home_Team.csv https://raw.githubusercontent.com/metrica-sports/sample-data/master/data/Sample_Game_1/Sample_Game_1_RawTrackingData_Home_Team.csv
curl -L --create-dirs -o data/raw/Sample_Game_1_RawTrackingData_Away_Team.csv https://raw.githubusercontent.com/metrica-sports/sample-data/master/data/Sample_Game_1/Sample_Game_1_RawTrackingData_Away_Team.csv

python main.py                  # the whole pipeline: load, check, measure, average
python -m pytest                # automatic tests
python checks/plot_windows.py   # figures, for example 1-, 3- and 5-minute windows
```

Run everything from the project folder. In Windows PowerShell, type `curl.exe` instead of `curl`. Figures are saved to `figures/`.

## Files

`main.py` runs the whole pipeline. Everything it uses is in the engine:

| `src/prometheus/` | what it does |
|---|---|
| `metrica_adapter.py` | Metrica CSV → meters, per-period clock, common data format |
| `schema.py` | Common data format: columns, schema check, attack direction, direction normalization |
| `shape.py` | Team shape in every frame: depth, width, centre, stretch index, hull area, back line and the gaps between the lines |
| `goalkeeper.py` | Goalkeeper in every frame: distance to his goal, to his goal line and to his last defender |
| `team_metrics.py` | All metrics of both teams in one table per team, plus the gap from the back line to the opponents' centre |
| `time_windows.py` | Averages of the last 1, 3 and 5 minutes (recorded or live) and the normal ups and downs of each metric |
| `pitch.py`, `display.py` | 105 × 68 m pitch drawing, colours and small helpers |

`tests/` holds the automatic tests: small hand-made examples whose answers can be worked out on paper, and the real match (skipped when the data is not downloaded).

| `checks/` | figures and tables for checking the engine by eye |
|---|---|
| `check_direction.py` | Average positions per half, raw vs. normalized |
| `check_shape.py` | Shape metrics drawn on the pitch in three random frames, with an independent second calculation |
| `check_lines.py` | The three lines drawn on the pitch in the same frames, with an independent second calculation |
| `plot_compactness.py` | Block height, flank, stretch index and hull area over the whole match |
| `plot_lines.py` | Back line height and the gaps between the lines over the whole match |
| `plot_goalkeeper.py` | Goalkeeper and last defender over the whole match |
| `plot_windows.py` | 1-, 3- and 5-minute windows, and the gap to the opponents on the pitch |
| `noise_floor.py` | How much every metric moves in normal play, for each window length |
| `play_live.py` | Plays the recorded match as if it were live, second by second, and times it |

`first_days/` keeps the scripts of the first week, written on the original wide Metrica table. `first_days/metrics.py` still serves as an independent check of the goalkeeper metrics.

## Roadmap

- **V0** – open data (Metrica tracking now, event data next): the core engine
- **V1** – fixed wide-angle tactical camera video
- **V2** – phone camera, for lower leagues and academies
- **V3** – TV broadcast, wide shots only

## Data

Tracking data: [Metrica Sports sample data](https://github.com/metrica-sports/sample-data). Thanks to Metrica Sports for publishing it. The data is not included in this repository; the commands above download it. The findings above were also checked against Metrica's event data for the same match; event data becomes part of the code in week 3.
