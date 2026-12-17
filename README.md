# Prometheus Football

Tactical intelligence from football tracking data: measure a team's shape, learn what is normal for that team, and show with evidence when and how its tactics change.

![Movement trails of both teams in the first minute](docs/images/day6_trails_p1.png)
*Metrica Sample_Game_1, first minute: movement trails of both teams (home red, away blue) and the ball. Right panel, 45–60 s: all 20 outfield players move 30–75 m towards the away goal in 15 seconds, which looks like a counter-attack (to be confirmed with event data).*

## Why

Big clubs have analyst teams that turn tracking data into tactical insight. Lower-league and academy coaches usually have nobody to do this. Prometheus aims to give them the same kind of analysis: from open data today, and later from a tactical camera, a phone recording or a TV broadcast.

The goal is not to put a label such as "4-3-3" on a team. It is to follow how the team's shape moves during a match, separate short-term noise from real, lasting changes (including slow drifts), and back every conclusion with numbers and pictures on the pitch.

## Status

**V0, open Metrica Sports data. Week 1 of 6 done.**

Working now:
- Metrica tracking loader: coordinates in meters, a clock that restarts in every period
- A common data format for all future input sources, with a schema check
- Direction normalization: the analyzed team attacks to the right in both halves
- Team-shape metrics: depth, width, the goalkeeper's distance to goal, the gap between the goalkeeper and the last defender
- Every metric is checked visually on a drawn pitch

Next: compactness and defensive line height → possession phases from event data → a normal profile for each half → deviation score → change detection (CUSUM, EWMA, `ruptures`) → evidence report.

## First findings (Sample_Game_1)

![Goalkeeper to last defender gap](docs/images/day6_gk_gap_p1.png)

- **The gap between the goalkeeper and the last defender** is 24.4 m on average in the first minute. At 39 s it is smallest, 14.1 m: an away player has the ball in the home half, the back four has dropped to about 20 m from its goal line and the goalkeeper to the six-yard box. A rise in the home team's depth at that moment is therefore a defensive moment, not an attack.
- **The goalkeeper moves with his back line**: correlation 0.66 in the first minute, 0.92 up to 90 s. At 66 s he is 23 m from his goal line, outside the penalty area.
- **Half to half**: the home team's last defender is 37.6 m from his goal line on average in the first half and 32.3 m in the second; the away team moves the other way (30.9 → 36.6 m). Possession phases and the score are not separated yet, so this is a first look, not a conclusion.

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
pip install -r requirements.txt

# Metrica Sample_Game_1 tracking data, about 33 MB per file
curl -L --create-dirs -o data/raw/Sample_Game_1_RawTrackingData_Home_Team.csv https://raw.githubusercontent.com/metrica-sports/sample-data/master/data/Sample_Game_1/Sample_Game_1_RawTrackingData_Home_Team.csv
curl -L --create-dirs -o data/raw/Sample_Game_1_RawTrackingData_Away_Team.csv https://raw.githubusercontent.com/metrica-sports/sample-data/master/data/Sample_Game_1/Sample_Game_1_RawTrackingData_Away_Team.csv

python main.py              # load the match, check the schema, home team's view
python check_direction.py   # direction check, saves a figure to figures/
```

In Windows PowerShell, type `curl.exe` instead of `curl`.

## Files

| file | what it does |
|---|---|
| `main.py` | Entry point: loads the match, checks the schema, prints a summary in the home team's view |
| `schema.py` | Common data format: columns, schema check, attack direction, direction normalization |
| `metrica_adapter.py` | Metrica CSV → meters, per-period clock, common schema |
| `metrics.py` | Depth, width, goalkeeper's distance to goal, goalkeeper-to-last-defender gap |
| `pitch.py` | 105 × 68 m pitch drawing, origin at the centre spot |
| `check_direction.py` | Average positions per half, raw vs. normalized |
| `check_max_depth.py` | Depth and width drawn on the pitch for the deepest frame, with a speed check |
| `plot_shape.py` | Depth, width and goalkeeper distance over time |
| `plot_two_halves.py` | Both teams at the start of each half |
| `plot_trails.py` | Player and ball movement trails |
| `plot_gk_gap.py` | Goalkeeper-to-last-defender gap on the pitch and over time |
| `day3_width.py` | The first width and length calculation, on one frame |

## Roadmap

- **V0** – open data (Metrica tracking now, event data next): the core engine
- **V1** – fixed wide-angle tactical camera video
- **V2** – phone camera, for lower leagues and academies
- **V3** – TV broadcast, wide shots only

## Data

Tracking data: [Metrica Sports sample data](https://github.com/metrica-sports/sample-data). Thanks to Metrica Sports for publishing it. The data is not included in this repository; the commands above download it.