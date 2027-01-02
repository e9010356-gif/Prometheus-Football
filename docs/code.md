# The code

- [The common data format](#the-common-data-format): what a new data source has to deliver
- [The record of a match](#the-record-of-a-match): what the system hands over, to whoever tells it or shows it
- [The files](#the-files): what is where
- [Checking](#checking): how the numbers are tested

## The common data format

Every input adapter (Metrica and DFL now; camera, phone and broadcast video later) produces the same two tables. The engine reads only these, so it does not depend on where the data came from.

**Positions**, one row per object per frame:

| column | meaning |
|---|---|
| `period` | 1 or 2 |
| `frame` | frame number (both sources: 25 per second). The second half goes on counting where the first one ends |
| `timestamp` | seconds since the start of the period |
| `team` | `home`, `away` or `ball` |
| `player_id` | e.g. `Player11`, or with a name `33 F. Kastenmeier`; the ball is `ball` |
| `is_goalkeeper` | `True` for a goalkeeper. A source that does not tell (Metrica) can ask `goalkeeper.find_goalkeepers()`, which looks who stands behind all the others |
| `x`, `y` | meters, origin at the centre spot, x to the right (−52.5 … 52.5), y up (−34 … 34) |
| `confidence` | 1 = measured; less = a guess, and how likely it is right to within 1 m; 0 = unknown. A source that does not tell which positions are filled in (Metrica) can ask `confidence.mark_guesses()` |
| `is_visible` | `False` when the position is unknown, or a guess that is more likely wrong than right, and for the ball while a source says that the game is stopped (DFL). Nothing is measured with such a row |

- The rows are in time order, like a live stream. `schema.validate()` refuses a table that is not.
- A player who is not on the pitch has no row. A player who is on the pitch but out of view, and a missing ball, keep their rows with `is_visible = False`: the system has to know how many players it does not see. Gaps are never filled with the team's usual positions, because that would hide exactly the changes the system is looking for.
- For analysis, `normalize_direction()` rotates the periods in which the chosen team attacks to the left by 180°: (x, y) → (−x, −y). A rotation keeps the team's left and right flanks; flipping only x would swap them.

![Average positions per half, raw and normalized](images/day7_direction_check.png)
*Average positions per half. Top: raw data, the teams change sides at half-time. Bottom: home team's view, home attacks to the right in both halves and every player stays on his flank (correlation of players' average y between halves: −0.89 raw, +0.89 normalized).*

**Events**, one row per event, with the frames, the clock and the coordinates of the positions:

| column | meaning |
|---|---|
| `period` | 1 or 2 |
| `type`, `outcome` | what happened and how it ended (next table) |
| `team`, `player_id`, `receiver_id` | who did it, and the teammate who got the ball |
| `frame`, `timestamp`, `start_x`, `start_y` | the start |
| `end_frame`, `end_timestamp`, `end_x`, `end_y` | the end: when and where the ball arrives. The place is empty when a source does not tell it (DFL) |

| type | meaning | outcomes |
|---|---|---|
| `pass` | the player had the ball and played it | `complete`, `incomplete`, `out` |
| `touch` | first contact in a duel or while cutting out a pass | the same |
| `clearance` | kicked away from danger, meant for nobody | the same |
| `lost` | gone without a kick | `tackled`, `stopped` |
| `shot` | an attempt on goal | `goal`, `saved`, `blocked`, `off_target` |
| `own_goal` | `team` is the player's own team | `goal` |
| `recovery` | the team wins the ball | `interception`, `tackle`, `save`, `block`, `loose_ball` |
| `duel` | two players fight for the ball | `won`, `lost`, `even` |
| `fouled` | the player is fouled | `free_kick` |
| `restart` | the ball comes back into play | `kick_off`, `throw_in`, `free_kick`, `corner`, `penalty`, `goal_kick` |
| `card` | the referee shows a card | `yellow`, `red` |

In the sample match all 1,664 events with a position start exactly where the tracking data has that player in that frame (to within 0.62 m; Metrica rounds event positions to a hundredth of the pitch).

**DFL files** of the Bundesliga need three more steps. How well they work was tested with the two Metrica matches, written in the DFL format.

- *One small file.* The positions of a match are 350 to 420 MB of text. `get_data.py` reads them once and packs the whole match into `data/raw/<match>.zip`, about 3 MB. It keeps, for every player and the ball, the frame numbers and the positions in whole centimeters, for the ball also its height, who has it and whether the game is on, and the two other files as they are.
- *Filled-in positions.* With whole centimeters a real player seems to be on a straight line much more often than with millimeters. Asking for 1 s on a line would call 24% of the real positions in open play filled in. DFL positions have to be on it for 4 s: that is wrong for 0.07%, and still finds 98% or more of the gaps that matter.
- *The event clock.* People write the events down while they watch, a second or two off and not always equally much; in the five matches they are 0.8 to 2.0 s too early. A pass happens when the ball leaves the feet of this player, and the positions know when that is. So what is usual in each half is taken away, and every pass, shot and ball win moves to the nearest such moment, by 3 s at most. For the shots DFL has worked out the frame itself, and these are within 0.1 s of it. With written times that are off by 1.8 s, this brings 85% of the passes back to within 0.4 s of the truth; without it, it is 18%. One number needs more than that: PPDA asks who had the ball 0.4 s before a tackle. It would be 22% off on average, so for these matches there is no PPDA. The pressure on the ball, which comes from the positions, does not need any event.

**What is normal** comes out of a match as one JSON file, `profiles/<match>.json`, with one entry per team, phase (`with` or `without` the ball) and period:

| field | meaning |
|---|---|
| `seconds` | how much open play it is learned from |
| `unseen` | how much more there was, but too few players were in view |
| `average` | the average of every metric, in the units of [What it measures](how-it-works.md#what-it-measures) |
| `places` | the ten places: `ahead` and `left` of the centre of the team in meters, the player who stands there most, and his `share` of the time |

`null` = no answer. The file also has the names of both `clubs`, when they are known: that is how `earlier.py` finds the other matches of a club. `version` gets a new number when a metric changes its meaning or something is added, and a file of another version is refused.

## The record of a match

`main.py` writes one JSON file for every match, `reports/<match>.json`, about 40 kB. It is for whoever tells the changes or shows them ([why](how-it-works.md#one-record-for-the-report)), and nothing else is needed for that, neither the positions nor the engine. All minutes count from the beginning of the half, all distances are in meters, `null` = no answer, and every number is as exact as it is said.

| field | meaning |
|---|---|
| `match`, `title`, `source` | its name; the clubs and the date; who has published the data. Whoever shows a part of it has to name them |
| `clubs`, `score` | the names of `home` and `away`, when they are known; the score at the end |
| `halves` | for each one how long it is (`minutes`), how many minutes of open play there are (`play`), and in how many of them everybody is `in_view`. `would_see`: from when to when a large change of a team (`team`), or of a player of one of them, would be in the list. At all other times there is no decision |
| `large_change` | how large that is: a team that drops back by so many meters, a player who goes so far |
| `false_alarms` | in 1 of so many matches in which nothing changes there is something in the list anyway (`any`), or something with `high` confidence |
| `events` | goals, cards, substitutions, long stoppages and half-time, with the score after them |
| `changes` | the list (next table) |
| `as_usual` | for each team and phase one answer per minute: the `score` (above 1 = not as usual, and no rounding takes it to the other side), `what` is farthest from its normal, its value `now` and the `normal` one, how sure that is, or why there is no decision. `age`: how many seconds ago the newest play behind it was. This is the chart `score` |

**A change** has:

| field | meaning |
|---|---|
| `kind`, `team` | `players`: somebody goes to another place. `team`: a team plays in another way. `game`: the game is played in another place. `both`: the teams play farther apart (`farther`), or closer together |
| `period`, `minute`, `earliest`, `latest` | when it was, and when it may also have been. Minute 0 of the second half: at half-time |
| `known` | the minute in which a live match has known it |
| `unseen_since` | only at half-time: it may also have been earlier, because from this minute of the first half on nobody could have seen it |
| `score`, `same_time` | the score then, and what else happens at that time. Not a reason, only at the same time |
| `confidence`, `proofs`, `clear` | `high` or `medium`; what speaks for it, each on its own; how clear the clearest of its metrics or players is (1 = just enough alone) |
| `in_view` | in which share of the play of this half everybody is in view whom this change needs |
| `facts` | what has changed (next table). The first one is the headline |
| `before`, `after` | what happens in this half before it and after it (at half-time: in the half before, and in this one): minutes of open `play`, and the `shots` and `balls_won` of both teams |

**A fact** says what it is `about`, and has one `chart`. `with` and `without` stand for with the ball and without it.

| `about` | what it says | `chart` |
|---|---|---|
| `metric` | `metric`, its `name` and `unit`. It leaves its level at minute `begin` and is at the new one at `end`, `suddenly` or `little by little` (`pace`; empty = nobody can tell), and stays there `until` another change, or until the end. In each phase: what it `was`, what it is `now`, how far these two may be apart when nothing changes (`usual`), what it would be if only the ball had gone somewhere else (`expected`), and how far the `ball` is from the own goal line before and after. `also`: metrics that change at the same time | `over_time`: for every minute of the half the average (`values`) and the seconds of `play` behind it, the average of the half `before` and for how much play it counts, and what is `normal`: the level, and how far an average of five minutes may be from it. `behind`: the minutes that count for this fact |
| `players` | `moves`, one for each player: when, and `until` when; where he `was` and is `now`, as meters ahead of the centre of the team and to the left of it, and in words (`from`, `to`, `words`); how far that is (`meters`), and how far it may be when he has not moved (`usual`) | `on_the_pitch`: the same for the ten `players` who are there before it and after it. Those who go somewhere else are marked (`goes`), and have a place in both, also when one of them has come on or gone off in between: then there are eleven |
| `places` | how far the ten places have `moved` on average since half-time, and how far they may (`usual`) | `ten_places`: where they were and are, and who stands there most |
| `count` | from its first answer "not as usual" (`begin`) to its last one (`end`), how many there are (`points`), and how many are `needed` to say that it `lasts`. In each phase the answer that describes them best | `score`: the answers of this team in `as_usual`. Exactly so many of them count as there are points: when nobody has played since the last one, an answer does not count again |

`record.py` knows this form and checks it, whenever a record is written or read: everything is there, every word is one of these words, and every chart proves its fact. So a program that only shows a record needs this one file of the engine. `version` gets a new number when something is added or changes its meaning. A file of an earlier version is refused, and `main.py` writes a new one.

`python report.py J03WPY` makes two things of a record:

- all facts as pictures in `reports/J03WPY/`: `2a.png` is the first fact of the second change, `2b.png` the next one ([what they show](how-it-works.md#the-evidence-in-pictures))
- one page with everything inside, `reports/J03WPY.html` ([what it says](how-it-works.md#one-page-for-a-coach))

A language model (`get_model.py`) tells the match at the top of this page [in plain words](how-it-works.md#in-plain-words). What it has said is in `reports/J03WPY.told.json`: its name (`model`), all that it was `asked`, and the `story`. For every change that is told this has its `number` in the list, the `text`, whether that is `by_model` or ready-made, and all `tries`, each with what was wrong with it (`null` = nothing). When the same model would be asked the same again, this file is used, as long as the checker lets all of it through. `python report.py J03WPY --no-llm` makes the page without the model. The list on the page does not need one, its sentences are ready-made (`PLAIN` in `words.py`).

## The files

`main.py` runs the whole pipeline for one match, `report.py` tells what it has found, `get_data.py` downloads the open matches, and `get_model.py` a language model. Everything they use is in the engine:

| `src/prometheus/` | what it does |
|---|---|
| `matches.py` | The open matches by name: which files they have, who reads them, and who has published them |
| `metrica_adapter.py` | Metrica tracking CSV → meters, per-period clock, common data format |
| `metrica_events.py` | Metrica event CSV → common event format; decides what counts as a pass |
| `dfl_adapter.py` | DFL (Bundesliga) files → one small file per match → meters, per-period clock, common data format |
| `dfl_events.py` | DFL events → common event format, at the moment in which they really happen |
| `schema.py` | Common data formats for positions and events: columns, checks, attack direction, direction normalization |
| `shape.py` | Team shape in every frame: depth, width, centre, stretch index, hull area, back line and the gaps between the lines |
| `confidence.py` | Which positions nobody measured and how likely they are right, how sure an answer is (high, medium, low or no decision), and how much the view may differ between two parts of a match that are compared |
| `goalkeeper.py` | Who the goalkeepers are, and the goalkeeper in every frame: distance to his goal, to his goal line and to his last defender |
| `team_metrics.py` | All metrics of both teams in one table per team, plus the gap from the back line to the opponents' centre, the place of the ball and the pressure on it |
| `event_metrics.py` | Passes, pass accuracy, shots, goals and the score from the events, per half and frame by frame, and pressing (PPDA) |
| `possession.py` | Which team has the ball in every frame, from the positions alone |
| `phases.py` | Open play, set pieces and stoppages from the positions alone, every metric with and without the ball, the balls won, and every moment in which the ball changes hands |
| `event_windows.py` | The seconds around an event: cuts the same window out of the metrics around every event, and averages them |
| `match_context.py` | Goals, cards, substitutions, long stoppages and half-time in one list, the score in every frame, the minutes in which a coach has a reason or a chance to change something, and what else happens at the time of a change |
| `places.py` | The ten average places of a team, from the positions and not from the names, who stands on each of them, how far they move from one part of the match to another, which players change places, and how far the maps of two matches are apart |
| `zones.py` | Thirds and lanes of the pitch, and how the ball or the players are spread over them |
| `time_windows.py` | Averages of the last 1, 3 and 5 minutes (recorded or live), how much play is behind them, and the normal ups and downs of each metric |
| `normal_profile.py` | What is normal for a team in each half, with and without the ball: learned from its first minutes and from the half before, how far an average may be from it, how far any part of a match is from it, whether both were seen in about the same way, and the file in which it is saved |
| `deviation.py` | The deviation score: how far the last minutes are from the normal at every moment, because of what and how sure that is, or why there is no decision; the times in which it stays beyond the edge, and whether the reason is where the game is played or how the team plays; what is different after half-time |
| `earlier.py` | Does a team stand as in its earlier matches? Compares its ten places with those that were saved |
| `lasting.py` | Does it last? Counts for each team how often it is not as usual, with the ball and without it, until a usual minute comes: a lasting change or a temporary one, and since when it is known |
| `steps.py` | When does a series change? Draws a line through it that leaves its level as seldom as possible, in a step or on a slope, and says how sure the moment is, and whether the change came suddenly or little by little |
| `changes.py` | When does a team change, and what? Every metric of both teams and the place of every player, minute by minute, and their changes: which metrics change together, who goes to another place, and who goes with him. Minutes with another view than most of the half do not count. The second half remembers what the team did in the first one since its last change, so it also sees what has changed at half-time |
| `half_time.py` | Does a team stand in another way since half-time? Compares its ten places with those of the first half (since its last change in it), minute by minute, until that is known |
| `change_list.py` | Everything that changes in a match in one list, and every change once: puts together what the count, the search for the moment and the comparison at half-time have found, and what both teams see of the same change, and says how sure that is and when a live match has known it |
| `sight.py` | What could the list not see? From when to when it would have a large change of a team or of a player in it, in every half; at all other times there is no decision |
| `record.py` | One record of everything that is said about a match, and next to it what proves it: its form, the check whether every chart shows what its fact says, and the file |
| `evidence.py` | Makes this record from the tables of the engine: every change as facts, every fact with its chart, what is usual, what the metric would be if only the ball had gone somewhere else, and what happens before and after |
| `words.py` | What a record says about a change, in words: when it was, what has changed. Once exactly, for the list of `main.py` and the pictures, and once in the words of a football match, for the page |
| `charts.py` | The evidence in pictures: the four charts of a record, drawn from the record alone |
| `page.py` | The report: one HTML page, from the record alone |
| `teller.py` | The same changes told by a language model: which facts it gets, how often it may try, and what is told when it does not get it right |
| `checker.py` | Is a sentence about a change true? Compares its words, numbers, names and places with the facts |
| `language_model.py` | Starts a language model on this computer, asks it and stops it again. It does not know anything about football |
| `shuffle.py` | Matches in which nothing changes, to count false alarms: the same spells with the ball in another order, or whole blocks of minutes of both teams |
| `camera.py` | A match as a camera would see it that shows only a part of the pitch, or that loses somebody, to find out how much the system has to see |
| `pitch.py`, `display.py` | The size of the pitch and its markings; a time, a shirt number, a place, a metric and the reason for a score as text |
| `drawing.py` | What the figures share: colours, the pitch, maps of the places, whole-match panels, what happens around the game, the score of a half minute by minute, what is behind it, and the count that tells whether it lasts. The scripts in `checks/` need it, and `charts.py` takes its colours and its pitch. `main.py` never draws |

The language model is a file in `models/`, and the program that runs it is llama-server of [llama.cpp](https://github.com/ggml-org/llama.cpp). `get_model.py` brings both there, and nothing is installed. The engine starts this program and asks it at an address that only this computer can reach. Any model in the GGUF format can take its place.

| `checks/` | figures and tables for checking the engine by eye |
|---|---|
| `check_direction.py` | Average positions per half, raw vs. normalized |
| `check_bundesliga.py` | Whether the Bundesliga files are read correctly: frames, goals, goalkeepers, left and right, substitutions and red cards against what DFL and the paper about this data say, and how often our own rules agree with DFL |
| `check_shape.py` | Shape metrics drawn on the pitch in three random frames, with an independent second calculation |
| `check_lines.py` | The three lines drawn on the pitch in the same frames, with an independent second calculation |
| `plot_compactness.py` | Block height, flank, stretch index and hull area over the whole match |
| `plot_lines.py` | Back line height and the gaps between the lines over the whole match |
| `plot_goalkeeper.py` | How clear it is who the goalkeepers are, and the goalkeeper and his last defender over the whole match |
| `plot_windows.py` | 1-, 3- and 5-minute windows, and the gap to the opponents on the pitch |
| `plot_events.py` | Events drawn over the tracked ball, all shots, and passes next to the back line over the whole match |
| `plot_possession.py` | How often the possession rule agrees with the event data, the rule in one picture, and possession over the whole match |
| `plot_phases.py` | How often the labels agree with the event data, a set piece, the balls won and the pressing on the pitch, and both phases over the whole match |
| `plot_turnovers.py` | How often the turnovers agree with the event data, typical ones on the pitch, where the ball is lost, and the seconds after it |
| `plot_context.py` | Whether the list of what happens around the game is right, the whole match with that list, and every substitution on the pitch |
| `plot_places.py` | Whether the places are stable and how far they move in normal play, the change of the away team, the places of both teams with and without the ball, who stands on them, and the zones |
| `plot_normal.py` | How often the averages are within their normal range, how long a half should learn, whether the noise is the same in both matches, three metrics with their normal ranges, and the normal places on the pitch |
| `plot_deviation.py` | How often the score is above 1 when nothing has changed (shuffled matches) and in the real match, one moment as usual and one that is not, and the second half against the first one |
| `plot_confidence.py` | How many positions are filled in and how good such a guess is, and how often a change is still noticed when a camera shows only a part of the pitch |
| `plot_score.py` | The score through the whole match and what is behind it, how often and how long each team is beyond the edge, and whether both teams are when the game has moved. With a number, for example `100`, it also shuffles the match so many times and counts how often that happens by luck |
| `plot_lasting.py` | Every time a team is not as usual and whether it lasts, the count of both teams through the whole match; with the name of a match, for example `J03WPY`, for that one. With a number, for example `40`, it also counts how often something seems to last in shuffled matches, and how soon a known change is found |
| `plot_matches.py` | Fortuna Düsseldorf from match to match: its averages against those of its opponents, its ten places in five matches, and the largest change of a team at half-time |
| `plot_steps.py` | The steps in made-up halves, in which the true moment is known: how often one is found, how far off it is, how often there is one although nothing changes, and whether the library `ruptures` finds the same. It needs no match |
| `plot_changes.py` | The players who go to another place, on the pitch and minute by minute; with the name of a match for that one. With a number, for example `40`, it also counts how often there is a change in shuffled matches, and which known changes of a team or of a player are found, and how soon |
| `plot_slow.py` | Every change of a team minute by minute: did it come suddenly or little by little? With a number, for example `40`, it also tests that with known changes in shuffled matches, and compares the engine with the two classic rules for slow changes, CUSUM and EWMA, which are written down here |
| `plot_ball.py` | Does a team close up only because the game is played nearer to its goal? Every change of a metric, and what it would be if only the ball had gone somewhere else, asked in two ways; with the name of a match for that one |
| `plot_company.py` | Players who go to another place in the minute of an event or beside a teammate: how many of them, on the pitch, and by luck. With a number, for example `40`, it also tests that rule in shuffled matches: how often is it wrong, and how much sooner is a move known |
| `plot_list.py` | Every change of a match in one list, next to the clock of the match; with the name of a match, for example `J03WPY`, for that one. With a number, for example `40`, it also asks how often the list says something about shuffled matches, and how soon a change at half-time is known |
| `plot_how_small.py` | What if a back line had crept back by 30 cm per minute? A change that was never there is put into a real match, and the list is asked; with the name of a match for that one. With a number, for example `8`, changes of every size are put into every match, as it is and shuffled: how small may a change be, how soon is it known, and is it told only once |
| `plot_blind.py` | One match in the pictures of worse and worse cameras: what is left of the list, and when does the system say that it cannot see? And a goalkeeper who seems to go back when somebody zooms in. With the name of a match for that one. With a number, for example `4`, data is taken away from every match in every way that a camera can fail: is anything new in the list, and is a known change in it, or a "no decision"? |
| `check_teller.py` | What does a language model make of the changes? Every answer of every model in `models/`, what the checker says about it, and all sentences that went through, next to the facts |
| `noise_floor.py` | How much every metric moves in normal play, over all moments and with and without the ball, for each window length |
| `play_live.py` | Plays the recorded match as if it were live, second by second, and times it |

`first_days/` keeps the scripts of the first week, written on the original wide Metrica table. `first_days/metrics.py` still serves as an independent check of the goalkeeper metrics.

## Speed

A whole match takes about 6 seconds, from the files to the report: one to read it, one to measure both teams in all 145,000 frames, and nearly two for a single question that comes up half a million times: who of the ten players stands on which of the ten places? Three habits keep it that fast.

- *No loop over frames.* All frames are measured at once, or some thousands at a time.
- *Nothing is added up twice.* The last five minutes and the last five minutes one minute later share most of their frames. So the sums from the beginning of a half are made once, and every average is the difference between two of them (`Play` in `normal_profile.py`).
- *Only the columns that are needed.* The positions have three million rows, and every copy of them takes time.

A faster way has to give the same answers. When the engine was rewritten for this (Day 28), all of them were compared with the old ones: both Metrica matches, with a red card, seen by a camera, still going on, and shuffled. Of 322 million values none differed by more than a rounding error.

## Checking

`tests/` holds the automatic tests: small hand-made examples whose answers can be worked out on paper, a whole match that is made up, in which `main.py` has to find three changes that everybody knows (`small_match.py`), a record that is made up for the pictures, which are read back to see whether they show what is said (`hand_made_record.py`), 11,000 wrong sentences that are made out of true ones, for the checker of the language model (`test_checker.py`), one match of Metrica and two of the Bundesliga (skipped when the data is not downloaded). `python -m pytest -n 4 --dist loadfile` runs them side by side, in about half the time. Every script in `checks/` draws or prints a comparison with something that does not know about the rule it checks: the event data, or a second calculation.

`plot_goalkeeper.py`, `plot_possession.py`, `plot_phases.py`, `plot_turnovers.py`, `plot_context.py`, `plot_places.py`, `plot_normal.py`, `plot_deviation.py`, `plot_confidence.py`, `plot_score.py` and `plot_lasting.py` also test the second match when it is in `data/raw/`. `plot_changes.py`, `plot_slow.py`, `plot_ball.py`, `plot_company.py`, `plot_list.py`, `plot_how_small.py` and `plot_blind.py` take any of the open matches.

All limits were set with the seven open matches. Two more are closed until the last test before the release, and [what they have to show](last-test.md) is written down already.
