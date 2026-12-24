# Prometheus Football

Tactical intelligence from football tracking data: measure a team's shape, learn what is normal for that team, and show with evidence when and how its tactics change.

![Movement trails of both teams in the first minute](docs/images/day6_trails_p1.png)
*Metrica Sample_Game_1, first minute: movement trails of both teams (home red, away blue) and the ball. Right panel, 45–60 s: the home team wins the ball in its own half at 45 s and is in the away penalty area ten seconds later; all 20 outfield players move 30–75 m towards the away goal in 15 seconds. The attack ends in a corner, and from that corner the home team scores with a header at 1:31 (checked in the event data).*

## Why

Big clubs have analyst teams that turn tracking data into tactical insight. Lower-league and academy coaches usually have nobody to do this. Prometheus aims to give them the same kind of analysis: from open data today, and later from a tactical camera, a phone recording or a TV broadcast.

The goal is not to put a label such as "4-3-3" on a team. It is to follow how the team's shape moves during a match, separate short-term noise from real, lasting changes (including slow drifts), and back every conclusion with numbers and pictures on the pitch.

## Status

**V0, open Metrica Sports data. Week 3 of 6: events, possession phases, turnovers, match context and average places.**

Working now:
- Metrica tracking loader: coordinates in meters, a clock that restarts in every period
- A common data format for all future input sources, with a schema check
- Direction normalization: the analyzed team attacks to the right in both halves
- Team shape in every frame: depth, width, block height, flank, compactness (stretch index, convex hull area), back line height and the gaps between the lines
- Goalkeeper in every frame: distance to his goal and to his last defender
- Event data in its own common format: passes and pass accuracy, shots, goals and the score, on the same clock as the positions
- Who has the ball in every frame, worked out from the positions alone and checked against the event data
- Open play, set pieces and stoppages told apart in every frame, also from the positions alone; every metric with and without the ball, in open play only
- Pressing, measured in two ways, and the places where each team wins the ball
- The seconds after the ball changes hands: how fast each team closes or opens up, and how often a lost ball comes straight back
- What happens around the game in one list (goals, cards, substitutions, long stoppages, half-time), and which team is ahead in every frame
- The ten average places of each team, with and without the ball, found from the positions and not from the names, and who stands on each of them at any time
- Zones of the pitch (thirds and lanes) as words for a report and for heat maps
- Averages of the last 1, 3 and 5 minutes that only look back, so a live match gives the same numbers, and the normal ups and downs of every metric
- No Python loop over frames: all 145,006 frames of the sample match, both teams, in a few seconds
- One command for the whole pipeline (`main.py`), automatic tests, and every metric checked on a drawn pitch

Next: a normal profile for each half and phase → deviation score → change detection (CUSUM, EWMA, `ruptures`) → evidence report.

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
| ball | `ball_depth` | distance of the ball from the team's own goal line |
| pressure on the ball | `ball_distance` | distance from the ball to the team's nearest player; read it while the opponents have the ball: small = the team is on them |

The lines are set by where the players stand in each frame, not by their names, because roles change during a match: in Sample_Game_1, home player 7 starts in midfield and moves to right back after 28 minutes, when the player there is hurt. A substitute takes over his old place.

![Team shape in three random frames](docs/images/day10_shape_check.png)
*Home team in three random frames: convex hull (red area), centre (X), stretch index (dotted circle), depth × width (yellow box); away team in blue.*

![The three lines in the same frames](docs/images/day11_lines_check.png)
*The same frames: back line (gold), midfield (orange) and attack (red), with the back line's distance from its goal line and the gaps between the lines.*

![Two moments with the same gap between the back line and the opponents](docs/images/day13_line_opp_gap.png)
*Where the back line is on the pitch and how it stands relative to the play are two different questions. In these two moments the home back line (gold) is 40 m apart, but its distance to the opponents' centre (X) is the same 17.4 m.*

From the event data, per half or as an average of the last minutes:

| metric | column | meaning |
|---|---|---|
| passes | `passes`, `passes_complete`, `pass_accuracy` | balls a player had and played himself, and how many of them reached a teammate |
| shots | `shots`, `shots_on_target` | on target = a goal or saved |
| goals | `goals`, `score_timeline()` | every goal with the score after it; an own goal counts for the other team |
| pressing | `pressing()` | PPDA: the opponents' passes in their own 60% of the pitch, divided by the team's interceptions, tackles and fouls there while the opponents have the ball; low = hard pressing |

A ball only counts as a pass when the player really had it. The first contact while cutting out an opponent's pass or in a duel is a *touch*: it reaches a teammate 47% of the time (a pass 78%), and 0.4 s earlier the ball is still 5.0 m away from the player (a pass: 0.1 m, medians).

![The move before the last goal, and all shots](docs/images/day15_events_on_pitch.png)
*Left: the move before the 3–1, home attacks to the right. The arrows come from the event data, the white dots are the ball in the tracking data. Right: all shots of the match.*

**Who has the ball** is worked out from the positions alone, because a camera will not deliver events. A team gets the ball when for 0.4 s the player nearest to it is one of theirs and not more than 1.5 m away, and the ball changes its speed or direction there: a pass that only flies past an opponent goes straight on. It keeps the ball, also while a pass is in the air, until the other team gets it. When the ball is out of view, or when nobody has been near it for 5 s, there is no answer instead of a guess. A live match gives the same answers, 0.4 s later.

![Who has the ball, on the pitch and from the distances](docs/images/day16_who_has_the_ball.png)
*32 seconds of Sample_Game_1. Left: the path of the ball in the colour of the team that has it. Home wins the ball at the corner of its own penalty area, and 13 s later it plays a pass from the edge of the other one. Right: the distances behind the answer; the triangles on top are the passes in the event data.*

How good is it? For 74% of the time that the ball is in view, the event data is sure whose ball it is: a pass is on its way, or it has reached a teammate and nothing else has happened since. There the rule says the same **97.4%** of the time, and 97.9% in the second sample match with the same settings. It also names the right team at the kick of 914 of the 961 passes. In 30 of the other 47 the passer had won the ball less than 0.4 s earlier: too quick for the rule, which only notices when a teammate keeps the ball. This data makes it easy, though: see *The ball in this data is drawn, not tracked* below.

**Which moments count?** The game is stopped for 45% of Sample_Game_1, and at a corner both teams crowd into one penalty area. Such moments say little about how a team plays. So every frame gets one of three labels, again from the positions alone:

| label | when |
|---|---|
| stopped | the ball is out of view for more than 1 s, or it has not left a square of 5 × 5 m for 8 s. The game goes on when the ball is kicked: faster than 4 m/s |
| set piece | the game goes on while more than half of the outfield players stand in or next to one penalty area; it is over when a quarter of them are left there |
| open play | everything else |

The event data tells for 97% of the frames whether the game is on, and the labels say the same in **99.1%** of them (second sample match: 99.0%, same settings). All 18 corners of the two matches are found as set pieces, and none of the 60 throw-ins and 14 kick-offs is mistaken for one. A live match gives the same labels 8 s later. From here on every metric is there twice, with and without the ball, and only open play is left in it.

![A set piece, the balls won, and the pressing of the away team in both halves](docs/images/day17_on_the_pitch.png)
*Top left: a corner, with the zone in which the players are counted. Top right: where each team wins the ball in open play; it counts when the team then keeps it for at least 3 s. Middle: the pressure of the away team in a typical moment of the first half, and of the second half after 30:00. Bottom: the passes and the defensive actions behind its PPDA in each half.*

**What happens after the ball changes hands?** A grid of fixed 5-second blocks would cut a counter-attack in two, so here every window hangs on an event. `turnovers()` finds each moment of open play in which a team that has had the ball for at least 3 s loses it, and the windows around all of them are laid on top of each other. Every ball is compared with its own start, and it only counts until the ball changes hands again or the game is stopped. The event data, which is not used for this, also has the new team on the ball in 125 of the 130 turnovers (second sample match: 111 of 117).

![A typical lost ball and a typical won ball of the home team, and where both teams lose the ball](docs/images/day18_on_the_pitch.png)
*Top: the home team loses the ball and closes from 44 to 37 m in 5 s; it wins the ball and opens from 38 to 46 m in 10 s. Both are the most typical ones of the match: their width and back line are nearest to the average. Bottom: where each team loses the ball, and what happens in the next 5 s.*

**What happens around the game?** When a team begins to play in another way, the first question is what has just happened. `context_events()` puts everything that can change a game into one list, with the score after it, and `score_state()` tells for every frame whether a team is ahead, level or behind:

| in the list | where it comes from |
|---|---|
| goals, yellow and red cards | the event data |
| substitutions | the positions: the rows of one player end where those of another one begin |
| long stoppages | the labels above: the game was stopped for more than 2 minutes |
| half-time | the clock |

All 10 substitutions of the two sample matches are found at the touchline, less than 2 m from the halfway line, while the game is stopped. All 10 cards are shown while it is stopped, too. The goals can be seen without events: at a kick-off the ball lies on the centre spot and everybody is in his own half, and the kick-offs in the middle of a half give the same 9 goals for the same teams as the event data. The list only says what came before a change. It does not say that it is the reason.

**Where do the players stand, and who?** The simple answer is one average per name. It goes wrong as soon as two players change places: both averages lie in between, where neither of them plays. So `places.py` looks for ten places, not for ten names. Once per second of play every player gets one place, so that the whole team fits best, whoever it is. Then each place moves to the average of the players who stood on it, and both steps are repeated until nothing changes (this is called role assignment, [Bialkowski et al., 2014](https://doi.org/10.1109/ICDM.2014.133)). Everything is measured from the centre of the team, because the whole team follows the ball up and down the pitch. To compare two halves, or the minutes before and after a goal, both start from one common map and then settle on a map of their own. So place 3 is the same place in both, and a change does not stay hidden: with the common map alone, the places of the away team seem to move by 1.0 m at half-time instead of 3.5 m.

![The ten places of both teams with and without the ball, and who stands on them through the match](docs/images/day20_places.png)
*Left: the ten places of each team without the ball, and where the same players stand with it. Right: who stands on each place through the match; the players who move over are coloured. When 12 comes on for 1, player 7 becomes right back. The away team changes at 40:03 of the first half, although nobody comes on.*

**Zones** are words for a place. The pitch is cut into three thirds and five lanes (wing, half-space, centre, half-space, wing) along lines that are painted on every pitch: the sides of the penalty area and of the goal area, only longer. Two players who stand 20 cm apart can be in different zones. So zones are for reports and heat maps, and everything that is measured stays in meters.

![Heat map of the ball for both teams](docs/images/day20_zones.png)
*Where the ball is while a team has it, in % of its time in open play. The zones are not equally large, so the colour compares with a ball that is everywhere equally often.*

## First findings (Sample_Game_1)

The home team won 3–1 and was ahead for almost the whole match. One match is a first look, not a conclusion. Points that do not mention open play are older and still mix all moments, stoppages too.

![All turnovers laid on top of each other](docs/images/day18_seconds_after.png)
*All 130 turnovers in open play, lined up on the moment in which the ball changes hands. Top: how the width and the back line change from there; solid = the team that wins the ball, dashed = the team that loses it. Bottom: what becomes of the lost balls.*

- **Closing takes five seconds, opening ten.** A team that loses the ball gets 5 to 6 m narrower within about 5 s and then stays like that. A team that wins it needs about 10 s to open up, by 11 to 14 m. Both teams do the same, and so do the two teams of the second sample match (6 to 7 m in 5 s, 13 to 14 m in 10 s). The back line goes on in its old direction for about 2 s before it turns.
- **One lost ball in five comes straight back.** Within 5 s the home team wins back 18 of its 70 lost balls and the away team 10 of 60 (second match: 12 of 57 and 12 of 60). Such differences can be luck. A team loses only about 30 balls per half, so this number can describe a match, but it cannot show a change during one.
- **Two traps on the way.** At first 37 balls seemed to come back within 5 s, not 28. Some of them were ordinary passes that flew past an opponent: for a moment he was the nearest player, so the ball looked lost and won back at once. That is why the possession rule now asks for a touch. And after 5 s the home back line seemed to have dropped by 6 m. But by then 31 of the 70 balls are over, and these were lost higher up the pitch than the rest; compared ball by ball, the line has dropped by 2 m.

![The whole match: which moments count, the width of the home team with and without the ball, and the pressure on the ball](docs/images/day17_phases.png)
*Top: open play (white = stopped). Middle: the width of the home team in the last 5 minutes, with the ball, without it, and as one average over all moments. Bottom: how far the nearest player of each team is from the ball while the opponents have it, last 5 minutes. A gap in a line means less than 30 s of that phase in the last 5 minutes: no answer.*

![What happens around the game, and the pressure of both teams on the ball](docs/images/day19_context.png)
*Top: who is ahead, and what happens to each team. Below: how far the nearest player is from the ball while the opponents have it, for the away team and the home team; thick = the average until and after the 3–1, dashed = the slow drift that fits just as well.*

![One average per name, and the ten places of the away team before and after the change](docs/images/day20_names_or_places.png)
*The away team without the ball. Top left: one average per name for the first half; players 17 and 18 hardly ever stand there. The other three: its ten places until 40:03, from there to half-time, and after it. Yellow = stands on another place than until 40:03.*

- **A team can change without a substitution.** At 40:03 of the first half the ball goes out. While the goalkeeper waits with the goal kick, away player 17 runs from the left side of the defence to the right, and after the next stoppage player 18 moves from there to the left midfield. Until half-time it looks like four players at the back instead of three, and the ten places are 4.9 m from where they were, on average. After half-time the old places are back (2.8 m away), but four of them have a new owner. The first away substitution only comes at 23:33 of the second half. An average per name hides all of it: in the first half player 18 is within 5 m of his average for only 7% of the time, a central defender for more than half of it. The change also stands out without knowing where to look. Of 182 comparisons of ten minutes with the next ten (two matches, all four teams, with and without the ball), the places move most right here. It comes at the end of the most one-sided minutes of the match (41 to 2 passes, see below), but that does not prove that this is the reason.
- **The places stay, the names move.** From the first to the second half the ten places of a team move by 1.2 to 4.0 m on average, and its players by 3.2 to 8.8 m (four teams, with and without the ball). A map also moves when nothing happens. From ten minutes to the next ten, the places are typically about 2 m apart without the ball and 2.7 m with it, and one place alone can move by up to 7 m. A picture of before and after only means something when its arrows are longer than that, or when many of them move at once.
- **Two long stoppages, two hurt players.** After the foul on home player 1 at 25:39 of the first half the game is stopped for 2:41. When it goes on, he stands at the touchline until he is replaced at 31:08, and player 7 takes over his place at once. After the second long stoppage (28:01 of the second half) it is home player 10 for half a minute; he is replaced five minutes later. The event data does not mention an injury. Nobody measured the two at the touchline, either: their positions slide along a straight line at constant speed, so they must have been filled in. In these moments the team has nine outfield players, but the metrics still count ten, which makes it look 54 m wide with the ball instead of 46 m. It is only 3% of its open play, but the confidence rule (see *Design rules*) will have to catch it.
- **With the ball a team grows at its sides.** When a team wins the ball, its central players stand 4 to 9 m further up the pitch, and its wide players 11 to 19 m further up and 4 to 6 m further out. In the last third the ball goes out there, too: it is on a wing for 48% (home) and 55% (away) of the time, and in the second sample match for 60% and 57%. The wings are 41% of the width, and in the middle third they get 41 to 46% of the time.

![Every substitution of the match on the pitch](docs/images/day19_substitutions.png)
*Every substitution of the match: the average places of the team without the ball afterwards. Yellow = the substitute, dashed = the place of the player he replaces, arrows = teammates who now play more than 5 m from where they were. Top: home, where teammates move over. Bottom: away, where the substitute takes the place.*

- **The away team closes down less after the 3–1. At once, or little by little?** While the home team has the ball in open play, the nearest away player is on average 5.0 m away from it in the first half and 5.3 m in the second half up to the 3–1 at 18:30. After that goal it is 6.6 m; the home team stays the same (6.1, 5.9 and 5.8 m). The event data, which this number does not use, says so too: the home team plays 5.6 passes per away defensive action in the first half and 10.0 in the second. Before the goals were next to it, this looked like a slow drift, because the three parts of the second half give 5.3, 5.9 and 6.9 m (up to 15:00, up to 30:00, the rest). Now both stories fit equally well. One match cannot tell them apart, nor whether the goal is the reason: two substitutions follow five minutes later, and legs get tired.
- **A substitution changes more than one name.** At 31:08 of the first half the right back (home player 1) goes off, but the substitute does not play there. He takes the place of player 7 in midfield, and player 7 moves to right back, both to within about 1 m. The ten places of the team are the same as before (they moved by 1.7 m on average), but some of them have a new owner. All three home substitutes play 16 to 22 m from the place of the player they replace, and in the second sample match 19 to 36 m. The away substitutes of this match take over the old place or the one next to it (2 to 9 m). So before and after a substitution have to be compared place by place, not name by name.
- **Most of the half-time change was dead time.** Over all moments, the home back line stands 42.3 m from its goal line in the first half and 36.4 m in the second, and the away line moves the other way, 34.6 → 40.8 m. In open play it is 37.0 → 34.8 m and 38.9 → 41.2 m, little more than a third of that; the rest is where the players stand while the game is stopped. Measured from the opponents' centre, no line moved by much more than 1 m, with or without the ball: the play moved a little towards the home goal, and the lines moved with it.
- **One team, two shapes.** With the ball both teams are about 11 m wider than without it (home 47.4 and 36.6 m, away 49.5 and 38.5 m), cover over 40% more area, and their back line stands 7 to 8 m higher. Both halves show the same, and so does the second sample match. The average width over all moments, about 41 m, belongs to neither shape.
- **Alone, the two shapes are calmer.** A 5-minute average only means something when it moves more than it does in normal play. For the width that is 8.4 m (home) and 8.8 m (away) over all moments, but 4.7 and 5.0 m without the ball, although that phase has only a quarter of the data. Where the back line stands on the pitch does not become calmer (15 to 19 m): it follows the ball in both phases.

![Goalkeeper to last defender gap](docs/images/day6_gk_gap_p1.png)

- **A rise in depth can be a defensive moment.** In the first minute the gap between the home goalkeeper and his last defender is 24.4 m on average. At 39 s it is smallest, 14.1 m: an away player has the ball in the home half, the back four has dropped to about 20 m from its goal line and the goalkeeper to the six-yard box. The home team's depth rises at that moment, but the team is defending.
- **The goalkeeper moves with his back line**: correlation 0.66 in the first minute and 0.92 up to 90 s; at 66 s he is 23 m from his goal line, outside the penalty area. Over the whole match, per half: home 0.83 and 0.67, away 0.89 and 0.80.
- **Normal play moves a lot.** Even as a 5-minute average, the home back line's distance from its own goal line changes by up to 15.4 m from one window to the next (95% of the time; away 15.1 m). Measured from the opponents' centre, the same line stays within 3.4 m, for both teams. This is not measurement jitter, which is only 1–2 mm from frame to frame; it is the game going up and down the pitch. A change only counts when it is larger than these normal ups and downs, or lasts long enough.
- **The same passing, two different games.** In the five minutes before 40:00 in the first half, the home team completed 41 passes and the away team 2. The positions show the same moment without knowing about passes: as a 5-minute average, the home back line is at its highest of the whole match at 39:32. In the second half, 3–1 up, the home team passes just as much (55–8 in the five minutes before 34:47), but its back line stays at 41 m instead of 57 m, and 13% of these passes start in the last third of the pitch instead of 41%. The first spell looks like pressure, the second like keeping the ball. Events or positions alone would not tell them apart.
- **Home pass accuracy goes up from 74% to 84%** from the first half to the second. The away team's 76% → 78% is too small to mean anything with about 220 passes per half.
- **One whistle can spoil an average.** After a foul at 25:39 the ball stays in the data for 160 s although the game is stopped. In the first version of the possession rule, away players who only stood near it had the ball, and the 5-minute average said that the home team was up to 57 m wide without the ball. In open play it stays between 34 and 42 m.
- **The ball in this data is drawn, not tracked.** Between two events it runs along a perfectly straight line at constant speed (526 completed passes of at least 1 s, median distance from that line: 0.00 m), so its path must have been filled in between the events, not measured. That makes it easy to follow, and a camera will do worse. With the ball moved by 1 m on average the possession rule is still right 93% of the time, and with the ball hidden 20% of the time 95%. The touch in the rule needs a well-measured ball: when it is 0.5 m off, asking for a touch no longer makes a difference. The ball also disappears during 85% of the stopped time, which makes stoppages easy to find; a camera will keep seeing it.
- **Without possession phases, block height mostly shows where the ball is.** The block heights of the two teams, each in its own view, mirror each other (correlation −0.98 over the whole match). Compactness is more team-specific: for hull area the correlation between the teams is only 0.20. This is why each team is now compared with itself, with and without the ball.
- **A higher back line opens up the team**: the higher the back line, the larger the gap between it and the midfield (correlation 0.43 home, 0.37 away). The lines are closer together when the back line drops.
- **Most extreme values are dead balls.** Of 24 extreme values looked up in the event data (the smallest and largest value of six metrics, for both teams), 20 fall on corners, free kicks, goal kicks, goal celebrations or the end of a half. After each of the four goals, the gap between the scoring team's goalkeeper and its last defender jumps to 41–54 m (1-minute average; half averages 22–25 m): the outfield players celebrate far up the pitch while the goalkeeper stays near his goal. Stoppages and set pieces are now left out before anything is averaged.

![Completed passes and back line height as 5-minute averages](docs/images/day15_passes_and_line.png)
*Average of the last 5 minutes. Top: completed passes per minute, from the event data. Bottom: back line height, from the positions. The marked moments are the most one-sided five minutes of passing in each half.*

![Home back line as 1-, 3- and 5-minute averages](docs/images/day13_windows.png)
*Home back line, average of the last 1, 3 and 5 minutes, same scale in both rows. Top: distance from its own goal line. Bottom: distance to the opponents' centre; the two dips at about 2 and 13 minutes are goal celebrations.*

![Goalkeeper and last defender over the whole match](docs/images/day12_goalkeeper.png)
*Goalkeeper, last defender and the gap between them over the whole match, 1-minute moving averages (home red, away blue). The tall peaks in the bottom row come right after the four goals (first half 1:31; second half 10:48, an own goal that counts for the away team, 12:29 and 18:30 on the chart's clock) and at the end of the match.*

## Common data format

Every input adapter (Metrica now; camera, phone and broadcast video later) produces the same two tables. The analysis core reads only these, so it does not depend on where the data came from.

**Positions**, one row per object per frame:

| column | meaning |
|---|---|
| `period` | 1 or 2 |
| `frame` | frame number (Metrica: 25 per second) |
| `timestamp` | seconds since the start of the period |
| `team` | `home`, `away` or `ball` |
| `player_id` | e.g. `Player11`; the ball is `ball` |
| `x`, `y` | meters, origin at the centre spot, x to the right (−52.5 … 52.5), y up (−34 … 34) |
| `confidence` | 0 … 1; for now 1.0 for every Metrica position, although a few of them are filled in (see *Two long stoppages, two hurt players*) |
| `is_visible` | `False` when the position is unknown |

- A player who is not on the pitch has no row. A missing ball keeps its row with `is_visible = False`. Gaps are never filled with the team's usual positions, because that would hide exactly the changes the system is looking for.
- For analysis, `normalize_direction()` rotates the periods in which the chosen team attacks to the left by 180°: (x, y) → (−x, −y). A rotation keeps the team's left and right flanks; flipping only x would swap them.

![Average positions per half, raw and normalized](docs/images/day7_direction_check.png)
*Average positions per half. Top: raw data, the teams change sides at half-time. Bottom: home team's view, home attacks to the right in both halves and every player stays on his flank (correlation of players' average y between halves: −0.89 raw, +0.89 normalized).*

**Events**, one row per event, with the frames, the clock and the coordinates of the positions:

| column | meaning |
|---|---|
| `period` | 1 or 2 |
| `type`, `outcome` | what happened and how it ended (next table) |
| `team`, `player_id`, `receiver_id` | who did it, and the teammate who got the ball |
| `frame`, `timestamp`, `start_x`, `start_y` | the start |
| `end_frame`, `end_timestamp`, `end_x`, `end_y` | the end: when and where the ball arrives |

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
| `restart` | the ball comes back into play | `kick_off`, `throw_in`, `free_kick`, `corner`, `penalty` |
| `card` | the referee shows a card | `yellow`, `red` |

In the sample match all 1,664 events with a position start exactly where the tracking data has that player in that frame (to within 0.62 m; Metrica rounds event positions to a hundredth of the pitch).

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

# Metrica Sample_Game_1: tracking data (about 33 MB per file) and event data
curl -L --create-dirs -o data/raw/Sample_Game_1_RawTrackingData_Home_Team.csv https://raw.githubusercontent.com/metrica-sports/sample-data/master/data/Sample_Game_1/Sample_Game_1_RawTrackingData_Home_Team.csv
curl -L --create-dirs -o data/raw/Sample_Game_1_RawTrackingData_Away_Team.csv https://raw.githubusercontent.com/metrica-sports/sample-data/master/data/Sample_Game_1/Sample_Game_1_RawTrackingData_Away_Team.csv
curl -L --create-dirs -o data/raw/Sample_Game_1_RawEventsData.csv https://raw.githubusercontent.com/metrica-sports/sample-data/master/data/Sample_Game_1/Sample_Game_1_RawEventsData.csv

python main.py                  # the whole pipeline: load, check, measure, compare, count
python -m pytest                # automatic tests
python checks/plot_turnovers.py # figures, for example the seconds after the ball changes hands
```

Run everything from the project folder. In Windows PowerShell, type `curl.exe` instead of `curl`. Figures are saved to `figures/`.

## Files

`main.py` runs the whole pipeline. Everything it uses is in the engine:

| `src/prometheus/` | what it does |
|---|---|
| `metrica_adapter.py` | Metrica tracking CSV → meters, per-period clock, common data format |
| `metrica_events.py` | Metrica event CSV → common event format; decides what counts as a pass |
| `schema.py` | Common data formats for positions and events: columns, checks, attack direction, direction normalization |
| `shape.py` | Team shape in every frame: depth, width, centre, stretch index, hull area, back line and the gaps between the lines |
| `goalkeeper.py` | Goalkeeper in every frame: distance to his goal, to his goal line and to his last defender |
| `team_metrics.py` | All metrics of both teams in one table per team, plus the gap from the back line to the opponents' centre, the place of the ball and the pressure on it |
| `event_metrics.py` | Passes, pass accuracy, shots, goals and the score from the events, per half and frame by frame, and pressing (PPDA) |
| `possession.py` | Which team has the ball in every frame, from the positions alone |
| `phases.py` | Open play, set pieces and stoppages from the positions alone, every metric with and without the ball, the balls won, and every moment in which the ball changes hands |
| `event_windows.py` | The seconds around an event: cuts the same window out of the metrics around every event, and averages them |
| `match_context.py` | Goals, cards, substitutions, long stoppages and half-time in one list, and the score in every frame |
| `places.py` | The ten average places of a team, from the positions and not from the names, who stands on each of them, and how far they move from one part of the match to another |
| `zones.py` | Thirds and lanes of the pitch, and how the ball or the players are spread over them |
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
| `plot_events.py` | Events drawn over the tracked ball, all shots, and passes next to the back line over the whole match |
| `plot_possession.py` | How often the possession rule agrees with the event data, the rule in one picture, and possession over the whole match |
| `plot_phases.py` | How often the labels agree with the event data, a set piece, the balls won and the pressing on the pitch, and both phases over the whole match |
| `plot_turnovers.py` | How often the turnovers agree with the event data, typical ones on the pitch, where the ball is lost, and the seconds after it |
| `plot_context.py` | Whether the list of what happens around the game is right, the whole match with that list, and every substitution on the pitch |
| `plot_places.py` | Whether the places are stable and how far they move in normal play, the change of the away team, the places of both teams with and without the ball, who stands on them, and the zones |
| `noise_floor.py` | How much every metric moves in normal play, over all moments and with and without the ball, for each window length |
| `play_live.py` | Plays the recorded match as if it were live, second by second, and times it |

`first_days/` keeps the scripts of the first week, written on the original wide Metrica table. `first_days/metrics.py` still serves as an independent check of the goalkeeper metrics.

## Roadmap

- **V0** – open data (Metrica tracking and event data): the core engine
- **V1** – fixed wide-angle tactical camera video
- **V2** – phone camera, for lower leagues and academies
- **V3** – TV broadcast, wide shots only

## Data

Tracking and event data: [Metrica Sports sample data](https://github.com/metrica-sports/sample-data). Thanks to Metrica Sports for publishing it. The data is not included in this repository; the commands above download it. `checks/plot_possession.py`, `checks/plot_phases.py`, `checks/plot_turnovers.py`, `checks/plot_context.py` and `checks/plot_places.py` also test the second match when the same three files of `Sample_Game_2` are in `data/raw/`.
