# How it works

From the positions of all players and the ball, 25 times per second, to numbers that a coach can use. Every rule below is short, and every rule was checked: drawn on the pitch, computed a second way, or compared with what other people have written down, which the rules themselves never see.

- [What it measures](#what-it-measures)
- [Who has the ball](#who-has-the-ball) and [which moments count](#which-moments-count)
- [What happens after the ball changes hands](#what-happens-after-the-ball-changes-hands)
- [What happens around the game](#what-happens-around-the-game)
- [Where the players stand, and who](#where-the-players-stand-and-who)
- [The last minutes, recorded or live](#the-last-minutes-recorded-or-live)
- [What is normal, and how far is far](#what-is-normal-and-how-far-is-far)
- [One score: how far from normal](#one-score-how-far-from-normal)
- [The score through the match](#the-score-through-the-match): has the game moved, or has the team changed?
- [Does it last](#does-it-last)
- [When did it change](#when-did-it-change), suddenly or little by little, who goes to another place then, and who goes with him; and what changes [at half-time](#at-half-time)
- [One list of all changes](#one-list-of-all-changes), [how small a change it finds](#how-small-a-change-does-it-find), and [what it could not see](#what-could-it-not-see)
- [One record for the report](#one-record-for-the-report): every change with the chart that proves it, and with what speaks against it; [these charts in pictures](#the-evidence-in-pictures), [one page for a coach](#one-page-for-a-coach), and the match [in plain words](#in-plain-words)
- [From match to match](#from-match-to-match)
- [How sure is it](#how-sure-is-it)

What came out of all this so far is in [findings.md](findings.md).

## What it measures

Each metric has one value per frame for each team, in that team's own view: own goal on the left, attacking to the right.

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

A moment only counts for a team when at most one of its ten outfield players is out of view (see [How sure is it](#how-sure-is-it)).

**The lines** are set by where the players stand in each frame, not by their names, because roles change during a match: in Sample_Game_1, home player 7 starts in midfield and moves to right back after 28 minutes, when the player there is hurt. A substitute takes over his old place.

**The goalkeeper** is not part of the team shape; he has his own metrics. The Metrica files do not say who he is, so he is found by where he stands: behind all his teammates for 97 to 99% of the time in both halves of the two sample matches, and no other player for more than 1.4%. So a goalkeeper is whoever is the deepest player of his team for more than half of his own time on the pitch, each half on its own. A substitute goalkeeper is found in the same way, and no metric changes when one replaces the other. In a live match the answer is right 2 s after the kick-off.

![Team shape in three random frames](images/day10_shape_check.png)
*Home team in three random frames: convex hull (red area), centre (X), stretch index (dotted circle), depth × width (yellow box); away team in blue.*

![The three lines in the same frames](images/day11_lines_check.png)
*The same frames: back line (gold), midfield (orange) and attack (red), with the back line's distance from its goal line and the gaps between the lines.*

![Two moments with the same gap between the back line and the opponents](images/day13_line_opp_gap.png)
*Where the back line is on the pitch and how it stands relative to the play are two different questions. In these two moments the home back line (gold) is 40 m apart, but its distance to the opponents' centre (X) is the same 17.5 m.*

From the event data, per half or as an average of the last minutes:

| metric | column | meaning |
|---|---|---|
| passes | `passes`, `passes_complete`, `pass_accuracy` | balls a player had and played himself, and how many of them reached a teammate |
| shots | `shots`, `shots_on_target` | on target = a goal or saved |
| goals | `goals`, `score_timeline()` | every goal with the score after it; an own goal counts for the other team |
| pressing | `pressing()` | PPDA: the opponents' passes in their own 60% of the pitch, divided by the team's interceptions, tackles and fouls there while the opponents have the ball; low = hard pressing |

A ball only counts as a pass when the player really had it. The first contact while cutting out an opponent's pass or in a duel is a *touch*: it reaches a teammate 47% of the time (a pass 78%), and 0.4 s earlier the ball is still 5.0 m away from the player (a pass: 0.1 m, medians).

![The move before the last goal, and all shots](images/day15_events_on_pitch.png)
*Left: the move before the 3–1, home attacks to the right. The arrows come from the event data, the white dots are the ball in the tracking data. Right: all shots of the match.*

## Who has the ball

This is worked out from the positions alone, because a camera will not deliver events. A team gets the ball when for 0.2 s the player nearest to it is one of theirs and not more than 1.5 m away, and the ball changes its speed or direction there: a pass that only flies past an opponent goes straight on. It keeps the ball, also while a pass is in the air, until the other team gets it. When the ball is out of view, or when nobody has been near it for 5 s, there is no answer instead of a guess. A live match gives the same answers, 0.2 s later.

![Who has the ball, on the pitch and from the distances](images/day16_who_has_the_ball.png)
*32 seconds of Sample_Game_1. Left: the path of the ball in the colour of the team that has it. Home wins the ball at the corner of its own penalty area, and 13 s later it plays a pass from the edge of the other one. Right: the distances behind the answer; the triangles on top are the passes in the event data.*

How good is it? For 74% of the time that the ball is in view, the event data is sure whose ball it is: a pass is on its way, or it has reached a teammate and nothing else has happened since. There the rule says the same **98.0%** of the time, also in the second sample match. It also names the right team at the kick of 933 of the 961 passes. In 7 of the other 28 there is no answer, mostly at a corner or a free kick: nobody had measured the player who waited at the ball.

That data makes it easy, though: its ball is [drawn, not measured](findings.md#about-the-data). In the five Bundesliga matches the ball is measured, and DFL has written down in every frame who has it. There the rule says the same **92%** of the time (91 to 94%). Most of the rest is a matter of a second or two while two teams fight for the ball: who has it between two headers? It finds three quarters of the balls that change hands according to DFL, and 90% of what it finds is right. The 0.2 s come from these matches. With 0.4 s, the first choice, it was 90% of the time and only half of the balls.

## Which moments count

The game is stopped for 45% of Sample_Game_1, and at a corner both teams crowd into one penalty area. Such moments say little about how a team plays. So every frame gets one of three labels, again from the positions alone:

| label | when |
|---|---|
| stopped | the ball is out of view for more than 1 s, or it has not left a square of 5 × 5 m for 8 s. The game goes on when the ball is kicked: faster than 4 m/s |
| set piece | the game goes on while more than half of the outfield players stand in or next to one penalty area; it is over when a quarter of them are left there |
| open play | everything else |

The event data tells for 97% of the frames whether the game is on, and the labels say the same in **99.1%** of them (second sample match: 99.0%, same settings). All 18 corners of the two matches are found as set pieces, and none of the 60 throw-ins and 14 kick-offs is mistaken for one. A live match gives the same labels 8 s later. From here on every metric is there twice, with and without the ball, and only open play is left in it.

![A set piece, the balls won, and the pressing of the away team in both halves](images/day17_on_the_pitch.png)
*Top left: a corner, with the zone in which the players are counted. Top right: where each team wins the ball in open play; it counts when the team then keeps it for at least 3 s. Middle: the pressure of the away team in a typical moment of the first half, and of the second half after 30:00. Bottom: the passes and the defensive actions behind its PPDA in each half.*

## What happens after the ball changes hands

A grid of fixed 5-second blocks would cut a counter-attack in two, so here every window hangs on an event. `turnovers()` finds each moment of open play in which a team that has had the ball for at least 3 s loses it, and the windows around all of them are laid on top of each other. Every ball is compared with its own start, and it only counts until the ball changes hands again or the game is stopped. The event data, which is not used for this, also has the new team on the ball in 151 of the 163 turnovers (second sample match: 137 of 150).

![A typical lost ball and a typical won ball of the home team, and where both teams lose the ball](images/day18_on_the_pitch.png)
*Top: the home team loses the ball and closes from 44 to 36 m in 5 s; it wins the ball and opens from 36 to 49 m in 10 s. Both are the most typical ones of the match: their width and back line are nearest to the average. Bottom: where each team loses the ball, and what happens in the next 5 s.*

## What happens around the game

When a team begins to play in another way, the first question is what has just happened. `context_events()` puts everything that can change a game into one list, with the score after it, and `score_state()` tells for every frame whether a team is ahead, level or behind:

| in the list | where it comes from |
|---|---|
| goals, yellow and red cards | the event data |
| substitutions | the positions: the rows of one player end where those of another one begin |
| long stoppages | the labels above: the game was stopped for more than 2 minutes |
| half-time | the clock |

All 10 substitutions of the two sample matches are found at the touchline, less than 2 m from the halfway line, while the game is stopped. All 10 cards are shown while it is stopped, too. The goals can be seen without events: at a kick-off the ball lies on the centre spot and everybody is in his own half, and the kick-offs in the middle of a half give the same 9 goals for the same teams as the event data. The list only says what came before a change. It does not say that it is the reason.

## Where the players stand, and who

The simple answer is one average per name. It goes wrong as soon as two players change places: both averages lie in between, where neither of them plays. So `places.py` looks for ten places, not for ten names. Once per second of play, when all ten players are in view, every player gets one place, so that the whole team fits best, whoever it is. Then each place moves to the average of the players who stood on it, and both steps are repeated until nothing changes (this is called role assignment, [Bialkowski et al., 2014](https://doi.org/10.1109/ICDM.2014.133)). Everything is measured from the centre of the team, because the whole team follows the ball up and down the pitch.

To compare two halves, or the minutes before and after a goal, both start from one common map and then settle on a map of their own. So place 3 is the same place in both, and a change does not stay hidden: with the common map alone, the places of the away team seem to move by 0.9 m at half-time instead of 3.8 m.

![The ten places of both teams with and without the ball, and who stands on them through the match](images/day20_places.png)
*Left: the ten places of each team without the ball, and where the same players stand with it. Right: who stands on each place through the match; the players who move over are coloured. When 12 comes on for 1, player 7 becomes right back. The away team changes at 40:03 of the first half, although nobody comes on.*

**Zones** are words for a place. The pitch is cut into three thirds and five lanes (wing, half-space, centre, half-space, wing) along lines that are painted on every pitch: the sides of the penalty area and of the goal area, only longer. Two players who stand 20 cm apart can be in different zones. So zones are for reports and heat maps, and everything that is measured stays in meters.

![Heat map of the ball for both teams](images/day20_zones.png)
*Where the ball is while a team has it, in % of its time in open play. The zones are not equally large, so the colour compares with a ball that is everywhere equally often.*

## The last minutes, recorded or live

One frame is only a snapshot. So every metric is also there as an average of the last 1, 3 and 5 minutes. These windows only look back and never cross half-time, so a live match gives the same numbers as a recording, and with too little data there is no answer. `noise_floor()` measures how much such an average moves in normal play: a change has to be larger than that, or last long enough, before it means anything (see [What is normal, and what is not](findings.md#what-is-normal-and-what-is-not)).

There is no Python loop over frames. All 145,006 frames of the sample match, both teams, take a few seconds, and played second by second as if it were live, the measuring is more than 30 times faster than the match.

## What is normal, and how far is far

To see that a team has changed, one has to know how it usually plays. So the system learns a *normal* for each team, with and without the ball: the average of every metric, and the ten places with whoever stands there. Three rules:

- **Every half has its own normal, from its first 15 minutes.** With fewer minutes it is less certain, and more make it no better. After that it stays as it is: a normal that goes on learning would follow a slow change, and nobody would ever notice one.
- **The second half remembers the first one.** The whole first half counts like 4 minutes of play with the ball, and 4 minutes without it. So the second half knows from its first minute what is normal, and its own play takes over little by little. After 5 minutes this normal is 0.5 away from the rest of the half, the first half alone 0.5, and those 5 minutes alone 0.9 (both sample matches; 1 = the usual distance of one minute of play, see below). Who stands on the places changes at once, because a new name is not a matter of luck. What the team has clearly changed at half-time is not remembered (see [One score](#one-score-how-far-from-normal) and [At half-time](#at-half-time)).
- **The minutes that are judged are never a part of the normal.** For an average of the last 5 minutes it ends 5 minutes ago.

**How far is far?** No two attacks are the same, so an average is never exactly normal. One spell with the ball says little about the next one, so it is like throwing a dice: the average of many throws is nearer to the truth than that of a few. Four times as much play behind the averages halves their distance from the normal. How large it is for one minute of play was measured in seven matches, the two sample matches and five of the Bundesliga: `MINUTE_NOISE`, one table for all teams. The Bundesliga teams stray more, above all in their area with the ball (1.6 times as far). But a table for each source of data, or one that also learns from the first minutes of the match, would know the rest of a half hardly better (tried with every match in turn: the numbers are 23% off with one table for all, 21% with the best of the others). The **normal range** is twice that distance. It is wide when little play is behind an average and becomes narrower with more of it.

If nothing ever changed, about 95% of all averages would be within the normal range. For the last 5 minutes it is 95% in both sample matches (94 to 96% for the last 1, 3 and 10 minutes). If every half had to find out from its own first 15 minutes how much it strays, it would only be 84% (second match: 93%): up to three times as many false alarms.

![Three metrics of the away team without the ball, with their normal ranges](images/day22_normal_range.png)
*The away team without the ball: the average of the last 5 minutes, and what is normal for it. Its width stays normal nearly all the time. Its back line leaves the range once for longer, from 36:34 to 40:47 of the first half: that is the time in which the home team completes 41 passes and the away team 2. Its pressure on the ball leaves the range 12 minutes after the 3–1, from 31:04 to 35:35, and again from 43:00 to 44:55.*

What both halves have taught is saved in `profiles/` (the [format](code.md#the-common-data-format)). The second half can begin with this file, for example after a restart of the program at half-time, and later matches of the same team can begin with it, too.

## One score: how far from normal

"Does the team still play as usual?" needs one answer, not fourteen. So once per minute the last 5 minutes are compared with the normal, metric by metric and place by place, and the **deviation score** is the largest of these distances. **1 is the edge**: when nothing has changed, 19 of 20 moments are below it. The score comes with its reason, for example "the ten places, 5.7 m away" or "width, 32 instead of 40 m".

![Both teams in the same minutes: all distances from the normal, and the ten places on the pitch](images/day23_score.png)
*Minutes 40 to 45 of the first half, without the ball. Top: the home team plays as usual. Bottom: the away team does not. All of its 13 metrics are normal, but its ten places are 5.7 m from the normal ones on average.*

- **The largest distance, not the average.** The back line, the centre of the team, the goalkeeper and the ball go up and down the pitch together. An average would count that four times, the largest distance counts it once. And a team that changes one thing only would hide behind everything that stays normal: in the picture above, the average of all distances is only at 0.8 of its own edge.
- **The edge is farther out than the normal range.** The normal range (2 usual distances) is made for one metric. Whoever looks at 13 metrics and the places at the same time finds a metric outside in about every third moment, although nothing has changed. So for the score a metric has to be 3 usual distances away.
- **It was measured where nothing can have changed.** `shuffled()` takes a real match and shuffles its spells with the ball like a pack of cards. The team plays the same attacks, only in another order, and whatever has changed during the match is gone. There the score is above 1 in 4.7% of the moments of seven matches (5.8% in the Bundesliga, 2.1% in the sample matches). The limits themselves are older than the Bundesliga matches, but the usual distances behind them had to be measured again: with those of the sample matches alone it was 18% there.
- **The ten places count once, too.** Each of them is compared with how far it usually strays. The back four stand more still than the others, and even after a whole half two maps of the same team are still about 1.5 m apart.
- **When there is an answer.** In the first half from 20:00 on: it learns for 15 minutes, and the minutes that are judged must not be among them. In the second half from 5:00 on, because the first half is remembered. With less than 30 s of play in the last 5 minutes there is no answer, and also when too few players are in view or nothing new has been seen (see [below](#how-sure-is-it)). A live match gives the same scores.

**After half-time** the whole second half is compared with the whole first one in the same way. It is done twice, the second time only with the minutes in which the team is ahead (or level, or behind, whatever both halves have most of), because a team that is ahead may play in another way. And when the second half has learned its own normal, after 15 minutes, it compares that with the first half: what is beyond the edge is no longer mixed. A normal halfway between the old and the new is one that the team never plays. In the two sample matches nothing is that far apart so early. Rostock is, with its [new formation](findings.md#five-matches-of-one-bundesliga-club). But 15 minutes are a long time. So the ten places are asked [much sooner](#at-half-time).

**A score above 1 is not yet a change.** It says that these minutes were not normal. That also happens when nothing has changed, and often for some minutes in a row, because the windows overlap. Whether it lasts is [another question](#does-it-last).

## The score through the match

![The score of both teams with and without the ball, minute by minute, under the goals, substitutions and cards](images/day25_score.png)
*One column per moment: the five minutes before it against the normal. Grey = as usual, coloured = beyond the edge. The paler a column, the less sure it is; with low confidence only an outline is left. Hatched = no decision. Three or more coloured columns in a row also say what is behind them.*

- **One coloured column means little.** When nothing changes, about 1 in 20 is coloured, too. And neighbours share four of their five minutes, so three in a row are not three proofs.
- **The colour comes later than the change.** The away team changes at 40:03 of the first half, and its columns are coloured from 43:00 on, when most of the five minutes behind them are new.
- **The colour does not say whose doing it is.** For that one has to look at the reason, and at the other team.

**Has the game moved, or has the team changed?** What the score looks at is of two kinds. The back line, the centre of the team, the goalkeeper and the ball say *where* on the pitch the game is played. The size of the team, the gaps between its lines, the distance to the opponents and to the ball, and the ten places say *how* the team plays there.

![What is behind the score: six kinds of distances through the match, for both teams with and without the ball](images/day25_reasons.png)
*What is behind the score, always for the two teams that see the same minutes of play. Orange = more than normal, purple = less, dot = beyond the edge; hatched = no decision, or too few players in view for the ten places. At 38:00 and 39:00 of the first half both teams have dots in the top row, in opposite colours: the game is played at the away end. From 43:00 to half-time only the away team has dots, all of them for its ten places: this team plays in another way.*

So the reason tells whether to ask about the game or about a team. It does not tell whose idea it was. In the sample matches it looked as if a team that changes was always alone: when the reason was how the team plays, the other team was beyond the edge as well at 2 of 19 moments. In the five Bundesliga matches it is 51 of 112, not much less than when the reason is where the game is played (33 of 56). When one team closes up to hold its lead, the other one has less room, and both are not as usual. And a game that has moved can still be the choice of a team: one that drops back on purpose moves it, too.

## Does it last

![The count of both teams through the match Düsseldorf - Nürnberg, under the goals, substitutions and cards](images/day26_lasting_J03WPY.png)
*Düsseldorf – Nürnberg 0–1. Every brick is one answer "not as usual": the dark ones are new in this minute, the pale ones are from the minutes before. A usual minute takes them all away. From 9 bricks on the change is lasting. Grey = the game has moved, not the team.*

A team that is not as usual for one moment proves nothing, and three moments in a row hardly more, because they share most of their minutes. So the answers are counted, for each team:

- **Every "not as usual" is a point.** Once per minute there are two answers, one with the ball and one without it, so a minute can give two points. A team that is not itself in both phases at the same time is far less likely to be there by luck.
- **Only new play counts.** While the game is stopped the answer stays the same, and that proves nothing.
- **A usual minute sets the count back to 0.** What was before it was *temporary*. When there is no answer at all, the count waits.
- **With 9 points the change is *lasting*.** When the half ends before that, the question stays open.

The two kinds of reasons (see [above](#the-score-through-the-match)) have a count each: "the team plays in another way", and "the game is played in another place". A live match gives the same counts.

**Why 9 points?** In 2,800 shuffled matches, 400 of each of the seven, in which nothing can have changed, one team or the other seems to have made a lasting change in 1 match of 36 (in the Bundesliga alone 1 of 27). With 8 points it is 1 of 23. There is also a stricter test, because a real match has waves: for some minutes one team pushes the other one back, and in a pack of single spells they are gone. So whole blocks of two minutes were shuffled, for both teams together. There it is 1 match of 23 (Bundesliga 1 of 18). A part of that is real: the minutes after a real change are in the pack, too, and sometimes two of these blocks come to lie next to each other.

**How much does it find, and how soon?** One team was made to play in another way from some minute of a shuffled match on. When the whole team plays 5 m deeper, that is called lasting within 10 minutes in 77% of the matches, and within 17 minutes in 96%. When only the back four drops, by 4 m, it is 52% and 82%.

![How many known changes are called lasting within so many minutes](images/day26_known_changes.png)
*Each line is one change that begins at a known minute: in how many of 280 matches it is called lasting by then. Dashed: the same change as the uppermost line, but after five minutes the team plays as before.*

**What it cannot do yet:**

- *Lasting* means that it is no coincidence. It does not promise that it goes on. A team that drops by 5 m and comes back after only five minutes still gets its 9 points in 24% of the matches. Then a usual minute ends it, and the end is written down.
- Small changes are often missed: 3 m deeper is found in 35% of the matches within 17 minutes. And one player alone is hardly ever enough: a forward who drops 12 m into midfield is found in 13%. The [search for the moment](#when-did-it-change) finds more of both.
- It does not say when exactly the change began. The first point usually comes 3 to 5 minutes after a large change, and later after a small one. There is [another rule](#when-did-it-change) for the moment.
- A change at half-time is not its business. The second half learns its own normal in 15 minutes, so the count can only see the first of them. There are [other rules](#at-half-time) for that.

## When did it change

![The players who go to another place in the second half of Düsseldorf - Nürnberg](images/day30_moves_J03WPY.png)
*Düsseldorf – Nürnberg, second half. Top: the team after each move, without the ball; the arrow begins at the old place. Bottom: where the player stands in every minute, and the line that is found. Pale = when it may also have been. [A local newspaper](https://www.ddorf-aktuell.de/2022/10/15/duesseldorf-heimniederlage-kraftlose-fortuna-verliert-01-00-gegen-den-1-fc-nuernberg/) writes in one sentence about three substitutes and about Karbownik's (8) move into the centre; the three came on at 17:32.*

To find the moment of a change, the system looks back at the whole half. There is one value per minute, for example the width of a team, and through these values goes a line that stays level until something changes. Then it goes to a new level, in one step or on a slope. The line has to be near the values, and a minute with much play behind it pulls more than one with little. But every change has a price: with a step in every minute the line would meet all values and say nothing. So a change has to bring the line so much nearer that it is hardly luck. Of all lines the cheapest one is taken, distances and prices together. (For lines that only make steps, this is called PELT in the literature, [Killick et al., 2012](https://doi.org/10.1080/01621459.2012.737745). The library [ruptures](https://github.com/deepcharles/ruptures) finds the same steps in all halves that were compared.)

This is done for every metric of both teams, and for the place of every player, measured from the centre of his team. A player only makes steps, because he stands on one place or on another. When several metrics may have changed at the same time, that is one change, and the clearest of them speaks for all.

### Suddenly, or little by little?

![The four changes of a team in seven matches, minute by minute](images/day31_slow.png)
*All changes of a team that were found in the seven matches. One dot per minute, the larger, the more play; dashed on the left = the average of the first half; line = what is found; pale = where the middle of the change may be. Triangle = substitution of this team, square = red card, circle = goal.*

A coach gives a new order, and one minute later everybody stands somewhere else. A tired team sinks back little by little. So the best step is compared with the best slope, one that takes ten minutes or more. Only when one of the two is clearly better, the system says which one it was. Of the four changes in the picture only one has an answer: St. Pauli closes up little by little.

How good is that? In shuffled matches a team was made to change from a known minute on. When the whole team drops little by little, by 0.3 m per minute, the system says so in 94% of the matches. With 0.2 m per minute it is 71%. When it drops by 3 m at once, that is called sudden in 36%, and when the back four drops by 4 m, in 54%. At nearly all the others it says that nobody can tell. The wrong answer is rare: 4% and 3% of the sudden changes are called slow, and 1% of the slow ones sudden.

![How often a slow change is found, by five rules, and what the system says about it](images/day31_known_changes.png)
*280 shuffled matches for every line, 40 of each of the seven. One team changes from a minute between 15 and 20 of a half on. Left: how often a slow change is known 20 minutes later. Right: what the system says about it at the end of the half.*

- **The second half remembers the first one.** The average of the first half stands in front of the second one like one more row. It counts for four minutes of play, as in [the normal](#what-is-normal-and-how-far-is-far). Nürnberg shows why. In its second half alone the best step has a strength of 20, far from the price of 34. Together with the first half, in which this team was 40 m wide without the ball from beginning to end, it is 38. When a team has changed in the middle of the first half, only the time since then is remembered. The average of the whole half would be neither the old team nor the new one, and at half-time the same change would seem to come once more.
- **Slow changes need patience.** When a whole team drops by 0.3 m per minute, that is found within 15 minutes in 45% of the matches and within 20 in 98%. By then it stands 6 m deeper. The [count](#does-it-last) needs longer: 58% after 20 minutes. With 0.2 m per minute it is 48% against 12%, and when a team gets narrower by 1% per minute, 24% against 5%.
- **Two classic rules find as much, not more.** CUSUM ([Page, 1954](https://doi.org/10.1093/biomet/41.1-2.100)) is a money box for each direction: what a minute is beyond the usual goes in, and a usual minute takes something out. EWMA ([Roberts, 1959](https://doi.org/10.1080/00401706.1959.10489860)) is an average that forgets. Both were made for slow changes. Their limits were set so that all three rules are wrong about equally often, and then they find about the same number of slow changes. (CUSUM is a little better at small sudden ones: 3 m at once in 85% of the matches after 20 minutes, against 74%.) So it is not the rule that sets the limit, it is the few minutes of play. The engine keeps the line, because it also tells from when to when, and from what to what. And a second rule would be a second chance to be wrong.

### A player seldom moves alone

![When players go to another place, and three times a teammate who moves with somebody else](images/day33_company.png)
*Top left: all moves that are clear without any help, and how far each of them is from the nearest event. The other three: the teams after a move, without the ball; the arrow begins at the old place. Orange = found only because a teammate moves, too.*

Players drift for some minutes, and then they come back. So a move has to be very clear before it is believed: with a strength of 97, where a change of a team needs 34. But three things make it much more likely that a move is real, and there less is enough:

- **Something happens in the same minute** that gives the coach a reason or a chance: a goal, a substitution of this team, a red card, or the end of a long stoppage. In the seven matches 23 moves in the middle of a half are clear without any help. 10 of them come in the very minute of such an event. Anywhere else in the same halves it would be 4. So there a strength of 80 is enough. (A substitution of the opponents does not count. Only 1 of the 23 comes with one, and by luck it would be as many.)
- **A teammate goes to another place.** Who leaves his place makes room for somebody else. So when one move is clear, the teammates are asked again, and at most two minutes from his a strength of 50 is enough. That finds six more moves in the seven matches. By luck it would be 0.3.
- **It is half-time.** 11 more moves are clear without any help, all of them made in this one break. There a strength of 60 is enough (see [below](#at-half-time)).

The event only says that a move is more likely. It does not say when it was: the cheaper price only counts for a player whose positions alone put his move into that minute.

![How soon a live match knows that one player has moved, and that two players have swapped their places](images/day33_sooner.png)
*Shuffled matches in which somebody moves at a known moment in the middle of a half, 280 for every line. Grey = without these rules, blue = with them. When two players swap their places, both of them have to be known.*

**What does it bring?** Moves are known sooner, and more of them. When two players swap their places in the minute of an event, a live match knows both after ten minutes in 79% of the matches instead of 56%, and at any other time in 87% instead of 68%. One player who goes 12 m somewhere else in the minute of an event is known by then in 56% instead of 41%.

**What does it cost?** More chances to be wrong. In 2,800 shuffled matches (counted with a faster copy of the rule) a live match, which asks after every minute, sees a false move in 1 of 43, and without the three rules in 1 of 67. When the match is over it is 1 of 215 instead of 1 of 311.

**And the metrics of a team?** For the width and the others the same was tried, and it is not in the engine. When both ways are wrong equally often, a lower price at events and a higher one everywhere else only moves the finds from one place to the other: a team that drops by 3 m at an event is known after ten minutes in 30% of the matches instead of 25%, and at any other time in 27% instead of 29%.

### At half-time

Half-time is the best chance of all. The coach has everybody around him for a quarter of an hour, and it is the only moment of a change that is known beforehand. So there are two more questions, and the first half answers them, because all of it is known:

- **Does the team stand in another way?** From minute 5 to minute 15 of the second half this is asked again every minute: are the ten places of these minutes beyond the [edge](#one-score-how-far-from-normal), measured from those of the whole first half, or of the part since the team has changed for the last time? The answer has to be yes twice, with the ball and without it. These are different minutes of play. One of the two is often beyond the edge by luck, but hardly ever both. From then on the first half does not tell any more where the places of this team normally are.
- **Who stands somewhere else?** The second half of a player remembers where he stood in the first one since his last move, like the metrics of a team do: as one more row in front of the minutes, worth four minutes of play at most. A step right behind this row means that he stands somewhere else since half-time.

![How soon a live match knows that something has changed at half-time](images/day34_half_time.png)
*Shuffled matches in which something changes exactly at half-time, 280 for every line. Grey = when only the ten places are asked, and only once, after 15 minutes (so it was until Day 34 of this project). Blue = now.*

**What does it bring?** Rostock's new formation is known after 6 minutes of the second half and not after 15, together with the two defenders who have moved most. In the test, two players who swap their places are both known after ten minutes in 95% of the matches, and one player who goes 12 m somewhere else in 81%. When one player goes 10 m and three teammates 5 m, the system knows by then in 67% that something has changed. But it hardly ever names all four of them, because 5 m are too few to be sure of one player. In five of the 14 teams of the seven matches somebody stands somewhere else after half-time, and that is known after 3 to 6 minutes.

**What does it cost?** Hardly anything. In 2,800 shuffled matches a player seems to have moved at half-time in 12 while the match goes on, and in 1 when it is over. The team seems to stand in another way in 41. But 36 of these are made from the match of Rostock: its pack of cards holds both formations, and sometimes one half gets more of the new one. From the other six matches it is 5 of 2,400.

### How exact, how often wrong, how much found

**How exact is the moment?** Nobody knows the true one in a real match. So 47 minutes were made up, again and again: a team has the ball for some seconds at a time, about as often and as long as in the sample matches, and every spell strays from its level by luck. The unit is the usual distance of [one minute of play](#what-is-normal-and-how-far-is-far), for example 2.3 m of width without the ball.

![Six made-up halves: what is true, and which steps are found](images/day29_steps.png)
*Each picture is the most typical one of 99 such halves. Dashed = what is true, orange = the line that is found, pale = where the step may also be.*

- **One value per minute, not one per second.** Two seconds in a row are nearly the same picture. Who counts them as two proofs finds 17 steps in every half in which nothing changes. With one value per minute there is a step in 1 of 20 such halves.
- **The moment comes with its doubt.** A step may also have been where the line would be nearly as good. When a step is large enough to be found most of the time, the true moment is among these in 19 of 20 halves or more.
- **A small change has no exact moment.** A step of 4 (9.2 m of width) in the middle of a half is found every time, and in 9 of 10 halves to within a minute. Half of that is found in 86% of the halves, and its moment is typically one minute off, but one time in ten more than 7. That is not a weakness of the search: in some minutes of play there is no more to see.
- **Several metrics together see more.** When four of them change at the same time, a step of 2 is found every time, and in 9 of 10 halves to within two minutes.
- **A slow change is not a step.** A line with steps only makes one somewhere in the middle, and that moment means nothing. This is why the line may also slope.

![How often a step is found and how far off its moment is, by its size](images/day29_how_exact.png)
*One step after 25 of 47 minutes, 400 made-up halves for every dot. Left: how often it is found. Right: 9 of 10 moments are not farther off than this (only where the step is found in at least half of the halves).*

**Real matches are wilder**, and there are many series in them. Four things make up for that:

- *With the ball and without it together.* The two phases are made of different minutes of play. When both change at the same time, that is two proofs of one change.
- *Every series strays in its own way.* Two minutes in a row should be alike, and how much they differ tells how far this very series strays. That is mixed with the table for all teams.
- *A wild minute is pulled in.* The ball flies over everybody, and for a minute nobody is near it. That is no change. So no minute counts for more than 3 usual distances from the middle one.
- *The price is much higher.* Whoever looks at so many series finds a change in one of them by luck.

**How often is it wrong?** The prices were chosen with [shuffled matches](#one-score-how-far-from-normal), in which nothing can have changed. In 2,800 of them, 400 of each of the seven, a team changes in 1 of 147 when the halves are over, the game seems to move in 1 of 700, and a player goes to another place in 1 of 215. A live match asks after every minute, so it has many more chances to be wrong. There it is a team in 1 match of 43, about as often as with [the count](#does-it-last), the game in 1 of 233 and a player in 1 of 43. In the stricter test, in which whole blocks of two minutes are shuffled for both teams together, a live match finds a change of a team in 1 match of 19. It finds more moves of the game (1 of 13) and of players (1 of 8), but many of these are real: in such a pack, a player who went to another place during the match stands on both places by turns.

![How often a known change is found, by the count and by the line, and how far a player has to go](images/day30_known_changes.png)
*Shuffled matches in which something changes at once at a known minute, 280 for every bar and every dot. Left: a change of a team. Grey = it is called [lasting](#does-it-last), blue = the line finds it, at most 5 minutes from the true moment. Right: a player who stands so many meters somewhere else from this minute on, [alone](#a-player-seldom-moves-alone).*

**How much does it find?** Much more than the count, and small changes above all. When the whole team plays 3 m deeper, the count calls that lasting within 17 minutes in 35% of the matches, and the line finds it in 74%. For a back four that drops by 4 m it is 82% and 99%. The moment is good, too: half of these changes are found at the right minute, 9 of 10 at most three minutes off, and in 97% or more the true minute is among the possible ones. A player has to go rather far. With 10 m he is found within 17 minutes in 81% of the matches, with 8 m in 47%.

**What it cannot do yet:**

- *Many changes have no moment.* "Suddenly or little by little", somewhere in ten or twenty minutes: more is often not to be had from one half.
- *A change needs some minutes after it.* Five minutes after the whole team has dropped by 5 m it is found in 72% of the matches, but with 3 m in 8%. The same is true for a change in the last minutes of a half.
- *When is not why.* What happens in the same minute need not be the reason.

## One list of all changes

![Every change of the match Düsseldorf - Nürnberg in one list, next to the clock of the match](images/day34_list_J03WPY.png)
*Düsseldorf – Nürnberg 0–1. One line for every change, next to the clock of the match. Dot = when it was, pale bar = when it may also have been, black mark = when a live match knows it.*

By now three rules look for changes, and each of them sees another side. [The count](#does-it-last) says that a team is not as usual, and that this lasts. [The line](#when-did-it-change) says when a metric leaves its level, and which player goes to another place. And [at half-time](#at-half-time) the whole first half is there to compare with. They often see the same thing. A centre-back goes up into midfield, two teammates close the gap, the team becomes narrower, and from then on it is not as usual: for a coach that is one change, not four. So what may belong together becomes one entry of one list:

- **Teammates who go to another place**, with at most two minutes from one to the next.
- **A metric of the team**, when it may have changed at the same time, and its best moment is at most five minutes away from theirs. Anything farther away is told on its own, because nobody knows whether it belongs to them.
- **What the count calls lasting** goes with the last change before it that has the same reason, for example the width, or the places of the players. That may be much later: a team that has dropped back is not as usual for the rest of the half, again and again, and it is still the same change. Another metric has to follow within ten minutes. Without any such change it is an entry of its own.
- **How far the teams are apart** is not the affair of one team alone. When one of them drops back by 5 m, both see it: its back line is 5 m farther from the opponents, and theirs is 5 m farther from it. So this is one change of "both teams". Only when one of them has become longer or shorter at the same time (its depth, or the gaps between its lines), or stands in another way since half-time, the list says whose doing it was.
- **Where the game is played** is another matter than how a team plays. These two are never mixed.

Every entry says when it was and when it may also have been, the score, who does what and from where to where, what else happens at that time (a goal, a card, a substitution), and whether it lasts. That one thing comes with another is worth a look. It is no proof of a reason. Two more things are new:

- **How sure is it?** *High* confidence when two proofs agree: a metric and the count, a teammate beside a player whose own move is clear without any help, the ten places and one of the players. Or when one proof alone is half again as clear as it has to be. Everything else is *medium*.
- **Since when is it known?** The match is played again, and the same rules are asked after every minute, until they find this change for the first time. So the list of a finished match also says what a coach would have known at which minute.

**What is in it?** 28 changes in the seven matches, 20 of them with high confidence. 22 times somebody goes to another place and nothing else changes, five times the team plays in another way, and once the game is played in another place. Half of them are known at most 8 minutes after they happen, and the five at half-time after 3 to 6 minutes. The 4–0 against Regensburg is the only match without any.

**How often is it wrong?** Every rule may be wrong, so all of them together are wrong more often than each of them. In 5,600 shuffled matches, in which nothing can have changed, the list says something anyway in 1 of 20 when the match is over. Half of these come from the match of Rostock again. From the other six it is 1 of 37. With high confidence it is 1 of about 350. While a match goes on, one of the rules says something wrong at some minute in 1 of 13, as often as before Day 34. Some of that is taken back when more has been played. In the stricter test with whole blocks of two minutes it is 1 of 7 and 1 of 3, but these packs hold real changes, too.

`main.py` prints the list, and `python checks/plot_list.py J03WPY` draws it.

### How small a change does it find?

![What if a back line had crept back by 30 cm per minute?](images/day36_creeping_back.png)
*What if? Into the real match Düsseldorf – Kaiserslautern goes a change that was never there: from the 60th minute on the back four of Düsseldorf creeps back by 30 cm per minute. Left: the last ten minutes, and where these four really stood. Right: the distance from the back line to the opponents, one dot per minute, and the line that is found.*

Every rule above was tested on its own. But a coach reads the list. So here the list is tested, with all rules together. A change that was never there is put into a match, and nobody tells the system. Then the list has to say it: at the right time, about the right team, and once. This was done with changes of many sizes that begin somewhere between 10:00 and 30:00 of a half, 56 times for each size, eight in each of the seven matches. And it was done twice: in the real match, with everything else that happens in it, and in a [shuffled](#one-score-how-far-from-normal) one, in which nothing else can have changed.

![How many changes of every size are in the list, and how soon a slow one is known](images/day36_how_small.png)
*Top: changes that come at once. How many of them are in the list at the end? Dashed: the size that is found in 9 of 10 real matches. Bottom: changes that come little by little, from the 60th minute on. How many of them does a live match know after so many minutes?*

| what changes at once | found in half of the real matches | in 9 of 10 real matches | in 9 of 10 shuffled ones |
|---|---|---|---|
| the whole team drops back | 2.4 m | 3.4 m | 2.9 m |
| the back four drops back | 2.8 m | 4.5 m | 3.0 m |
| everybody comes nearer to the middle, so the team is narrower | 14% | 23% | 19% |
| one player goes somewhere else | 7.5 m | 14 m | 10 m |

- **A back line that creeps back is found.** With 30 and with 20 cm per minute it is in the list every time, in all real and all shuffled matches, and so is a whole team that does so. In a real match it is typically known after 17 and after 21 minutes, when they stand 4 to 5 m deeper. And 9 times in 10 the list also says that it came little by little. With 10 cm per minute it is only 3.5 m when the match is over. That is in the list in 13 of 28 cases in the real matches, and in 81 of 112 in the shuffled ones.
- **A real match is harder than a shuffled one.** In a pack of cards every attack is on its own. In a real match one team pushes the other one back for some minutes, and then it is the other way round, and a small change looks like one more of these waves. So the shuffled matches say what the rules can do, and the real ones what a coach can expect. (All limits were set with these seven matches, too. In others it may take a little more.)
- **Less than 2 m is too little.** In one minute of play the distance from a back line to the opponents usually strays by 1.1 m with the ball and by 1.3 m without it, although nothing has changed.
- **What the list says about them.** Half of the changes that come at once and are found are known after 9 minutes. The moment is right to the minute in half of the cases and at most 3 minutes off in 9 of 10. The size is 0.8 to 1.4 times the true one in 8 of 10 (0.8 to 1.5 in the real matches). A small change mostly looks larger than it is, because it is only found when the ups and downs of the match happen to help.
- **Every change is told once.** That was not so before this test (Day 36). When a whole team dropped back by 5 m, the list also blamed the other one, in 91% of the real matches. When it did so in the middle of the first half and stayed there, it seemed to do it once more at half-time, in 39% of the shuffled matches. And a slow change could be two entries, one from the line and one from the count. Now 2 of 1,269 changes that come at once are told twice or bring in the other team, and 5 of 374 slow ones.

**What it cannot do yet:** when a team has lost a player with a red card, its nine places cannot be compared with the ten of before. So the list still says what the metrics of this team do, but not who of the nine goes where. (That is why the last line of the table was tested 54 times and not 56: in one half there was a red card.)

`python checks/plot_how_small.py` draws the first picture, also for another match. With `8` behind it, it does the whole test (about 15 minutes for every match).

### What could it not see?

![One match in the pictures of five cameras, and what is left of the list of changes](images/day37_what_is_left.png)
*Düsseldorf – Nürnberg again, but seen by cameras that follow the ball and show less and less of the pitch. Numbers = the changes of the list. Blue = a change like this would be seen at this time, hatched = no decision.*

When the list says nothing about some minutes, that can mean two things: nothing has changed, or nobody could have seen it. A coach has to know which one. So `main.py` also says from when to when it would have seen two large changes: a team that drops back by 5 m, and a player who goes 15 m somewhere else. At all other times there is no decision.

This is known without any change. A step comes into the list when it is worth its price, and what it is worth can be computed before anything happens: the larger the change, and the more play is in view before it and after it, the more. That is why the last minutes of a half are always hatched, even with the whole pitch in view: after them comes too little to prove anything. And every match has its ups and downs, which may hide a part of a change. So the system only says that it would see one when that would be worth twice its price.

**Does it keep its word?** Data was taken away from the seven matches in every way that a camera can fail: the picture is too narrow, from the beginning or from some minute on. Players or the ball are lost again and again, 10 s at a time. One player is gone for good. There is no picture for ten minutes, or until the half is over. And in each of them one team dropped back by 5 m at some minute, which it never did, 392 times in all.

![What the list says about a team that drops back while data is missing](images/day37_no_decision.png)
*One team drops back by 5 m while data is missing. Green = it is in the list. Grey = it is not, and the system says "no decision". Red = it is not, and the system thinks that it would have seen it. On the right of every bar: how many lists have something new in them when nobody drops back.*

- **When it says that it would see the change, it does,** in 164 of 169 cases, no matter what is missing. (Four of the other five are the same one: at that time the opponents really change, too, and the list believes that it is their doing.)
- **When it says "no decision", it is careful.** The change is in the list all the same in 82 of 223 cases. A match can be kind, but nobody can count on that.
- **Missing data invents little.** When nobody drops back, 16 of 217 lists have something new in them. These are only six different changes. One comes back nine times: at half-time a forward goes 11 m to the right, and with everything in view that is worth 59.6 where 60 are needed. Two are real: they happened while the camera was off, and are told as soon as somebody can see again. That leaves three in seven matches.

Before this test it was much worse. When somebody had zoomed in during a match, two of five lists told of a change that never happened. What was wrong there is [question 4](#how-sure-is-it) below.

`python checks/plot_blind.py J03WPY` draws the first picture. With `4` behind it, it does the whole test (about five minutes for every match).

## One record for the report

The list is only words. A coach wants to see it, and an analyst wants the numbers. So `main.py` also saves everything about the changes in one file, `reports/<match>.json`. The report and the language model read this file and nothing else, and so will the app and the screen next to the pitch. So nobody can say anything that the system has not found, and nobody has to choose a picture for it.

**A change is a list of facts. A fact can be said in one sentence, and it brings the chart that proves it:**

| a fact | for example | its chart |
|---|---|---|
| a metric has left its level | Nürnberg without the ball: 40.0 m wide, then 33.8 m | this metric in every minute of the half |
| somebody goes to another place | Karbownik, from back left to middle, 18 m | the ten players before that and after it |
| the team stands in another way since half-time | Rostock's ten places without the ball: moved by 4.8 m | the ten places in both halves |
| the team is not as usual, again and again | Nürnberg from 40:00 to 51:00, 14 points | how far it is from its normal, every minute |

The first fact says what has changed, so its chart is the first one to show. Whoever tells another fact shows the chart of that one.

- **A chart has to prove its fact.** All numbers of a chart are in the file. Before it is written, the numbers of every fact are worked out once more, from its chart alone. When they are not the same, the program stops. That is no formality: on its first day this rule found two charts that did not show what was said.
- **What is usual stands next to it.** Nürnberg becomes 6.2 m narrower. Between two such parts of a half up to 2.4 m would mean nothing.
- **And so does what speaks against it.** When the game is played near its own goal, a team without the ball is narrower anyway. So next to every metric stands what it would be now if only the ball had gone somewhere else. For that the system measures how this metric follows the ball, in the minutes before the change, in those after it and in the other half, each on its own. After 16:00 the ball is 12 m nearer to Nürnberg's goal. That alone would make the team 39.0 m wide, and not 33.8 m.
- **What came before it and after it** is there, too: the shots and the balls won of both teams. That one thing comes after another is no proof that it is the reason, and the record never says so.
- **What nobody could see** is there as well, and how often the list is wrong.

How the file is built is written down in [code.md](code.md#the-record-of-a-match).

### The evidence in pictures

`python report.py J03WPY` draws every fact of a record. It needs this file and nothing else, no match and no data. Picture `1a` shows what the first change in the list is, `1b` says more about it. At the top stands what is said, and when that was. Whoever looks at it during a match has little time, so one rule holds in all four kinds of pictures: **grey is how far it goes up and down when nothing changes, and a colour is what there is.** One only has to see whether the colour leaves the grey.

![The width of Nürnberg in every minute of the second half, before the change and after it](images/day39_width.png)
*A metric has left its level. One dot is one minute, and the large one on the left is the whole first half, which counts for four minutes of play. Dashed = how wide Nürnberg would be if only the ball had moved. On top is what else happened in these minutes, and when the change may have been.*

![Hansa Rostock before half-time and after it: number 34 leaves the back line](images/day39_players.png)
*Somebody goes to another place. The arrow begins at the old place of a player. If he had not moved, he would still be somewhere in the grey. Rostock had five men at the back, and after half-time there are four, with number 34 in front of them.*

![The ten places of Hansa Rostock in both halves, with the ball and without it](images/day39_places.png)
*The same team, asked in another way: the ten places, whoever stands there. Every line begins where the same place was in the first half.*

![How unusual Nürnberg is in every minute of the second half](images/day39_count.png)
*A team is not as usual, again and again. One column is one answer about the last five minutes. So many of them are blue as the change has points, and nine are enough to say that it lasts. Pale = not as usual either, but that was soon over, or nobody had played since the last answer.*

Does a picture really show what is written above it? Nobody can look at every picture. So the tests read them back: the average of the dots has to be the line, an arrow has to be as long as it is said, and the coloured columns have to be as many as the points.

### One page for a coach

The same command puts all of it on one page, `reports/J03WPY.html`. It is a single file with the pictures inside. So it opens in every browser, also on a phone and without the internet, and it can be sent to somebody as it is. It answers four questions, in the order in which they are asked:

| question | answer |
|---|---|
| When does something change? | The match as a pitch. The clock runs from the left to the right, and half-time is the halfway line. Every change is a flag, of the home team above, of the away team below. A white flag has medium confidence, and a line at its foot says when the change may have been. Hatched: nobody could have seen one there |
| What is it? | One sentence for every flag |
| How do you know? | Behind every flag its pictures, how sure it is, and what happened before it and after it |
| What did you miss? | From when to when a large change would have been seen, and how often the list is wrong |

![The upper part of the page: the match as a pitch with six flags, and the same in plain words](images/day40_report.png)
*Düsseldorf – Nürnberg 0–1. Everybody who knows a football pitch can read this clock. The two long lines belong to changes that nobody can date exactly.*

Whoever reads this page has never seen the data. So it does not say "period 2, 17:00: 8 M. Karbownik goes from back left to middle, 18 m", but "62' Karbownik (8) goes from the left of the defence into midfield". The minutes are those of the match, the distances are whole meters, and a metric is told by what the team does: it "plays narrower". The exact numbers stand in the pictures.

### In plain words

A list is not a story. So at the top of the page a language model tells the match, clearly set apart from the evidence. It is a small one that runs on this computer (`python get_model.py` brings it). It costs nothing and needs no internet, and nothing is sent to anybody. Without it the page is the same, only without these sentences.

Language models write well, but they also make things up. So this one decides nothing, and nobody simply believes it:

- **It gets facts, and no data.** One change at a time, for example: *Team: Fortuna Düsseldorf. When: in the 62nd minute. Score: Fortuna Düsseldorf is 0–1 behind. What changes: Karbownik goes from the left of the defence into midfield. At the same time: Fortuna Düsseldorf makes three substitutions.* All of that is true already, and the model only says it in other words. It tells five changes at most, those with high confidence first.
- **A program reads every sentence.** The model may use the words of the facts, some 160 that claim nothing on their own, and a few more for what really happens: "drops" only for somebody who goes back, "compact" only for a team that becomes smaller. "Because", "tired" and "clever" are not among them, so it cannot even say why. Some ordinary words claim something together, like "takes the lead" or "plays for time", and these are known, too. Every number has to stand for the same thing as in the facts, every place has to belong to the right player, and what was before and what is now must not change their places. And everybody has to understand a number: "17 m from the centre" is not enough, because a pitch has a centre, too.
- **When something is wrong, it gets another try**, four in all. After that the facts are told in ready-made words, and the page says so.

Does this checker do its job? Nobody can try all sentences that a model may write. But most mistakes are of a few kinds: two numbers, two places, two players or two teams change their places, it is another minute, "34 m wide" becomes "34 m narrower", or something is added, such as "it wants to protect the lead". 11,000 such sentences were made out of true ones, for every metric and for every way that a player can go, and none of them gets through. It also throws some away that are right. That costs another try, and nothing else.

And what does a real model make of it? Qwen3.5 4B, which `get_model.py` brings, told all 28 changes of the seven matches in its own words, each at the first try, and 56 of 60 made-up changes of a team, which cover every metric. All of these sentences were read next to the facts, and every one is true. A smaller one, Gemma 4 E2B, is more than twice as fast, but it makes more mistakes on the way: once it wrote "with the ball" instead of "without the ball", and twice that the team changes its formation, although only three players had moved. None of that got through.

The first answers of these two also showed what was still missing. "They play narrower, with the ball 45 m wide before" has the right numbers, and yet it sounds as if the ball was 45 m wide. And "they make changes" means substitutions in football, also when only two players have swapped their places. Now the program knows both, and the facts are written so that a model can nearly copy them.

`python checks/check_teller.py` shows every answer of a model, and what the program says about it. At the end come all sentences that went through, next to the facts. Somebody has to read those, because no program can hear whether a sentence sounds right.

## From match to match

`main.py` saves what is normal for both teams in `profiles/`. So when the same club plays again, its earlier matches are known. Its averages would not help (see [One club has hardly any numbers of its own](findings.md#five-matches-of-one-bundesliga-club)), but the way it is lined up does. So the ten places without the ball are compared with those of every earlier match. Their numbers mean nothing from one match to another. Every place goes with one place of the other map, so that all together fit best, and the average distance is printed. From about 4.5 m on it is mostly another formation. That limit comes from the ten teams of the five Bundesliga matches: 21 of 24 pairs with the same number of centre-backs on the official team sheet are nearer than that, and 16 of 21 pairs with another number are farther.

![The ten places of Fortuna Düsseldorf in five matches](images/day27_matches.png)
*Five home matches of Fortuna Düsseldorf without the ball. Against St. Pauli it plays with three centre-backs.*

## How sure is it

"No decision" is better than a guess. So before anything is decided, four questions are asked.

**1. Was it measured?** When a player is out of view, the data source draws a straight line across the gap. Such a line can be recognized: a real player never stays on a perfectly straight line for a whole second, and every measurement shakes by some millimeters. (When the data is rounded to centimeters, it takes [4 s](code.md#the-common-data-format).) How good is such a guess? In the open play of both sample matches, a line across a gap of 2 s is right to within 1 m for 95% of the time, across 4 s for 58%, and across 10 s for 16%. This chance becomes the `confidence` of the position. Below 50%, that is after 4.6 s, the player counts as out of view.

![Home player 1 at the touchline, and how fast a guess becomes worthless](images/day24_filled_in.png)
*Left: home player 1 is hurt and stands at the touchline. Nobody measured him there, but he made the team look 64 m wide instead of 45 m. Right: the straight line is a good guess for two seconds. The place where a player was seen last is not even good for one.*

**2. Was the team in view?** A moment counts for a team when at most one of its ten outfield players is out of view, and a metric needs half of the play. How much is seen and how much is played decide together how sure an answer is:

| confidence | the team is in view for | seconds of play | a team that drops by 5 m is noticed in |
|---|---|---|---|
| high | at least 90% of the play | 60 or more | 89% of the moments |
| medium | at least 70% | 45 or more | 72% |
| low | at least 50% | 30 or more | 28% |
| no decision | less | or less | |

Both numbers count for the last minutes and for those that have taught the normal; the smaller one decides. The last column was measured: in both sample matches one team was moved 5 m back from some minute on, and everything was seen by cameras that follow the ball and show 40 to 105 m of the pitch. As long as the view stays the same, fewer players in it do not give more false alarms. But the system goes blind, and a real change stays hidden. So with low confidence "as usual" means little.

![One moment in the pictures of two cameras, and what the system says when a team drops by 5 m](images/day24_camera.png)
*Left: the same moment seen by a camera that shows 60 m of the pitch, and by one that shows 40 m; dashed = not in the picture. Right: how often the drop is noticed. The narrower the picture, the more often there is low confidence or no decision.*

**3. Is it still true?** When nothing new has been seen for 2 minutes, there is no decision. The last answer is no news, and during a long stoppage the coach may have talked to his players.

**4. Is it the same view as before?** Somebody zooms in, and now a team is only complete in the picture when it stands close together. It has not closed up, but every average says so. With a goalkeeper this is easy to see:

![A goalkeeper seems to go back to his goal, because somebody zooms in](images/day37_zoom.png)
*Düsseldorf – St. Pauli, second half. At 15:00 somebody zooms in until the picture shows 70 m of the pitch. From then on Düsseldorf's goalkeeper is only in it while the ball is near his goal, and then he stands deep: 9.2 m from his goal line on average. In truth it is 13.8 m, and before the zoom it was 14.1 m.*

Until this was tested (Day 37), the list told of a goalkeeper who had gone back to his goal. So now two parts of a match are only compared when everybody who is needed was in view for about the same share of the play in both of them (the two shares may be 40 percentage points apart, not more). For most metrics these are the ten players of the team, for the gap to the opponents both teams, for the goalkeeper only himself. Minutes with another view than most of the half count as if nobody had played, and what the first half has seen in another way is not remembered. Why 40? When a camera shows 60 m instead of the whole pitch, a team is complete in the picture for a quarter of the play less, and its averages are hardly wrong. With 50 m it is half of the play, and they are wrong by as much as they usually stray in one minute. A camera that always shows the same invents nothing: it sees both parts in the same way.

In Sample_Game_1 the system looks at 352 moments. It gives 268 answers, 215 with high confidence, 37 with medium and 16 with low. In this data nearly everybody is in view all the time, so only the amount of play makes the difference. At the other 84 moments there is no decision, and it says why: the normal is not known yet (60), there is too little play (10), nothing new for 2 minutes (8), or it is another view than before (6): home player 1 is hurt and waits at the touchline, and nine players are narrower than ten.
