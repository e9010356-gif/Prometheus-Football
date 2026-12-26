# How it works

From the positions of all players and the ball, 25 times per second, to numbers that a coach can use. Every rule below is short, and every rule was checked: drawn on the pitch, computed a second way, or compared with the event data, which the rules themselves never see.

- [What it measures](#what-it-measures)
- [Who has the ball](#who-has-the-ball) and [which moments count](#which-moments-count)
- [What happens after the ball changes hands](#what-happens-after-the-ball-changes-hands)
- [What happens around the game](#what-happens-around-the-game)
- [Where the players stand, and who](#where-the-players-stand-and-who)
- [The last minutes, recorded or live](#the-last-minutes-recorded-or-live)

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

**The lines** are set by where the players stand in each frame, not by their names, because roles change during a match: in Sample_Game_1, home player 7 starts in midfield and moves to right back after 28 minutes, when the player there is hurt. A substitute takes over his old place.

**The goalkeeper** is not part of the team shape; he has his own metrics. The Metrica files do not say who he is, so he is found by where he stands: behind all his teammates for 97 to 99% of the time in both halves of the two sample matches, and no other player for more than 1.4%. So a goalkeeper is whoever is the deepest player of his team for more than half of his own time on the pitch, each half on its own. A substitute goalkeeper is found in the same way, and no metric changes when one replaces the other. In a live match the answer is right 2 s after the kick-off.

![Team shape in three random frames](images/day10_shape_check.png)
*Home team in three random frames: convex hull (red area), centre (X), stretch index (dotted circle), depth × width (yellow box); away team in blue.*

![The three lines in the same frames](images/day11_lines_check.png)
*The same frames: back line (gold), midfield (orange) and attack (red), with the back line's distance from its goal line and the gaps between the lines.*

![Two moments with the same gap between the back line and the opponents](images/day13_line_opp_gap.png)
*Where the back line is on the pitch and how it stands relative to the play are two different questions. In these two moments the home back line (gold) is 40 m apart, but its distance to the opponents' centre (X) is the same 17.4 m.*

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

This is worked out from the positions alone, because a camera will not deliver events. A team gets the ball when for 0.4 s the player nearest to it is one of theirs and not more than 1.5 m away, and the ball changes its speed or direction there: a pass that only flies past an opponent goes straight on. It keeps the ball, also while a pass is in the air, until the other team gets it. When the ball is out of view, or when nobody has been near it for 5 s, there is no answer instead of a guess. A live match gives the same answers, 0.4 s later.

![Who has the ball, on the pitch and from the distances](images/day16_who_has_the_ball.png)
*32 seconds of Sample_Game_1. Left: the path of the ball in the colour of the team that has it. Home wins the ball at the corner of its own penalty area, and 13 s later it plays a pass from the edge of the other one. Right: the distances behind the answer; the triangles on top are the passes in the event data.*

How good is it? For 74% of the time that the ball is in view, the event data is sure whose ball it is: a pass is on its way, or it has reached a teammate and nothing else has happened since. There the rule says the same **97.4%** of the time, and 97.9% in the second sample match with the same settings. It also names the right team at the kick of 914 of the 961 passes. In 30 of the other 47 the passer had won the ball less than 0.4 s earlier: too quick for the rule, which only notices when a teammate keeps the ball. This data makes it easy, though: see [About the data](findings.md#about-the-data).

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

A grid of fixed 5-second blocks would cut a counter-attack in two, so here every window hangs on an event. `turnovers()` finds each moment of open play in which a team that has had the ball for at least 3 s loses it, and the windows around all of them are laid on top of each other. Every ball is compared with its own start, and it only counts until the ball changes hands again or the game is stopped. The event data, which is not used for this, also has the new team on the ball in 125 of the 130 turnovers (second sample match: 111 of 117).

![A typical lost ball and a typical won ball of the home team, and where both teams lose the ball](images/day18_on_the_pitch.png)
*Top: the home team loses the ball and closes from 44 to 37 m in 5 s; it wins the ball and opens from 38 to 46 m in 10 s. Both are the most typical ones of the match: their width and back line are nearest to the average. Bottom: where each team loses the ball, and what happens in the next 5 s.*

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

The simple answer is one average per name. It goes wrong as soon as two players change places: both averages lie in between, where neither of them plays. So `places.py` looks for ten places, not for ten names. Once per second of play every player gets one place, so that the whole team fits best, whoever it is. Then each place moves to the average of the players who stood on it, and both steps are repeated until nothing changes (this is called role assignment, [Bialkowski et al., 2014](https://doi.org/10.1109/ICDM.2014.133)). Everything is measured from the centre of the team, because the whole team follows the ball up and down the pitch.

To compare two halves, or the minutes before and after a goal, both start from one common map and then settle on a map of their own. So place 3 is the same place in both, and a change does not stay hidden: with the common map alone, the places of the away team seem to move by 1.0 m at half-time instead of 3.5 m.

![The ten places of both teams with and without the ball, and who stands on them through the match](images/day20_places.png)
*Left: the ten places of each team without the ball, and where the same players stand with it. Right: who stands on each place through the match; the players who move over are coloured. When 12 comes on for 1, player 7 becomes right back. The away team changes at 40:03 of the first half, although nobody comes on.*

**Zones** are words for a place. The pitch is cut into three thirds and five lanes (wing, half-space, centre, half-space, wing) along lines that are painted on every pitch: the sides of the penalty area and of the goal area, only longer. Two players who stand 20 cm apart can be in different zones. So zones are for reports and heat maps, and everything that is measured stays in meters.

![Heat map of the ball for both teams](images/day20_zones.png)
*Where the ball is while a team has it, in % of its time in open play. The zones are not equally large, so the colour compares with a ball that is everywhere equally often.*

## The last minutes, recorded or live

One frame is only a snapshot. So every metric is also there as an average of the last 1, 3 and 5 minutes. These windows only look back and never cross half-time, so a live match gives the same numbers as a recording, and with too little data there is no answer. `noise_floor()` measures how much such an average moves in normal play: a change has to be larger than that, or last long enough, before it means anything (see [What is normal, and what is not](findings.md#what-is-normal-and-what-is-not)).

There is no Python loop over frames. All 145,006 frames of the sample match, both teams, take a few seconds, and played second by second as if it were live, the measuring is about 40 times faster than the match.
