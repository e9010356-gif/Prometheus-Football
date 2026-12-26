# What it has found so far

Most of this comes from one open match, Metrica Sample_Game_1. The home team wins 3–1 and is ahead for almost the whole time. Many points were also checked in the second sample match. One or two matches are a first look, not a conclusion.

How the numbers are measured is explained in [how-it-works.md](how-it-works.md). "Without the ball" always means open play while the opponents have it. The points under [What is normal, and what is not](#what-is-normal-and-what-is-not) that do not mention open play are older and mix all moments, stoppages too.

- [Who stands where](#who-stands-where): a change of tactics without a substitution, and what a substitution really changes
- [With and without the ball](#with-and-without-the-ball): one team, two shapes
- [When the ball changes hands](#when-the-ball-changes-hands): closing takes five seconds, opening ten
- [Pressure and passing](#pressure-and-passing): who closes down, and what a pass count hides
- [What is normal, and what is not](#what-is-normal-and-what-is-not): the ups and downs that mean nothing
- [The goalkeeper](#the-goalkeeper)
- [About the data](#about-the-data): two things in it that nobody measured

## Who stands where

![One average per name, and the ten places of the away team before and after the change](images/day20_names_or_places.png)
*The away team without the ball. Top left: one average per name for the first half; players 17 and 18 hardly ever stand there. The other three: its ten places until 40:03, from there to half-time, and after it. Yellow = stands on another place than until 40:03.*

- **A team can change without a substitution.** At 40:03 of the first half the ball goes out. While the goalkeeper waits with the goal kick, away player 17 runs from the left side of the defence to the right, and after the next stoppage player 18 moves from there to the left midfield. Until half-time it looks like four players at the back instead of three, and the ten places are 4.9 m from where they were, on average. After half-time the old places are back (2.8 m away), but four of them have a new owner. The first away substitution only comes at 23:33 of the second half. An average per name hides all of it: in the first half player 18 is within 5 m of his average for only 7% of the time, a central defender for more than half of it. The change also stands out without knowing where to look. Of 182 comparisons of ten minutes with the next ten (two matches, all four teams, with and without the ball), the places move most right here. It comes at the end of the most one-sided minutes of the match (41 to 2 passes, see [Pressure and passing](#pressure-and-passing)), but that does not prove that this is the reason.
- **The places stay, the names move.** From the first to the second half the ten places of a team move by 1.2 to 4.0 m on average, and its players by 3.2 to 8.8 m (four teams, with and without the ball). A map also moves when nothing happens. From ten minutes to the next ten, the places are typically about 2 m apart without the ball and 2.7 m with it, and one place alone can move by up to 7 m. A picture of before and after only means something when its arrows are longer than that, or when many of them move at once.

![Every substitution of the match on the pitch](images/day19_substitutions.png)
*Every substitution of the match: the ten places of the team without the ball afterwards. Yellow = the substitute, dashed = the place of the player he replaces, arrow = a teammate who now stands on another place. Top: home, where teammates move over. Bottom: away, where the substitute takes the place.*

- **A substitution changes more than one name.** At 31:08 of the first half the right back (home player 1) goes off, but the substitute does not play there. He takes the place of player 7 in midfield, and player 7 moves to right back, both to within 1 m. The same happens at all six home substitutions of the two sample matches: the substitute plays 19 to 36 m from the place of the player he replaces, and teammates move over. The four away substitutes all take over exactly the old place (2 to 5 m from it). Either way the ten places themselves hardly change: they move by 1.2 to 3.7 m on average, about as much as without a substitution. So before and after a substitution have to be compared place by place, not name by name.
- **Two long stoppages, two hurt players.** After the foul on home player 1 at 25:39 of the first half the game is stopped for 2:41. When it goes on, he stands at the touchline until he is replaced at 31:08, and player 7 takes over his place at once. After the second long stoppage (28:01 of the second half) it is home player 10 for half a minute; he is replaced five minutes later. The event data does not mention an injury. Nobody measured the two at the touchline, either: see [About the data](#about-the-data).

## With and without the ball

![The whole match: which moments count, the width of the home team with and without the ball, and the pressure on the ball](images/day17_phases.png)
*Top: open play (white = stopped). Middle: the width of the home team in the last 5 minutes, with the ball, without it, and as one average over all moments. Bottom: how far the nearest player of each team is from the ball while the opponents have it, last 5 minutes. A gap in a line means less than 30 s of that phase in the last 5 minutes: no answer.*

- **One team, two shapes.** With the ball both teams are about 11 m wider than without it (home 47.4 and 36.6 m, away 49.5 and 38.5 m), cover over 40% more area, and their back line stands 7 to 8 m higher. Both halves show the same, and so does the second sample match. The average width over all moments, about 41 m, belongs to neither shape.
- **Most of the half-time change was dead time.** Over all moments, the home back line stands 42.3 m from its goal line in the first half and 36.4 m in the second, and the away line moves the other way, 34.6 → 40.8 m. In open play it is 37.0 → 34.8 m and 38.9 → 41.2 m, little more than a third of that; the rest is where the players stand while the game is stopped. Measured from the opponents' centre, no line moved by much more than 1 m, with or without the ball: the play moved a little towards the home goal, and the lines moved with it.
- **Alone, the two shapes are calmer.** A 5-minute average only means something when it moves more than it does in normal play. For the width that is 8.4 m (home) and 8.8 m (away) over all moments, but 4.7 and 5.0 m without the ball, although that phase has only a quarter of the data. Where the back line stands on the pitch does not become calmer (15 to 19 m): it follows the ball in both phases.
- **With the ball a team grows at its sides.** When a team wins the ball, its central players stand 4 to 9 m further up the pitch, and its wide players 11 to 19 m further up and 4 to 6 m further out. In the last third the ball goes out there, too: it is on a wing for 48% (home) and 55% (away) of the time, and in the second sample match for 60% and 57%. The wings are 41% of the width, and in the middle third they get 41 to 46% of the time.

## When the ball changes hands

![All turnovers laid on top of each other](images/day18_seconds_after.png)
*All 130 turnovers in open play, lined up on the moment in which the ball changes hands. Top: how the width and the back line change from there; solid = the team that wins the ball, dashed = the team that loses it. Bottom: what becomes of the lost balls.*

- **Closing takes five seconds, opening ten.** A team that loses the ball gets 5 to 6 m narrower within about 5 s and then stays like that. A team that wins it needs about 10 s to open up, by 11 to 14 m. Both teams do the same, and so do the two teams of the second sample match (6 to 7 m in 5 s, 13 to 14 m in 10 s). The back line goes on in its old direction for about 2 s before it turns.
- **One lost ball in five comes straight back.** Within 5 s the home team wins back 18 of its 70 lost balls and the away team 10 of 60 (second match: 12 of 57 and 12 of 60). Such differences can be luck. A team loses only about 30 balls per half, so this number can describe a match, but it cannot show a change during one.
- **Two traps on the way.** At first 37 balls seemed to come back within 5 s, not 28. Some of them were ordinary passes that flew past an opponent: for a moment he was the nearest player, so the ball looked lost and won back at once. That is why the possession rule now asks for a touch. And after 5 s the home back line seemed to have dropped by 6 m. But by then 31 of the 70 balls are over, and these were lost higher up the pitch than the rest; compared ball by ball, the line has dropped by 2 m.

## Pressure and passing

![What happens around the game, and the pressure of both teams on the ball](images/day19_context.png)
*Top: who is ahead, and what happens to each team. Below: how far the nearest player is from the ball while the opponents have it, for the away team and the home team; thick = the average until and after the 3–1, dashed = the slow drift that fits just as well.*

- **The away team closes down less after the 3–1. At once, or little by little?** While the home team has the ball in open play, the nearest away player is on average 5.0 m away from it in the first half and 5.3 m in the second half up to the 3–1 at 18:30. After that goal it is 6.6 m; the home team stays the same (6.1, 5.9 and 5.8 m). The event data, which this number does not use, says so too: the home team plays 5.6 passes per away defensive action in the first half and 10.0 in the second. Before the goals were next to it, this looked like a slow drift, because the three parts of the second half give 5.3, 5.9 and 6.9 m (up to 15:00, up to 30:00, the rest). Now both stories fit equally well. One match cannot tell them apart, nor whether the goal is the reason: two substitutions follow five minutes later, and legs get tired.
- **The same passing, two different games.** In the five minutes before 40:00 in the first half, the home team completed 41 passes and the away team 2. The positions show the same moment without knowing about passes: as a 5-minute average, the home back line is at its highest of the whole match at 39:32. In the second half, 3–1 up, the home team passes just as much (55–8 in the five minutes before 34:47), but its back line stays at 41 m instead of 57 m, and 13% of these passes start in the last third of the pitch instead of 41%. The first spell looks like pressure, the second like keeping the ball. Events or positions alone would not tell them apart.

![Completed passes and back line height as 5-minute averages](images/day15_passes_and_line.png)
*Average of the last 5 minutes. Top: completed passes per minute, from the event data. Bottom: back line height, from the positions. The marked moments are the most one-sided five minutes of passing in each half.*

- **Home pass accuracy goes up from 74% to 84%** from the first half to the second. The away team's 76% → 78% is too small to mean anything with about 220 passes per half.

## What is normal, and what is not

![Home back line as 1-, 3- and 5-minute averages](images/day13_windows.png)
*Home back line, average of the last 1, 3 and 5 minutes, same scale in both rows. Top: distance from its own goal line. Bottom: distance to the opponents' centre; the two dips at about 2 and 13 minutes are goal celebrations.*

- **Normal play moves a lot.** Even as a 5-minute average, the home back line's distance from its own goal line changes by up to 15.4 m from one window to the next (95% of the time; away 15.1 m). Measured from the opponents' centre, the same line stays within 3.4 m, for both teams. This is not measurement jitter, which is only 1–2 mm from frame to frame; it is the game going up and down the pitch. A change only counts when it is larger than these normal ups and downs, or lasts long enough.
- **All teams stray by the same amount.** Every team has a normal of its own. But how far its averages in open play move around it although nothing changes is nearly the same for all four teams of the two sample matches: a single half is off by about 15%. With one minute of play behind it, the average width of a team is usually 3.8 m from its normal with the ball and 2.0 m without it, and its back line 6.3 and 5.5 m. With four minutes it is half of that. So the system does not have to find this out in every match again ([how it does that](how-it-works.md#what-is-normal-and-how-far-is-far)).
- **All metrics can be normal while the team is not.** In minutes 40 to 45 of the first half, right after the change at 40:03 (see [Who stands where](#who-stands-where)), all 13 metrics of the away team without the ball are within their normal range. Its ten places are not normal at all: they are 5.6 m from where they were in the first 15 minutes, on average, against 3.0 to 4.3 m in the five-minute averages before. With the ball it is 6.5 m against 1.9 to 3.1 m. That is why the places are a part of the normal, too.

![The normal places of both teams without the ball, and where they are later](images/day22_normal_places.png)
*Without the ball. Number = a normal place, learned from the first 15 minutes of the half, with the player who stands there; in the second half the first one is remembered. Dots = the same place in the later 5-minute averages. The circles hold 95% of the dots of both sample matches. Yellow = outside, with the minute in which the average begins.*

- **Without possession phases, block height mostly shows where the ball is.** The block heights of the two teams, each in its own view, mirror each other (correlation −0.98 over the whole match). Compactness is more team-specific: for hull area the correlation between the teams is only 0.20. This is why each team is now compared with itself, with and without the ball.
- **A higher back line opens up the team**: the higher the back line, the larger the gap between it and the midfield (correlation 0.43 home, 0.37 away). The lines are closer together when the back line drops.
- **Most extreme values are dead balls.** Of 24 extreme values looked up in the event data (the smallest and largest value of six metrics, for both teams), 20 fall on corners, free kicks, goal kicks, goal celebrations or the end of a half. After each of the four goals, the gap between the scoring team's goalkeeper and its last defender jumps to 41–54 m (1-minute average; half averages 22–25 m): the outfield players celebrate far up the pitch while the goalkeeper stays near his goal. Stoppages and set pieces are now left out before anything is averaged.

![Goalkeeper and last defender over the whole match](images/day12_goalkeeper.png)
*Goalkeeper, last defender and the gap between them over the whole match, 1-minute moving averages (home red, away blue). The tall peaks in the bottom row come right after the four goals (first half 1:31; second half 10:48, an own goal that counts for the away team, 12:29 and 18:30 on the chart's clock) and at the end of the match.*

- **One whistle can spoil an average.** After a foul at 25:39 the ball stays in the data for 160 s although the game is stopped. In the first version of the possession rule, away players who only stood near it had the ball, and the 5-minute average said that the home team was up to 57 m wide without the ball. In open play it stays between 34 and 42 m.
- **So can one goalkeeper.** The metrics used to be told the name of each goalkeeper. If the home goalkeeper had been replaced after 20 minutes of the second half, the new one would have counted as an outfield player: from one moment to the next the team would have looked 20 m longer and its back line 6 to 8 m deeper, a perfect false alarm. Now the goalkeepers are found by where they stand, and a new one changes no number.

## The goalkeeper

![Goalkeeper to last defender gap](images/day6_gk_gap_p1.png)

- **A rise in depth can be a defensive moment.** In the first minute the gap between the home goalkeeper and his last defender is 24.4 m on average. At 39 s it is smallest, 14.1 m: an away player has the ball in the home half, the back four has dropped to about 20 m from its goal line and the goalkeeper to the six-yard box. The home team's depth rises at that moment, but the team is defending.
- **The goalkeeper moves with his back line**: correlation 0.66 in the first minute and 0.92 up to 90 s; at 66 s he is 23 m from his goal line, outside the penalty area. Over the whole match, per half: home 0.83 and 0.67, away 0.89 and 0.80.

![Movement trails of both teams in the first minute](images/day6_trails_p1.png)
*The first minute: movement trails of both teams (home red, away blue) and the ball. Right panel, 45–60 s: the home team wins the ball in its own half at 45 s and is in the away penalty area ten seconds later; all 20 outfield players move 30–75 m towards the away goal in 15 seconds. The attack ends in a corner, and from that corner the home team scores with a header at 1:31 (checked in the event data).*

## About the data

- **The ball in this data is drawn, not tracked.** Between two events it runs along a perfectly straight line at constant speed (526 completed passes of at least 1 s, median distance from that line: 0.00 m), so its path must have been filled in between the events, not measured. That makes it easy to follow, and a camera will do worse. With the ball moved by 1 m on average the possession rule is still right 93% of the time, and with the ball hidden 20% of the time 95%. The touch in the rule needs a well-measured ball: when it is 0.5 m off, asking for a touch no longer makes a difference. The ball also disappears during 85% of the stopped time, which makes stoppages easy to find; a camera will keep seeing it.
- **Two players were filled in, too.** Home players 1 and 10 are hurt and stand at the touchline while the game goes on. Their positions slide along a straight line at constant speed, so nobody measured them. In these moments the team has nine outfield players, but the metrics still count ten, which makes it look 54 m wide with the ball instead of 46 m. It is only 3% of its open play, but the confidence rule (see the [design rules](../README.md#design-rules)) will have to catch it.
