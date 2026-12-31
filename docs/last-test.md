# The last test

Written on 31 December 2026, before anybody has opened the two matches. When the test is over, a column with its results is added to the table below, whatever they are.

## Why

All limits of this system were chosen with seven matches. That it does well there proves little: whoever writes both the questions and the answers has an easy exam. So two matches of the same open data have been left out from the beginning, and no part of this project has looked at them:

- 1. FC Köln – Bayern München 1–2, 27 May 2023
- VfL Bochum – Bayer Leverkusen 3–0, 27 May 2023

They are another challenge, too. The five Bundesliga matches of before are home matches of one club in the second division. These are four new teams from the first one.

## The rules

1. **Nothing is changed any more.** From the last commit before the test on, everything in `src/` stays as it is. The test only uses commands that exist already, and the two matches are added to the list in `matches.py`.
2. **The matches are opened once.** No second try with other settings.
3. **Everything is published,** also what goes wrong.

## What counts as passed

A match has no answer sheet: nobody has written down what the coaches really changed. So the test does not ask whether the list of a match is right. It asks what can be known for sure: is it silent when nothing has changed, does it find what was put in, and does it say when it cannot see? All of these have to be true, for both matches together:

| question | how it is asked | passed with | the seven open matches |
|---|---|---|---|
| Is the match read correctly? | `checks/check_bundesliga.py`: frames, goals, players, goalkeepers, left and right, substitutions, red cards | everything right | everything right |
| Does it know who has the ball? | the same command: how often it agrees with DFL | 88% or more in each match | 91 to 94% |
| Is it silent when nothing has changed? | `checks/plot_list.py 200`: 400 lists of shuffled matches | something in at most 50 of them (1 of 8), with high confidence in at most 8 (1 of 50) | 1 of 20, and 1 of 350 |
| Does it find a large change? | `checks/plot_how_small.py 8`: a whole team drops back by 4 m, 16 times in the real matches | 14 of 16 | 56 of 56 |
| Does it find a slow one? | the same command: the back four, or the whole team, creeps back by 0.3 m per minute from the 60th minute on, 8 times | 7 of 8 | 28 of 28 |
| Does missing data invent changes? | `checks/plot_blind.py 8`: data is taken away in every way that a camera can fail. How many different changes come into the lists that are not there with everything in view? | at most 5 in both matches | 6 in seven matches |
| Does it know when it cannot see? | the same command: one team drops back by 5 m while data is missing. When the system says that it would see that, is it in the list? | 85% | 97% |

The marks are lower than what the open matches reach, because two matches are few, and four new teams may be wilder than the ten of before. They are not so low that luck is enough. With the limits of the first two matches alone, every second shuffled match of the Bundesliga had a change in it that never happened. That system would fail here.

## What does not count

- **What it finds in the two matches.** That is published next to what was written about them. But a change that no newspaper mentions may still be one, and nobody can prove it with this test.
- **How it looks.** A good story is no proof.

## If it fails

Then the release waits. The reason is looked for in the seven open matches, and the next test needs other matches that nobody has seen, from another open source. These two are used up after one look.
