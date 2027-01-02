"""Prometheus - the engine.

matches          the open matches by name, whoever has published them
metrica_adapter  Metrica tracking files -> the common data format
metrica_events   Metrica event file -> the common event format
dfl_adapter      Bundesliga files -> one small file per match -> the common data format
dfl_events       Bundesliga events -> the common event format, at the moment in which they really happen
schema           the common data formats, their checks, and the direction of play
confidence       positions that nobody measured; how sure an answer is, or no decision
shape            team shape in every frame
goalkeeper       who the goalkeepers are; the goalkeeper and his last defender in every frame
team_metrics     every metric of a match, one table per team
time_windows     averages of the last 1, 3 and 5 minutes, and their normal ups and downs
event_metrics    passes, shots, goals and the score, and pressing (PPDA)
possession       which team has the ball in every frame
phases           open play, set pieces and stoppages; each team with and without the ball; balls won and lost
event_windows    the seconds around an event, for example after losing the ball
match_context    goals, cards, substitutions, long stoppages and half-time in one list; who is ahead in every frame
places           the ten average places of a team, who stands on them, and who has changed places
zones            thirds and lanes of the pitch: words and heat maps
normal_profile   what is normal for a team in each half, and how far the last minutes may be from it
deviation        how far a team is from its normal at every moment, because of what, and how sure that is; how
                 long it stays away, and whether that is about where the game is or how the team plays
lasting          does it last, or is it only some minutes that mean nothing?
steps            when does a series change, and how sure is that moment?
changes          when does a team change, and what: the steps of its metrics, and players who go to another place
half_time        does a team stand in another way since half-time, and how soon is that known?
change_list      everything that changes in a match in one list: when, who, what, how sure, and since when it is known
sight            at which times would the list have a large change in it, and when could nobody see one?
record           the record of a match: every change as facts, and every fact with the chart that proves it. Its form, and
                 the check of it
evidence         makes this record from the tables of all the others
words            what a record says about a change, in words: exactly, and as people who love football say it
charts           the evidence in pictures: the four charts of a record, drawn from the record alone
page             the report: one page with the match as a pitch, every change in words, and the evidence
teller           the same changes told by a language model: what it gets, and how often it may try
checker          is a sentence of this model true? It compares every word and number with what was found
language_model   starts a language model on this computer, asks it and stops it again
shuffle          matches in which nothing changes, to count false alarms
camera           a match as a camera would see it, to find out how much has to be in view
pitch            the size of the pitch and its markings
display          a time, the number on a shirt, a place, a metric and the reason for a score as text
drawing          what the figures share. Only this one and charts need the drawing library
"""
from pathlib import Path

HERE, EXPECTED = Path(__file__).resolve().parent, Path("src/prometheus").resolve()
if EXPECTED.is_dir() and EXPECTED != HERE:  # there are two copies of the project, and everything else would be hard to understand
    raise ImportError(f"Python uses the engine of another folder: {HERE}\nThe one that belongs here is {EXPECTED}. "
                      "This command sets it right: python -m pip install --no-deps -e .")
