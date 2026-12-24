"""Prometheus - the engine.

metrica_adapter  Metrica tracking files -> the common data format
metrica_events   Metrica event file -> the common event format
schema           the common data formats, their checks, and the direction of play
shape            team shape in every frame
goalkeeper       the goalkeeper and his last defender in every frame
team_metrics     every metric of a match, one table per team
time_windows     averages of the last 1, 3 and 5 minutes, and their normal ups and downs
event_metrics    passes, shots, goals and the score, and pressing (PPDA)
possession       which team has the ball in every frame
phases           open play, set pieces and stoppages; each team with and without the ball; balls won and lost
event_windows    the seconds around an event, for example after losing the ball
match_context    goals, cards, substitutions, long stoppages and half-time in one list; who is ahead in every frame
places           the ten average places of a team, and who stands on them
zones            thirds and lanes of the pitch: words and heat maps
pitch, display   drawing and small helpers for figures and printed reports
"""
