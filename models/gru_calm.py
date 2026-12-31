"""Calm GRU: the GRU of models/gru.py, but its Bitcoin half holds less while Bitcoin swings a lot.

That half holds Bitcoin while it is above its average of 50 days. Here it holds all of it only while
Bitcoin swings less than 50% a year, and half of it at 100%. The network is exactly that of gru, so
this is the same as gru:trend_calm=0.5.

It is what was left on 2026-12-29 of eight ideas to improve gru, chosen on trades from 2016 to 2023.
Learning from 60 coins, a second lesson (the order of the coins, or their swings), five more inputs,
leaving other coins while they lose to Bitcoin, holding only calm coins, holding less of everything
in wild times, and averaging networks with different lessons did not help: `lab tried gru`.
It mostly makes the falls smaller; in good years it earns less than gru."""

from lab.positions import Positions


class GruCalm(Positions):
    trend_calm = 0.5
