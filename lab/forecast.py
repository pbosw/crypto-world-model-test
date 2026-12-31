"""A shorter plug for models that learn to forecast. Write fit and predict; the rest is here."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from .plug import KEEP, Floats, Model, Past

type Flags = NDArray[np.bool_]
type Places = NDArray[np.intp]


class Forecast(Model):
    horizon = 7  # days ahead
    hold = 5  # coins at most, each with an equal share of the account
    # SHORTS: short = 0  # the same for coins that it sells short
    patience = 7  # days that a coin is kept while its features are unknown
    edge = 2.0  # trade when the expected move is above this many trading costs
    relative = False  # learn only how a coin does against the other coins of that day
    _level = 0.0  # what is added to a relative forecast: the average gain while learning

    def fit(self, x: Floats, y: Floats) -> None:
        """x: rows of features (lab/features.py), oldest first. y: the log return that followed."""
        raise NotImplementedError

    def predict(self, x: Floats) -> Floats:
        raise NotImplementedError

    def learn(self, past: Past, y: Floats, rows: Flags) -> None:
        """y and rows: days x coins. A model that needs whole days or histories replaces this."""
        self.fit(past.features()[: len(y)][rows], y[rows])

    def forecast(self, today: Past, coins: Places) -> Floats:
        """One number for each of these columns, all of which have features today."""
        return self.predict(today.features()[-1][coins])

    def train(self, past: Past) -> None:
        x, close = past.features()[: -self.horizon], np.log(past.close)
        y = close[self.horizon :] - close[: -self.horizon]
        rows = np.isfinite(x).all(axis=2) & np.isfinite(y)
        if not rows.any():
            raise ValueError("no coin has enough history to learn from")
        if self.relative:
            # Nobody can learn the direction of the whole market from so few years. Without it, the
            # forecast is still a full gain, so the rule for buying below means the same.
            self._level = float(y[rows].mean())
            known = np.where(rows, y, 0.0)
            y = y - known.sum(axis=1, keepdims=True) / np.maximum(rows.sum(axis=1), 1)[:, None]
        self.learn(past, y, rows)

    def decide(self, today: Past) -> Mapping[str, float]:
        x = today.features()[-1]
        rows = np.flatnonzero(np.isfinite(x).all(axis=1))
        if not rows.size:
            return dict.fromkeys(today.held, KEEP)  # nothing is known, so change nothing
        found = self._level + self.forecast(today, rows)
        gain = {today.names[n]: float(g) for n, g in zip(rows, found, strict=True)}
        recent = np.isfinite(today.features()[-self.patience :]).all(axis=2).any(axis=0)
        # One absent price says nothing about a coin. Without features for longer it is sold.
        unknown = {n for n, known in zip(today.names, recent, strict=True) if known} - gain.keys()
        size, wanted = (
            1 / self.hold,
            dict[str, float](),
        )  # SHORTS: 1 / max(self.hold + self.short, 1)
        for way, places in ((1, self.hold),):  # SHORTS: add (-1, self.short)
            move = {coin: way * g for coin, g in gain.items()}
            side = {
                coin: way * size if abs(share) > 2 * size else KEEP  # one coin must not be all
                for coin, share in today.held.items()
                if way * share > 0 and (move.get(coin, -1.0) > 0 or coin in unknown)
            }
            for coin in sorted(today.coins, key=lambda c: -move.get(c, -1.0)):
                if len(side) >= places or move.get(coin, -1.0) <= self.edge * today.cost:
                    break
                side.setdefault(coin, way * size)
            wanted |= side
        return wanted
