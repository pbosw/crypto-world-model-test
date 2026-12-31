"""Does a model see the future? Two worlds are equal up to a day, and differ in everything after it.
What differs before that day, saw the future.

1. What each training is given. The engine gives a training a copy that ends on its day.
2. What the trained models of the test decide, up to many random days.
3. A few short trainings, done again: for a model that finds later prices in another way.

It cannot find a model that reads the price files by itself: those are the same in both worlds."""

from __future__ import annotations

import pickle
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from dataclasses import dataclass, field, replace

import numpy as np

from .account import Rules, Tested
from .data import Prices, first_days
from .engine import replay
from .plug import Model
from .view import Lesson, Teach, Trained, hidden_coins, lessons_of

_CUTS = 3  # for each training
_SHORT = 2  # trainings that are done again


def other_future(prices: Prices, row: int) -> Prices:
    """The same up to and with this row. After it come other prices, trading, gaps and ends. A name
    no longer tells that its coin ends."""
    rng = np.random.default_rng(row)
    close, usd = prices.close.copy(), prices.usd.copy()
    ohl = None if prices.ohl is None else prices.ohl.copy()
    fill = None if prices.fill is None else prices.fill.copy()
    traded = None if prices.traded is None else prices.traded.copy()
    size = close[row + 1 :].shape
    absent = (rng.random(size) < 0.05) | (rng.random(size[1]) < 0.1)
    for n, name in enumerate(prices.names):
        if name not in prices.renamed or np.isfinite(prices.ours[row, n]):
            continue
        # The engine knows whether it had ended already, or only had no price that day.
        if np.isfinite(prices.ours[row + 1 :, n]).any():
            absent[:1, n] = False
        else:
            absent[:, n] = True
    start = np.where(np.isfinite(close[row]), close[row], 1.0)
    later = np.where(absent, np.nan, start * np.exp(rng.normal(0, 0.7, size)))
    close[row + 1 :] = later
    usd[row + 1 :] = np.where(absent, np.nan, np.exp(rng.uniform(5, 21, size)))
    if ohl is not None:
        ohl[row + 1 :] = later[..., None] * np.exp(rng.normal(0, 0.5, (*size, 3)))
    if fill is not None and traded is not None:
        fill[row + 1 :] = later * np.exp(rng.normal(0, 0.05, size))
        traded[row + 1 :] = np.where(absent, np.nan, np.exp(rng.uniform(5, 18, size)))
        # Coins that nobody could trade yet: a model may not see their history either.
        hidden = np.flatnonzero(hidden_coins(prices, row))
        change = np.exp(rng.normal(0, 0.7, (row + 1, len(hidden))))
        close[: row + 1, hidden] *= change
        usd[: row + 1, hidden] *= change
        if ohl is not None:
            ohl[: row + 1, hidden] *= change[..., None]
    names = tuple(
        f"{name.partition(' until ')[0]} ({n})" if " until " in name else name
        for n, name in enumerate(prices.names)
    )
    renamed = frozenset(b for a, b in zip(prices.names, names, strict=True) if a in prices.renamed)
    return replace(
        prices,
        close=close,
        usd=usd,
        ohl=ohl,
        fill=fill,
        traded=traded,
        names=names,
        renamed=renamed,
    )


@dataclass
class Keeper:
    """Keeps a copy of each trained model of a test, from before its first decision."""

    new_model: Callable[[], Model]
    teach: Teach | None
    models: dict[int, bytes] = field(default_factory=dict)  # by the number of days it was given

    def __call__(self, lesson: Lesson) -> Trained:
        return _Kept(self, lesson, self.teach(lesson) if self.teach else None)


@dataclass(frozen=True)
class _Kept:
    keeper: Keeper
    lesson: Lesson
    later: Trained | None

    def result(self) -> Model:
        if self.later is None:
            model = self.keeper.new_model()
            model.train(self.lesson.past())
        else:
            model = self.later.result()
        self.keeper.models[len(self.lesson.close)] = pickle.dumps(model)
        return model


def _ready(model: bytes) -> Teach:
    def teach(_: Lesson) -> Future[Model]:
        done: Future[Model] = Future()
        done.set_result(pickle.loads(model))  # new each time: it may remember its forecasts
        return done

    return teach


def _given(training: Trained) -> Teach:
    def teach(_: Lesson) -> Trained:
        return training

    return teach


def _same_lesson(one: Lesson, other: Lesson) -> bool:
    places = [[(x.names.index(c), usd) for c, usd in x.usual.items()] for x in (one, other)]
    pairs = [(one.close, other.close), (one.usd, other.usd)]
    pairs.append((one.here.astype(np.float64), other.here.astype(np.float64)))
    if one.ohl is not None and other.ohl is not None:
        pairs.append((one.ohl, other.ohl))
    same = all(np.array_equal(a, b, equal_nan=True) for a, b in pairs)
    return same and places[0] == places[1] and one.day == other.day


def _same_until(one: Tested, other: Tested, row: int) -> bool:
    """What all three accounts held and traded, up to and with this row of the test."""
    for name in vars(one):
        a, b = getattr(one, name).diary, getattr(other, name).diary
        if not np.array_equal(a.shares[: row + 1], b.shares[: row + 1]):
            return False
        trades = [
            [(t.row, d.names.index(t.name), t.amount) for t in d.trades if t.row <= row]
            for d in (a, b)
        ]
        if trades[0] != trades[1]:
            return False
    return True


def looks_ahead(
    prices: Prices,
    new_model: Callable[[], Model],
    rules: Rules,
    models: Mapping[int, bytes],
    short: Callable[[], Model] | None = None,
    teach: Teach | None = None,
) -> list[str]:
    """Where the future was seen; empty is good. models: of a Keeper. short: a new model with a
    short training, and teach trains that one."""
    rng, days = np.random.default_rng(1), len(prices.close)
    rows = [r for r in range(rules.train_days, days - 2, rules.retrain_days)]
    found = []

    def once(row: int) -> Rules:
        return replace(rules, train_days=row, retrain_days=days)

    def given(p: Prices, row: int) -> Lesson:
        return lessons_of(first_days(p, row + 2), once(row))[row]

    if not all(_same_lesson(given(prices, r), given(other_future(prices, r), r)) for r in rows):
        found.append("what a training is given")

    def decided(row: int) -> bool:
        """The same trained model in the real prices, and in worlds that differ after some day."""
        ready, end = _ready(models[row + 1]), min(row + rules.retrain_days, days - 2)
        cuts = sorted({row, *rng.integers(row, end, _CUTS - 1).tolist()})
        real = replay(prices, new_model, once(row), ready, stop=cuts[-1])
        return all(
            _same_until(
                real,
                replay(other_future(prices, cut), new_model, once(row), ready, stop=cut),
                cut - row,
            )
            for cut in cuts
        )

    if not all([decided(row) for row in rows]):
        found.append("what a trained model decides")

    short = short or new_model
    some = sorted(rng.choice(rows, min(_SHORT, len(rows)), replace=False).tolist())
    worlds = [(r, p) for r in some for p in (prices, other_future(prices, r))]
    # All of them start at once, if there is room.
    begun = [(row, p, Keeper(short, teach)(lessons_of(p, once(row))[row])) for row, p in worlds]
    ended = [replay(p, short, once(row), _given(training), stop=row) for row, p, training in begun]
    if not all(_same_until(ended[n], ended[n + 1], 0) for n in range(0, len(ended), 2)):
        found.append("what a short training decides")
    return found
