"""What a model may see on a day, and what it may answer. No later day ever reaches it: a training
gets a Lesson, which ends on its day, and a decision gets a Window, which fills up day by day."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import date
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from .account import Rules
from .data import Prices
from .features import FeatureTable
from .plug import Floats, Model, Past

_MONTH = 28  # days that show how much is traded on a normal day
_SILENT = 7  # days without a price at the exchange that the models see: then we sell
_BACK = 60  # days of features that are made again for a coin that is new where we trade


def without_mistakes(prices: Prices) -> Prices:
    """A price of zero or less is a mistake in the data, so it is unknown."""
    prices = replace(prices, close=np.where(prices.close > 0, prices.close, np.nan))
    if prices.fill is not None:
        prices = replace(prices, fill=np.where(prices.fill > 0, prices.fill, np.nan))
    return prices


def usual_dollars(prices: Prices, row: int) -> Floats:
    """The dollars traded on a normal day: the median of 28 days, or of fewer for a new coin. A day
    without a trade counts as zero."""
    days = slice(max(row + 1 - _MONTH, 0), row + 1)
    began = np.logical_or.accumulate(np.isfinite(prices.ours[days]), axis=0)
    dollars = np.where(began, np.nan_to_num(prices.dollars[days]), np.nan)
    found = np.zeros(len(prices.names))
    known = began[-1]
    found[known] = np.nanmedian(dollars[:, known], axis=0)
    return found


def offered_coins(prices: Prices, row: int) -> dict[str, float]:
    """Every coin with a price that day, the most traded first, with its dollars on a normal day."""
    usual = usual_dollars(prices, row)
    order = np.argsort(-usual, kind="stable")
    here = np.isfinite(prices.ours[row]) & np.isfinite(prices.close[row])
    return {prices.names[n]: float(usual[n]) for n in order if here[n]}


def price_gaps(prices: Prices, row: int) -> tuple[Floats, Floats]:
    """What a purchase and a sale lose if our close was an old one. The model knows the price of the
    other exchange, so it could buy at an old price that nobody offers any more. So a purchase is
    at the higher of the two prices, and a sale at the lower."""
    ratio = np.nan_to_num(prices.close[row] / prices.ours[row], nan=1.0)
    return np.maximum(ratio - 1, 0.0), np.maximum(1 - ratio, 0.0)


def silent_coins(prices: Prices, row: int) -> NDArray[np.bool_]:
    """The coins that the other exchange stopped trading, while we still can. A model sees no price
    any more, so it would keep such a coin for ever. We sell it."""
    recent = np.isfinite(prices.close[max(row + 1 - _SILENT, 0) : row + 1]).any(axis=0)
    return np.asarray(~recent & np.isfinite(prices.ours[row]))


def hidden_coins(prices: Prices, row: int) -> NDArray[np.bool_]:
    """The coins that were never traded where we trade, up to this day. A model does not get their
    history, because nobody knew that they would come."""
    if prices.fill is None:
        return np.zeros(len(prices.names), dtype=np.bool_)
    return ~np.isfinite(prices.fill[: row + 1]).any(axis=0)


def checked_answer(wanted: Mapping[str, float], names: tuple[str, ...]) -> Floats:
    """The answer of a model as one number for each coin. A coin that is not named is sold."""
    found = np.zeros(len(names))
    for coin, share in wanted.items():
        if coin not in names:
            raise ValueError(f"the model wants {coin}, which has no prices")
        # SHORTS: if math.isinf(share):
        if share < 0 or math.isinf(share):
            raise ValueError(f"the model wants {share} of {coin}: shares are zero or more")
        found[names.index(coin)] = share
    whole = float(np.nansum(np.abs(found)))  # long and short together
    if whole > 1 + 1e-9:
        raise ValueError(f"the model wants {whole:.2f} of the account: 1 is everything")
    return found


def read_only(values: Floats) -> Floats:
    """A model may read these, and not change them."""
    found = values.view()
    found.flags.writeable = False
    return found


@dataclass(frozen=True)
class Lesson:
    """All that one training may know, to take it to another process. No later day is in here."""

    day: date
    names: tuple[str, ...]
    close: Floats
    usd: Floats
    ohl: Floats | None
    usual: Mapping[str, float]  # the coins that are offered, and the dollars of a normal day
    cost: float
    here: NDArray[np.bool_]  # days x coins: had a price that day where we trade

    @property
    def coins(self) -> tuple[str, ...]:
        return tuple(self.usual)

    def past(self) -> Past:
        table = FeatureTable(self.close, self.usd, self.names)
        close, usd = read_only(self.close), read_only(self.usd)
        ohl = None if self.ohl is None else read_only(self.ohl)
        usual = self.usual
        here = self.here.view()
        here.flags.writeable = False
        return Past(
            self.day, self.names, close, usd, tuple(usual), {}, self.cost, table, ohl, usual,
            here=here,
        )  # fmt: skip


class Trained(Protocol):
    """A training that may still be running, such as a Future."""

    def result(self) -> Model: ...


type Teach = Callable[[Lesson], Trained]


def lesson_of(prices: Prices, row: int, rules: Rules) -> Lesson:
    end, hidden = row + 1, hidden_coins(prices, row)
    parts = [None if x is None else x[:end] for x in (prices.close, prices.usd, prices.ohl)]
    if hidden.any():
        parts = [None if x is None else x.copy() for x in parts]
        for part in parts:
            if part is not None:
                part[:, hidden] = np.nan
    close, usd, ohl = parts
    assert close is not None and usd is not None
    offered = offered_coins(prices, row)
    here = np.isfinite(prices.ours[:end])
    return Lesson(prices.day(row), prices.names, close, usd, ohl, offered, rules.cost, here)


def lessons_of(prices: Prices, rules: Rules) -> dict[int, Lesson]:
    rows = range(rules.train_days, len(prices.close), rules.retrain_days)
    return {row: lesson_of(prices, row, rules) for row in rows}


class Window:
    """The prices up to today: all that a model gets when it decides. A day is filled in when it
    comes; until then it is NaN."""

    def __init__(self, prices: Prices, rules: Rules) -> None:
        self._prices, self._rules, self._row = prices, rules, rules.train_days - 1
        shape = prices.close.shape
        self._close, self._usd = np.full(shape, np.nan), np.full(shape, np.nan)
        self._ohl = None if prices.ohl is None else np.full((*shape, 3), np.nan)
        self._copies: list[tuple[Floats, Floats]] = [
            (self._close, prices.close),
            (self._usd, prices.usd),
        ]
        if self._ohl is not None and prices.ohl is not None:
            self._copies.append((self._ohl, prices.ohl))
        self._hidden = hidden_coins(prices, self._row)
        for shown, real in self._copies:
            shown[: rules.train_days, ~self._hidden] = real[: rules.train_days, ~self._hidden]
        self._here = np.isfinite(prices.ours)
        self._here.flags.writeable = False
        self._table = FeatureTable(self._close, self._usd, prices.names)
        self._offered: Mapping[str, float] = {}

    def open(self, row: int) -> None:
        """This day has ended, so from now on its prices are known."""
        still = hidden_coins(self._prices, row)
        new, self._hidden = self._hidden & ~still, still
        for shown, real in self._copies:
            shown[row, ~still] = real[row, ~still]
            if new.any():  # from now on its history is known too
                shown[:row, new] = real[:row, new]
        if new.any():
            self._table.again(row - _BACK)
        self._row, self._offered = row, offered_coins(self._prices, row)

    def past(self, held: Mapping[str, float], worth: float) -> Past:
        """held: the share of the account for each coin. worth: of the account, in dollars."""
        end, rules = self._row + 1, self._rules
        return Past(
            self._prices.day(self._row),
            self._prices.names,
            read_only(self._close[:end]),
            read_only(self._usd[:end]),
            tuple(self._offered),
            held,
            rules.cost,
            self._table,
            None if self._ohl is None else read_only(self._ohl[:end]),
            self._offered,
            rules.push,
            worth,
            self._here[:end],
        )
