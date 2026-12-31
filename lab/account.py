"""The money of a test: what an account holds, pays and is worth, day by day. It knows nothing about
models. A value below zero is a short position; see lab/engine.py for why there are none now."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Prices
from .plug import Floats

_GONE = 28  # days without a price after which a coin counts as worth nothing
_DUST = 1e-9  # of the account: less is only rounding
_MARGIN = 0.10  # when the account is worth less than this part of its positions, all are closed


@dataclass(frozen=True)
class Rules:
    train_days: int = 730
    retrain_days: int = 91
    cost: float = 0.002  # of every trade
    push: float = 0.0  # added for an order as large as a normal day of trading; less if smaller
    account: float = 1000.0  # dollars at the start: a larger account pays more in small coins
    # SHORTS: borrow: float = 0.0  # of a short position, or of borrowed dollars, for each day


@dataclass(frozen=True)
class Trade:
    row: int  # of the equity
    name: str
    units: float  # coins for an account of one dollar; below zero is sold
    price: float
    amount: float  # in starting accounts; below zero is sold
    cost: float  # in starting accounts


@dataclass(frozen=True)
class Diary:
    """What happened on each day of the equity, to check it and to explain it."""

    names: tuple[str, ...]
    gains: Floats  # days x names, since the day before, in starting accounts, before costs
    costs: Floats  # since the day before, in starting accounts
    shares: Floats  # days x names, of the account after the trades of the day; short is below zero
    trades: tuple[Trade, ...]


@dataclass(frozen=True)
class Run:
    equity: Floats  # one value a day; 1 at the start
    trades: int
    fees: float  # in starting accounts
    lost: tuple[str, ...]  # held when their prices ended, so counted as worth nothing
    refused: int  # orders without a price that day
    diary: Diary
    unsure: tuple[str, ...] = ()  # held without a price at the end; counted at the last one
    worst: float = 0.0  # the largest fall seen within the days, where that is known
    reduced: int = 0  # orders larger than a normal day of trading, so filled in part
    forced: int = 0  # days on which everything had to be closed, because too little was left

    @property
    def returns(self) -> Floats:
        before, after = self.equity[:-1], self.equity[1:]
        same = np.ones(len(before))  # once everything is lost, nothing changes any more
        return np.asarray(np.divide(after, before, same, where=before > 0) - 1, dtype=np.float64)


@dataclass(frozen=True)
class Tested:
    normal: Run
    double_cost: Run
    day_late: Run


class Account:
    """A value below zero is a short position: coins that were borrowed and sold. What the sale
    brought in is in the cash, but it cannot be spent."""

    def __init__(self, prices: Prices, cost: float, push: float, borrow: float = 0.0) -> None:
        self._names, self._cost, self._push = prices.names, cost, push
        self._borrow, self._forced = borrow, 0
        # The last row with a price, for a coin that then became another coin.
        self._ends = {
            n: int(np.flatnonzero(np.isfinite(prices.ours[:, n]))[-1])
            for n, name in enumerate(prices.names)
            if name in prices.renamed and np.isfinite(prices.ours[:, n]).any()
        }
        self._missing = np.zeros(len(prices.names), dtype=np.int64)
        self._value = np.zeros(len(prices.names))
        self._mark = np.ones(len(prices.names))
        self._cash, self._trades, self._fees, self._refused = 1.0, 0, 0.0, 0
        self._reduced = 0
        # The share that an order was going to, if it was too large for one day; otherwise NaN.
        self._unfinished = np.full(len(prices.names), np.nan)
        self._equity: list[float] = []
        self._lost: list[str] = []
        self._gains: list[Floats] = []
        self._costs: list[float] = []
        self._shares: list[Floats] = []
        self._log: list[Trade] = []
        self._paid = 0.0  # since the last day

    def new_day(self, close: Floats, row: int) -> None:
        """On the day itself nobody knows whether a missing price comes back. So a coin keeps its
        last price until it is missing for too long."""
        here, before = np.isfinite(close), self._value.copy()
        self._missing = np.where(here, 0, self._missing + 1)
        gone = self._missing >= _GONE
        self._value[here] *= close[here] / self._mark[here]
        self._mark[here] = close[here]
        for n in np.flatnonzero((self._value > 0) & gone):
            self._lost.append(self._names[n])
            self._value[n] = 0.0
        self._gains.append(self._value - before)
        for old, end in self._ends.items():
            if row > end and self._value[old] != 0:
                self._exchange(old)
        for n in np.flatnonzero((self._value < 0) & gone):  # nobody knows that it fell to nothing
            self._exchange(int(n))
        owed = float(-self._value[self._value < 0].sum()) + max(-self._cash, 0.0)
        if owed > 0:
            self._cash -= owed * self._borrow
            self._fees += owed * self._borrow
            self._paid += owed * self._borrow
        if self._cash + float(self._value.sum()) <= 0 and self._value.any():
            self._ruined()
        self._equity.append(self._cash + float(self._value.sum()))
        self._costs.append(self._paid)
        self._paid = 0.0

    def _ruined(self) -> None:
        """Shorts can lose more than there is. The exchange closes everything and bears the rest."""
        beyond, today = self._cash + float(self._value.sum()), self._gains[-1]
        losers = np.minimum(today, 0.0)
        if losers.any():
            today -= beyond * losers / losers.sum()
        self._cash, self._forced = 0.0, self._forced + 1
        self._value[:] = 0.0

    def must_close(self) -> bool:
        """Never without shorts: then the positions are not worth more than the account."""
        worth = self._cash + float(self._value.sum())
        found = worth < _MARGIN * float(np.abs(self._value).sum())
        self._forced += found
        return found

    def _exchange(self, n: int) -> None:
        """The coin has a new name: closed at its last price, for the usual cost."""
        amount, price = float(self._value[n]), float(self._mark[n])
        cost = abs(amount) * self._cost
        self._cash += amount - cost
        self._value[n] = 0.0
        self._trades += 1
        self._fees += cost
        self._paid += cost
        row = len(self._equity)
        self._log.append(Trade(row, self._names[n], -amount / price, price, -amount, cost))

    def end_day(self) -> None:
        total = self._cash + float(self._value.sum())
        self._shares.append(self._value / total if total > 0 else self._value * 0)

    def worth(self) -> float:
        return self._cash + float(self._value.sum())

    def held(self) -> dict[str, float]:
        total = self._cash + float(self._value.sum())
        return {self._names[n]: float(self._value[n] / total) for n in np.flatnonzero(self._value)}

    def _costs_of(self, amounts: Floats, usual: Floats, worse: Floats) -> Floats:
        """The part of each order that is lost. A large order in a small coin moves its price."""
        size = np.divide(amounts, usual, np.zeros(len(usual)), where=usual > 0)
        return np.asarray(self._cost + self._push * np.sqrt(size) + worse)

    def trade(
        self, wanted: Floats, close: Floats, usual: Floats, worse: tuple[Floats, Floats]
    ) -> None:
        """Closes first, then opens with what is left. An unpriced coin cannot be traded, and
        no order is larger than what is traded on a normal day (usual, in starting accounts). The
        rest of it follows on the next days, for as long as the model leaves the coin as it is.
        worse: what a purchase and a sale lose, because the real price was another one."""
        dearer, cheaper = worse
        total, here = self._equity[-1], np.isfinite(close)
        if total <= 0:
            return
        wanted = np.where(np.isnan(wanted), self._unfinished, wanted)
        change = np.where(np.isfinite(wanted) & here, wanted * total - self._value, 0.0)
        leaves = (wanted == 0) & here
        change[(np.abs(change) < _DUST * total) & ~leaves] = 0.0
        change[leaves] = -self._value[leaves]
        self._refused += int(np.count_nonzero((np.nan_to_num(wanted) != 0) & ~here))
        cut = np.abs(change) > usual
        self._reduced += int(np.count_nonzero(cut))
        waits = ~here & np.isfinite(self._unfinished)
        self._unfinished = np.where(cut | waits, wanted, np.nan)
        change = np.clip(change, -usual, usual)

        def rate(order: Floats) -> Floats:
            """A sale cannot cost more than it brings in."""
            sold = np.minimum(self._costs_of(np.abs(order), usual, cheaper), 1.0)
            return np.where(order < 0, sold, self._costs_of(np.abs(order), usual, dearer))

        against = self._value * change < 0
        closed = np.where(
            against, np.copysign(np.minimum(np.abs(change), np.abs(self._value)), change), 0.0
        )
        opened = change - closed
        paid = np.abs(closed) * rate(change)
        self._cash -= float((closed + paid).sum())
        self._value += closed
        # Each dollar of a short holds back two: the one that the sale brought in, and one of our
        # own. So all positions together are never opened beyond the account itself.
        room = max(self._cash - 2 * float(-self._value[self._value < 0].sum()), 0.0)
        needed = float((np.abs(opened) * (1 + rate(change))).sum())
        if needed > room:
            opened *= room / needed
            opened[np.abs(opened) < _DUST * total] = 0.0
        fees = np.abs(opened) * rate(closed + opened)
        self._cash -= float((opened + fees).sum())
        if -_DUST * total < self._cash < 0:  # only rounding
            self._cash = 0.0
        self._value += opened
        paid += fees
        moved = closed + opened
        self._trades += int(np.count_nonzero(moved))
        self._fees += float(paid.sum())
        self._paid += float(paid.sum())
        for n in np.flatnonzero(moved):
            amount, price = float(moved[n]), float(close[n])
            row = len(self._equity) - 1
            self._log.append(
                Trade(row, self._names[n], amount / price, price, amount, float(paid[n]))
            )

    def run(self) -> Run:
        diary = Diary(
            self._names,
            np.array(self._gains),
            np.array(self._costs),
            np.array(self._shares),
            tuple(self._log),
        )
        equity, lost = np.array(self._equity), tuple(self._lost)
        unsure = tuple(
            self._names[n] for n in np.flatnonzero((self._value != 0) & (self._missing > 0))
        )
        return Run(
            equity,
            self._trades,
            self._fees,
            lost,
            self._refused,
            diary,
            unsure,
            reduced=self._reduced,
            forced=self._forced,
        )
