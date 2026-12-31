"""Which coins there are on a day, what they earned, and what trading them costs.

Tables come in two shapes. By place: (day, place, window), where a place holds another coin each
quarter. By coin: (coin, time), one line of time for each coin, over midnight. `by_coin` and
`by_place` turn one into the other. A gain is always the one of a coin minus that of Bitcoin."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from functools import cache
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.nn import functional as F

HERE = Path(__file__).parent
DATA = HERE.parent / "var" / "worldmodel"  # not in Git
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FIRST_DAY = date(2019, 1, 1)
DAYS = 1826  # until 2023-12-31. Later days are locked by the owner: lab/lock.py
KEPT = 1734  # the first day whose gains nothing reads, 2023-10-01: for one last test
PERPS_SINCE = 731  # 2021-01-01: before it most coins had no perp, so those days only teach
WINDOW = 900  # seconds between two decisions
ENTRY = 10  # seconds between a decision and its trade
WINDOWS = 95  # in a day: each day starts up to 15 minutes late, see late_start
TRADED = 44
PLACES = 100  # the coins that are traded, then more to learn from
FEES = (0, 1, 2, 5, 10)  # in 0.01%, for each side of a trade
_USUAL_SPREAD = 3e-4  # half of it, for a coin without order books


def day_number(day: str) -> int:
    return (date.fromisoformat(day) - FIRST_DAY).days


def late_start(number: int, day: date) -> int:
    """The second at which the first window of a day begins, 1 to 899. The paper cuts each day in
    more than one way, so that a network does not learn the clock; `number` says which cut."""
    seed = [number, int(day.strftime("%Y%m%d"))]
    return int(np.random.default_rng(seed).integers(1, WINDOW))


def quarter(day: date) -> str:
    return f"{day.year}-{(day.month - 1) // 3 * 3 + 1:02d}"


class Table:
    """The coin of each place on each day. '' is a place without a coin."""

    def __init__(self, names: NDArray[np.str_], traded: int = TRADED) -> None:
        self.days, self.places = names.shape
        self.traded = traded
        self.coins: list[str] = sorted(set(names.flatten().tolist()))
        self.number = {coin: n for n, coin in enumerate(self.coins)}
        self.names = names
        self.coin: NDArray[np.int64] = np.vectorize(self.number.__getitem__)(names)
        self.btc = self.number["BTC"]

    def coin_on_card(self, days: int) -> Tensor:
        return torch.from_numpy(self.coin[:days]).to(DEVICE)

    def by_coin(self, x: Tensor, fill: float = torch.nan) -> Tensor:
        """(day, place, window, ...) -> (coin, time, ...)"""
        days = len(x)
        shape = (len(self.coins), days, *x.shape[2:])
        found = torch.full(shape, fill, dtype=x.dtype, device=DEVICE)
        found[self.coin_on_card(days), torch.arange(days, device=DEVICE)[:, None]] = x.to(DEVICE)
        return found.flatten(1, 2)

    def by_place(self, x: Tensor) -> Tensor:
        """(coin, time) -> (day, place, window)"""
        days = x.shape[1] // WINDOWS
        rows = torch.arange(days, device=DEVICE)[:, None]
        return x.view(len(x), days, WINDOWS)[self.coin_on_card(days), rows]


def coin_lists() -> dict[str, dict[str, list[str]]]:
    """For each quarter the coins with the largest file of one-second candles in the month before,
    so as known at the time, without stable coins; also coins that crashed later. From 2021 on only
    coins with a perp at Binance. `traded`: at most 44. `learned`: the next 56."""
    lists: dict[str, dict[str, list[str]]] = json.loads((HERE / "coins.json").read_text())
    return lists


@cache
def table() -> Table:
    lists = coin_lists()

    def filled(coins: Sequence[str], places: int) -> list[str]:
        return [*coins, *[""] * places][:places]

    rows = {
        q: filled(coins, TRADED) + filled(lists["learned"].get(q, []), PLACES - TRADED)
        for q, coins in lists["traded"].items()
    }
    return Table(np.array([rows[quarter(FIRST_DAY + timedelta(n))] for n in range(DAYS)]))


def coin_months() -> list[tuple[str, str]]:
    """Every coin and month of the lists."""
    found = {
        (coin, f"{q[:4]}-{int(q[5:]) + n:02d}")
        for kind in coin_lists().values()
        for q, coins in kind.items()
        for coin in coins
        for n in range(3)
    }
    return sorted(found)


def last_known(x: Tensor, most: int = 2 * WINDOWS) -> Tensor:
    """The last known value along the last axis, if it is at most `most` places back."""
    here = torch.arange(x.shape[-1], device=x.device)
    at = torch.where(torch.isfinite(x), here, -1).cummax(-1).values
    found = x.gather(-1, at.clamp(min=0))
    return found.masked_fill((at < 0) | (here - at > most), torch.nan)


def funding(
    coins: Table, payments: Mapping[str, Sequence[tuple[float, float]]], cut: int, days: int
) -> tuple[Tensor, Tensor]:
    """What a long of 1 pays in each window (coin, time): the payments between its trade and the
    next one. And the days (coin, day) on which the perp of a coin paid at all."""
    paid = torch.zeros(len(coins.coins), days * WINDOWS, dtype=torch.float64)
    there = torch.zeros(len(coins.coins), days, dtype=torch.bool)
    begin = int(datetime(FIRST_DAY.year, FIRST_DAY.month, FIRST_DAY.day, tzinfo=UTC).timestamp())
    first = [late_start(cut + 1, FIRST_DAY + timedelta(n)) + ENTRY for n in range(days)]
    for coin, number in coins.number.items():
        for second, rate in payments.get(coin, ()):
            day, rest = divmod(int(second) - begin, 86400)
            if day >= days:
                break
            if day < 0:
                continue
            there[number, day] = True
            # before the first trade of a day it belongs to the last window of the day before
            window = max(-1, min((rest - first[day]) // WINDOW, WINDOWS - 1))
            if (at := WINDOWS * day + window) >= 0:
                paid[number, at] += rate
    there[:, :PERPS_SINCE] = True
    return paid.to(DEVICE), there.to(DEVICE)


class Market:
    """The coins on one line of time, for one cut of the days. All are (coin, time).

    gain: from this trade to the next, minus Bitcoin's; 0 over a gap of more than two days.
    swing: of the 15 minutes before. on: there is a price, and its perp pays funding.
    traded: it is one of the 44. paid: what a long pays as funding."""

    def __init__(
        self,
        coins: Table,
        price: Tensor,  # day x place x window: the log of the price that a trade really gets
        swing: Tensor,
        payments: Mapping[str, Sequence[tuple[float, float]]],
        spreads: Mapping[str, float],
        cut: int = 0,
    ) -> None:
        self.coins, days = coins, len(price)
        known = coins.by_coin(price)
        line = last_known(known)
        gain = (line[:, 1:] - line[:, :-1]).exp() - 1
        btc = coins.btc
        self.gain = F.pad((gain - gain[btc : btc + 1]).nan_to_num(0), (0, 1))
        self.swing = last_known(coins.by_coin(swing))
        self.on = torch.isfinite(known)
        self.on[btc] = False  # the hedge is not traded for itself
        traded = torch.zeros(len(coins.coins), days, dtype=torch.bool, device=DEVICE)
        rows = torch.arange(days, device=DEVICE)[:, None]
        traded[coins.coin_on_card(days)[:, : coins.traded], rows] = True
        self.traded = traded.repeat_interleave(WINDOWS, 1)
        if "" in coins.number:
            self.on[coins.number[""]] = self.traded[coins.number[""]] = False
        self.paid, there = funding(coins, payments, cut, days)
        self.on &= there.repeat_interleave(WINDOWS, 1)
        half = [spreads.get(coin, _USUAL_SPREAD) for coin in coins.coins]
        self.half_spread = torch.tensor(half, device=DEVICE).float().clamp(min=1e-6)
        self._total = F.pad((1 + self.gain).log().cumsum(-1), (1, 0))

    def ahead(self, windows: int) -> Tensor:
        """The gain of the coming windows together, as a log."""
        time = self.gain.shape[1]
        found = torch.full_like(self.gain, torch.nan)
        found[:, : time - windows] = self._total[:, windows:-1] - self._total[:, : time - windows]
        return found.masked_fill(~self.on, torch.nan)


def _bought_and_sold(held: Tensor) -> Tensor:
    """What changes in each window, in at the start and out in the last one."""
    change = F.pad(held, (1, 1)).diff(dim=-1).abs()
    change[..., -2] += change[..., -1]
    return change[..., :-1]


def earned(positions: Tensor, market: Market, first: int, end: int) -> dict[str, Tensor]:
    """What positions (coin, time) bring on each day from `first` until `end`. The hedge in Bitcoin
    pays its spread and the fee too, and both pay or get the funding. gross: before all costs.
    fee2: after spread, funding and a fee of 0.02% a side."""
    a, b, btc = first * WINDOWS, end * WINDOWS, market.coins.btc
    held = (positions * market.on * market.traded)[:, a:b].double()
    traded, hedged = _bought_and_sold(held), _bought_and_sold(held.sum(0))

    def daily(x: Tensor) -> Tensor:
        return x.view(-1, WINDOWS).sum(-1)

    gross = daily((held * market.gain[:, a:b]).sum(0))
    paid = held * (market.paid[:, a:b] - market.paid[btc, a:b])
    costs = daily(
        (traded * market.half_spread[:, None]).sum(0)
        + hedged * market.half_spread[btc]
        + paid.sum(0)
    )
    volume = daily(traded.sum(0) + hedged)
    found = {f"fee{fee}": gross - costs - fee * 1e-4 * volume for fee in FEES}
    return found | {"gross": gross, "volume": volume, "size": daily(held.abs().sum(0))}


def sharpe(daily: Tensor) -> float:
    return float(daily.mean() / daily.std() * 365**0.5)
