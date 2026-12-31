"""A GRU that learns how much of a coin to hold, instead of what its price will be.

It is taught on what is left after costs: the Sharpe ratio of the whole account (Lim, Zohren and
Roberts, 2019, arXiv 1904.04912), only buying. Several small networks learn apart, and their average
counts. They see the whole market through Bitcoin, and also learn from the days before Binance."""

from __future__ import annotations

import math
import os
import sys
import warnings
from collections.abc import Iterator, Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

from .data import read_prices
from .plug import KEEP, Floats, Model, Past

type Marks = NDArray[np.bool_]
OLDER = Path(__file__).resolve().parents[1] / "var" / "market" / "daily"
# Dollars, euros and gold under another name, and copies of Bitcoin and Ether.
EXCLUDED = {
    "PAXG", "USDC", "TUSD", "PAX", "BUSD", "USDT", "DAI", "UST", "USTC", "USDS", "FDUSD", "USDP",
    "GUSD", "EUR", "WBTC", "WETH", "USD1",
}  # fmt: skip
_WARM = 400  # days before the first one that counts, so that the averages have settled
_LOOK = 120  # days that the network reads before it answers
_YEAR = 365
_CHOOSE = 30  # days between two choices of the coins
_SAME = 0.05  # two exchanges with prices further apart than this are not the same market


def device() -> torch.device:
    """The graphics card if there is one: it learns many times faster than a processor, and gives
    the same answer each time. That answer differs a little from the one of a processor, so
    LAB_CPU=1 makes a result of a computer without a card again."""
    card = torch.cuda.is_available() and os.environ.get("LAB_CPU") != "1"
    return torch.device("cuda" if card else "cpu")


class _Once(dict[int, Floats]):
    """The lab copies a model for its three accounts. They see the same days, so they share this."""

    def __deepcopy__(self, _: object) -> _Once:
        return self


# ---- What the network sees ----


def _filled(x: Floats) -> Floats:
    rows = np.where(np.isfinite(x), np.arange(len(x))[:, None], 0)
    return np.asarray(np.take_along_axis(x, np.maximum.accumulate(rows, axis=0), axis=0))


def _windows(x: Floats, days: int, what: Any) -> Floats:
    """At the start, of the days there are."""
    found = np.empty_like(x)
    for row in range(min(days - 1, len(x))):
        found[row] = what(x[: row + 1], axis=0)
    if len(x) >= days:
        found[days - 1 :] = what(np.lib.stride_tricks.sliding_window_view(x, days, axis=0), axis=-1)
    return found


def _before(x: Floats, days: int) -> Floats:
    found = np.full_like(x, np.nan)
    found[days:] = x[:-days]
    return found


def _smooth(x: Floats, span: int) -> Floats:
    share, now = 2 / (span + 1), np.nan_to_num(x[0])
    found, started = np.zeros_like(x), np.isfinite(x[0])
    for row, new in enumerate(x):
        known = np.isfinite(new)
        value = np.nan_to_num(new)
        now = np.where(
            known & ~started, value, np.where(known, (1 - share) * now + share * value, now)
        )
        started |= known
        found[row] = now
    return found


def moves(close: Floats) -> Floats:
    price = _filled(close)
    found = np.zeros_like(price)
    with np.errstate(all="ignore"):
        found[1:] = np.nan_to_num(price[1:] / price[:-1] - 1)
    return np.clip(found, -1, 5)


def swings(close: Floats) -> Floats:
    """The volatility of each coin in a year. The newest days count most."""
    share, now, known = 2 / 61, np.full(close.shape[1], 0.05**2), np.isfinite(close)
    gain = np.minimum(moves(close), 1.0) ** 2
    found = np.empty_like(close)
    for row in range(len(close)):
        if row:
            now = np.where(known[row], (1 - share) * now + share * gain[row], now)
        found[row] = np.sqrt(now * _YEAR)
    return np.maximum(found, 0.1)


def inputs(close: Floats, usd: Floats, btc: int) -> NDArray[np.float32]:
    """days x coins x 17: ten numbers of the coin itself, and seven of Bitcoin for all of them."""
    price, day = _filled(close), swings(close) / math.sqrt(_YEAR)
    traded = np.nan_to_num(usd)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        size = np.log(np.where(price > 0, price, np.nan))
        own = [
            np.clip((size - _before(size, n)) / (day * math.sqrt(n)), -4, 4) / 2
            for n in (1, 7, 30, 90)
        ]
        for fast, slow in ((8, 24), (16, 48), (32, 96)):
            apart = _smooth(price, fast) - _smooth(price, slow)
            own.append(np.clip(apart / (price * day * math.sqrt(slow)), -3, 3))
        top = _windows(price, 60, np.max)
        own.append(np.clip((price / top - 1) / (day * math.sqrt(60)), -4, 0) / 2)
        own.append(np.log(day * math.sqrt(_YEAR) / 0.8))
        week, months = _windows(traded, 7, np.median), _windows(traded, 60, np.median)
        own.append(np.clip(np.log((week + 1) / (months + 1)), -2, 2))
    found = np.nan_to_num(np.stack(own, axis=-1))
    market = np.repeat(found[:, [btc]][:, :, [0, 1, 2, 3, 5, 7, 8]], close.shape[1], axis=1)
    return np.concatenate([found, market], axis=-1).astype(np.float32)


# ---- The days before Binance ----


@cache
def _older(folder: Path, venue: str) -> Any:
    try:
        return read_prices(folder, venue)
    except (OSError, ValueError) as error:
        print(f"no older prices to learn from: {error}", file=sys.stderr)
        return None


def with_older(past: Past, venue: str) -> tuple[Floats, Floats, int]:
    """The closes and dollars of past, with the days of an older exchange before them, and how many
    days that adds. A coin follows the older exchange until its first day here. Only if Bitcoin
    has the same price at both, so never for random prices."""
    close, usd = np.array(past.close), np.array(past.usd)
    old = _older(OLDER, venue) if venue else None
    if old is None or "BTC" not in past.names or "BTC" not in old.names:
        return close, usd, 0
    first = past.day.toordinal() - len(close) + 1
    added = first - old.first.toordinal()
    if added <= 0:
        return close, usd, 0
    a = old.close[added : added + len(close), old.names.index("BTC")]
    b = close[: len(a), past.names.index("BTC")]
    both = np.isfinite(a) & np.isfinite(b)
    if both.sum() < 30 or np.median(np.abs(a[both] / b[both] - 1)) > _SAME:
        return close, usd, 0
    gap = np.full((added, close.shape[1]), np.nan)
    close, usd = np.concatenate([gap, close]), np.concatenate([gap, usd])
    for n, name in enumerate(past.names):
        if name not in old.names:
            continue
        c, u = (x[: len(close), old.names.index(name)] for x in (old.close, old.usd))
        here = np.flatnonzero(np.isfinite(close[:, n]))
        end = int(here[0]) if here.size else added
        had = np.flatnonzero(np.isfinite(c[: end + 1]))
        if had.size < 30 or end - had[-1] > 7 or end > added + 730:
            continue
        price, more = 1.0, 1.0
        if here.size:  # no jump on the day that it changes over
            newest = int(had[-1])
            price = float(close[end, n] / c[newest])
            usual = max(float(np.nanmedian(u[max(newest - 30, 0) : newest + 1])), 1.0)
            more = float(np.nanmedian(usd[end : end + 30, n])) / usual
        end = min(end, len(c))
        close[:end, n], usd[:end, n] = c[:end] * price, u[:end] * more
    return close, usd, added


def much_traded(
    close: Floats, usd: Floats, allowed: Marks, btc: int, added: int, many: int
) -> Marks:
    """The coins to learn from on each day: the most traded, chosen again every 30 days."""
    dollars = _windows(np.nan_to_num(usd), 30, np.median)
    known = np.isfinite(close)
    age = np.cumsum(known, axis=0)
    found, now = np.zeros(close.shape, dtype=np.bool_), np.zeros(close.shape[1], dtype=np.bool_)
    for row in range(30, len(close)):
        if row % _CHOOSE == 0:
            least = 2e6 if row >= added else 1e3
            enough = dollars[row] >= least
            if row < added:
                enough[btc] = True
            can = allowed & known[row] & (age[row] >= 60) & enough
            best = np.argsort(-np.where(can, dollars[row], -1.0), kind="stable")[:many]
            now = np.zeros_like(now)
            now[best] = True
            now &= can
        found[row] = now
    return found


# ---- The network, and its lesson ----


class Network(nn.Module):
    def __init__(self, inputs: int, size: int, drop: float) -> None:
        super().__init__()
        self.start = nn.Dropout(drop / 2)
        self.rnn = nn.GRU(inputs, size, batch_first=True)
        self.drop = nn.Dropout(drop)
        self.out = nn.Linear(size, 1)

    def forward(self, x: Tensor) -> Tensor:
        """x: coins x days x inputs. A position from 0 to 1 for each coin and day."""
        found: Tensor = torch.sigmoid(self.out(self.drop(self.rnn(self.start(x))[0])))[..., 0]
        return found


def return_for_risk(
    position: Tensor,
    gain: Tensor,
    calm: Tensor,
    there: Tensor,
    group: Tensor,
    room: int,
    cost: float,
) -> Tensor:
    """The Sharpe ratio of the account after costs, below zero because training makes it small.
    All: coins x days. group: which rows are held in the same account."""
    share = position * calm * there / room
    accounts = int(group.max()) + 1
    empty = torch.zeros(accounts, share.shape[1], device=share.device)
    share = share / empty.index_add(0, group, share).clamp(min=1.0)[group]
    first = torch.zeros_like(share[:, :1])
    traded = torch.cat([first, (share[:, 1:] - share[:, :-1]).abs()], dim=1)
    daily = empty.index_add(0, group, share * gain - cost * traded)
    days = daily[empty.index_add(0, group, there) > 0]
    return -(days.mean() / (days.std() + 1e-6)) * math.sqrt(_YEAR)


class Positions(Model):
    _card = True
    _quick: ClassVar[Mapping[str, Any]] = {"epochs": 2, "members": 2}

    older = "KRAKEN"  # an exchange with older prices, only to learn from. "" for none
    members = 10  # networks that learn apart; their average counts
    hidden = 16
    dropout = 0.3
    epochs = 60
    learning_rate = 0.003
    decay = 0.001
    lesson_cost = 0.003  # of every trade, while it learns
    lesson_room = 3
    learn_coins = 20

    coins = 20  # it chooses from so many most traded coins
    known_days = 180
    room = 5  # so many full positions fill the account
    calm = 0.5  # a coin that swings more than this in a year gets less
    band = 0.35  # it trades a coin only if its size is further than this from what it should be
    gate = "50 100 200"  # days: how far it may invest, by the averages that Bitcoin is above
    trend = 0.5  # this part of the account holds only Bitcoin, while it is above its average of ...
    trend_days = 50  # ... so many days; otherwise cash. See models/trend.py
    trend_calm = 0.0  # that part holds less if Bitcoin swings more than this in a year. 0 for never
    network = True  # False holds every coin fully, to see what the network adds

    def train(self, past: Past) -> None:
        self._answers, self._nets = _Once(), []
        if not self.network or "BTC" not in past.names:
            return
        close, usd, added = with_older(past, self.older)
        btc = past.names.index("BTC")
        there = much_traded(close, usd, self._allowed(past), btc, added, self.learn_coins)
        used = np.flatnonzero(there.any(axis=0) | (np.arange(len(past.names)) == btc))
        close, usd, there = close[:, used], usd[:, used], there[:, used]
        where = device()
        if where.type == "cuda":
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.use_deterministic_algorithms(True)
        torch.set_num_threads(1)
        x = torch.from_numpy(inputs(close, usd, int(np.flatnonzero(used == btc)[0]))).to(where)
        gain = np.zeros_like(close)
        gain[:-1] = moves(close)[1:]
        calm = np.minimum(self.calm / swings(close), 1.0)
        tables = [torch.from_numpy(t.astype(np.float32)).to(where) for t in (gain, calm, there)]
        # The gain of the last day is not known yet, so no stretch has it.
        for number in range(self.members):
            stretch = (250, 50, 8) if number % 2 == 0 else (400, 60, 5)
            net = self._learn(x, tables, there, len(close) - 1, 1000 * number + 7, *stretch)
            if net is not None:
                self._nets.append(net)

    def _learn(
        self, x: Tensor, tables: Sequence[Tensor], there: Marks, end: int, seed: int,
        length: int, burn: int, batch: int,
    ) -> Network | None:  # fmt: skip
        """Learns from stretches of days. The first `burn` days of each only warm it up."""
        length = min(length, end)
        if length <= burn:
            return None
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = Network(x.shape[2], self.hidden, self.dropout).to(x.device)
        adam = torch.optim.AdamW(net.parameters(), lr=self.learning_rate, weight_decay=self.decay)
        net.train()
        for _ in range(self.epochs):
            for some in self._stretches(rng, end, length, burn, batch):
                parts: list[list[Tensor]] = [[], [], [], []]
                group: list[int] = []
                for account, a in enumerate(some):
                    rows = np.flatnonzero(there[a : a + length].any(axis=0))
                    pick = torch.from_numpy(rows).to(x.device)
                    for part, table in zip(parts, (x, *tables), strict=True):
                        part.append(table[a : a + length][:, pick].transpose(0, 1))
                    group += [account] * len(rows)
                if not group:
                    continue
                days, gain, calm, mask = (torch.cat(p) for p in parts)
                mask = mask.clone()
                mask[:, :burn] = 0
                if float(mask.sum()) < 20:
                    continue
                together = torch.tensor(group, device=x.device)
                loss = return_for_risk(
                    net(days),
                    gain,
                    calm,
                    mask,
                    together,
                    self.lesson_room,
                    self.lesson_cost,
                )
                adam.zero_grad()
                loss.backward()  # type: ignore[no-untyped-call]
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                adam.step()
        return net.cpu().eval().requires_grad_(False)

    @staticmethod
    def _stretches(
        rng: np.random.Generator, end: int, length: int, burn: int, batch: int
    ) -> Iterator[list[int]]:
        """The first days of stretches that together cover every day before `end` once, mixed."""
        step = length - burn
        shift = 60 + int(rng.integers(0, step)) - step
        starts = [a for a in range(shift, end - length + 1, step) if a >= 0]
        if end - length not in starts:
            starts.append(end - length)
        rng.shuffle(starts)
        for at in range(0, len(starts), batch):
            yield starts[at : at + batch]

    @staticmethod
    def _allowed(past: Past) -> Marks:
        return np.array([n.partition(" until ")[0] not in EXCLUDED for n in past.names])

    def _chosen(self, today: Past) -> Marks:
        """The most traded coins of the last choice, and of those the ones that still trade."""
        here = np.isfinite(today.close) if today.here is None else today.here
        row = len(today.close) - 1 - today.day.toordinal() % _CHOOSE
        if row < 0:
            return np.zeros(len(today.names), dtype=np.bool_)

        def trades(day: int) -> Marks:
            return np.asarray(here[max(day - 6, 0) : day + 1].any(axis=0))

        known = np.isfinite(today.close[: row + 1])
        dollars = np.median(np.nan_to_num(today.usd[max(row - 29, 0) : row + 1]), axis=0)
        can = (
            self._allowed(today) & known[-1] & trades(row) & (known.sum(axis=0) >= self.known_days)
        )
        found = np.zeros_like(can)
        found[np.argsort(-np.where(can, dollars, -1.0), kind="stable")[: self.coins]] = True
        return np.asarray(found & can & trades(len(today.close) - 1))

    def _wanted(self, today: Past) -> Floats:
        """The share of the account for each coin."""
        day = len(today.close)
        if day in self._answers:
            return self._answers[day]
        found, chosen = np.zeros(len(today.names)), self._chosen(today)
        if "BTC" in today.names and chosen.any() and (self._nets or not self.network):
            btc = today.names.index("BTC")
            days = slice(max(day - _WARM - _LOOK, 0), None)
            used = np.flatnonzero(chosen | (np.arange(len(chosen)) == btc))
            close, usd = today.close[days][:, used], today.usd[days][:, used]
            position = np.ones(len(used))
            if self.network:
                torch.set_num_threads(1)
                own = int(np.flatnonzero(used == btc)[0])
                x = torch.from_numpy(inputs(close, usd, own)[-_LOOK:]).transpose(0, 1)
                each = [net(x)[:, -1].double().numpy() for net in self._nets]
                position = np.asarray(np.mean(each, axis=0))
            price = _filled(today.close[:, [btc]])[:, 0]
            lengths = [int(n) for n in self.gate.split()]
            above = [price[-1] > price[-n:].mean() for n in lengths if len(price) >= n]
            open_ = float(np.mean(above)) if above else float(not lengths)
            size = position * np.minimum(self.calm / swings(close)[-1], 1.0) * open_ / self.room
            found[used] = np.where(chosen[used], np.minimum(size, 1.0), 0.0)
            found /= max(float(found.sum()), 1.0)
        found *= 1 - self.trend
        if self.trend and "BTC" in today.coins:
            btc = today.names.index("BTC")
            coin = today.close[-(_WARM + _LOOK) :, [btc]]
            last = _filled(coin)[-self.trend_days :, 0]
            if len(last) == self.trend_days and last[-1] > last.mean():
                swing = float(swings(coin)[-1, 0])
                found[btc] += self.trend * (
                    min(self.trend_calm / swing, 1) if self.trend_calm else 1
                )
        self._answers[day] = found
        return found

    def decide(self, today: Past) -> Mapping[str, float]:
        wanted: dict[str, float] = {}
        for name, share in zip(today.names, self._wanted(today).tolist(), strict=True):
            if share > 0:
                now = today.held.get(name, 0.0)
                near = now > 0 and abs(share - now) <= self.band * share
                wanted[name] = KEEP if near else share
        return wanted
