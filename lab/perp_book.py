"""The book of the daily forecasts for perps, and what came of them: `lab perps` writes it.

Apart from perps.py, because the phone app reads it too and must not load PyTorch for that."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from .plug import Floats

ACCOUNTS = ("mix", "half", "gru", "rule")
URL = "https://api.coinbase.com/api/v3/brokerage/market/"
_BAND = 0.35  # a position is changed only if it is further than this from what it should be


def is_perp(row: Mapping[str, Any]) -> bool:
    """Coinbase calls all its futures EXPIRING. Only a perp has funding every hour."""
    about = row["future_product_details"]
    crypto = not about["non_crypto"] and about["funding_interval"] == "3600s"
    return crypto and str(row["display_name"]).endswith(" Perp") and not row["trading_disabled"]


@dataclass(frozen=True)
class Perp:
    price: float
    funding: float  # what a long pays in an hour, as a part of the position
    cost: float  # of a trade, a side: the fee and half of the spread


@dataclass(frozen=True)
class Forecast:
    day: date  # the last day of prices that it knew
    made: datetime
    wanted: Mapping[str, Mapping[str, float]]  # for each account, the share of each coin
    perps: Mapping[str, Perp]


def write(book: Path, new: Forecast) -> None:
    """A forecast is never changed, and never made for a day that is in the book or before it."""
    if (old := read(book)) and new.day <= old[-1].day:
        raise ValueError(f"the book already has {old[-1].day}")
    row = asdict(new) | {"day": new.day.isoformat(), "made": new.made.isoformat()}
    book.parent.mkdir(parents=True, exist_ok=True)
    with book.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")


def read(book: Path) -> list[Forecast]:
    if not book.exists():
        return []
    rows = [json.loads(line) for line in book.read_text(encoding="utf-8").splitlines()]
    return [
        Forecast(
            date.fromisoformat(r["day"]),
            datetime.fromisoformat(r["made"]),
            r["wanted"],
            {n: Perp(**p) for n, p in r["perps"].items()},
        )
        for r in rows
    ]


def outcome(book: Sequence[Forecast], account: str) -> Floats:
    """The gain between each forecast and the next, at the prices of Coinbase when they were made,
    after costs and funding. Between two of them the funding of the first is taken to hold."""
    held: dict[str, float] = {}
    gains = []
    for old, new in pairwise(book):
        want, gain = old.wanted[account], 0.0
        hours = (new.made - old.made).total_seconds() / 3600
        for name in sorted(held.keys() | want.keys()):
            now, aim = held.get(name, 0.0), want.get(name, 0.0)
            if name not in old.perps:  # no price, so no trade
                continue
            perp = old.perps[name]
            if now * aim <= 0 or abs(aim - now) > _BAND * abs(aim):
                gain -= abs(aim - now) * perp.cost
                now = aim
            held[name] = now
        after = {}
        for name, share in held.items():
            before, later = old.perps.get(name), new.perps.get(name)
            move = later.price / before.price - 1 if before and later else 0.0
            gain += share * (move - (before.funding * hours if before else 0.0))
            after[name] = share * (1 + move)
        held = {name: share / (1 + gain) for name, share in after.items() if share}
        gains.append(gain)
    return np.array(gains)


def worth(book: Sequence[Forecast], account: str) -> Floats:
    """What one dollar became at the moment of each forecast."""
    return np.asarray(np.cumprod(np.append(1.0, 1 + outcome(book, account))))


def shown(book: Sequence[Forecast]) -> str:
    if len(book) < 2:
        return f"{len(book)} forecast in the book: the outcome needs two days"
    days = (book[-1].made - book[0].made).total_seconds() / 86400
    lines = [f"{len(book)} forecasts in {days:.0f} days, after costs and funding"]
    for account in ACCOUNTS:
        value = worth(book, account)
        fall = float((1 - value / np.maximum.accumulate(value)).max())
        lines.append(f"  {account:5} {value[-1] - 1:+7.2%}, worst fall {fall:.2%}")
    if len(book) <= 30:
        return "\n".join([*lines, "  fewer than 30 days say nothing yet about which is better"])
    for other in ("rule", "half"):
        ahead = outcome(book, "mix") - outcome(book, other)
        t = ahead.mean() / max(ahead.std(ddof=1), 1e-12) * len(ahead) ** 0.5
        lines.append(f"  the mix against {other}: t = {t:.1f} (2 or more is hard to call luck)")
    return "\n".join(lines)
