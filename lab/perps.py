"""Writes down each day what the GRU would hold in perps, long and short, before anyone knows how it
ends, and later says what came of it. It never sends an order, not even to the paper bot.

The GRU was designed on the years until 2023, so only new days can show if it is any good:
`lab tried GRU perps`. Four accounts are kept beside each other:

- gru: longs as the network wants while Bitcoin is above its averages, and shorts of coins that fell
  in 28 days, at 3/7 of their size (70/30, arXiv 2602.11708). Of the 20 most traded coins, those
  with a perp at Coinbase that is not too dear. The average of the last three days, which saves
  costs.
- rule: perp-momentum with Bitcoin and Ether, what the paper bot trades.
- mix: three quarters gru, one quarter rule. The owner chose it on 2026-12-30, after it had scored
  best on 2018 to 2023, so those years flatter it.
- half: half of each, which was chosen before its scores were seen. To judge the mix against."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import torch

from .account import Rules
from .data import Prices
from .keep import trained
from .perp_book import ACCOUNTS, URL, Forecast, Perp, is_perp
from .plug import Floats, Past
from .positions import _LOOK, _WARM, Marks, Positions, inputs, moves, much_traded
from .view import lesson_of

_GRU = 0.75  # its part of the mix
_AIM = 0.20  # swings in a year
_MOST = 0.5  # of the account in one coin
_SHORTS = 3 / 7
_LOOKBACK = 28  # days
_KNOWN = 180  # days of prices that a coin needs
_DAYS = 3  # days of wanted positions in the average
_FEE = 0.0005  # Coinbase, a side. Its own page could not be read (2026-12-29)
_LEAST_FEE = 0.15  # dollars for each contract
_TOO_DEAR = 0.0025  # a side: AVAX, DOT and SHIB cost more than this on 2026-12-30


# ---- What it wants ----


def _swing(close: Floats) -> Floats:
    with np.errstate(all="ignore"):
        steps = np.diff(np.log(close[-_LOOKBACK - 1 :]), axis=0)
        return np.asarray(steps.std(axis=0, ddof=1) * 365**0.5)


def _sizes(close: Floats, may: Marks, parts: int) -> Floats:
    """The size of a full position, smaller for a coin that swings more."""
    swing = _swing(close)
    known = may & (np.isfinite(close).sum(axis=0) >= _KNOWN) & np.nan_to_num(swing > 0)
    size = np.minimum(_MOST, _AIM / (np.where(known, swing, 1.0) * parts))
    return np.where(known, size, 0.0)


def _sign(close: Floats) -> Floats:
    return np.asarray(np.nan_to_num(np.sign(close[-1] - close[-_LOOKBACK - 1])))


def rule(close: Floats, names: Sequence[str]) -> Floats:
    """perp-momentum. close: days x coins."""
    size = _sign(close) * _sizes(close, np.isin(names, ["BTC", "ETH"]), 2)
    return np.asarray(size / max(np.abs(size).sum(), 1.0))


def gru_of_a_day(close: Floats, output: Floats, may: Marks, btc: int) -> Floats:
    """output: from 0 to 1 for each coin, of the network. may: the coins that it can trade."""
    price = close[:, btc]
    gate = float(np.mean([price[-1] > price[-n:].mean() for n in (50, 100, 200)]))
    size = _sizes(close, may, 5)
    share = output * gate * size + _SHORTS * np.minimum(_sign(close) * size, 0.0)
    # Never larger: down to the swings that it aims for, and to a whole account.
    swing = float((moves(close)[-60:] @ share).std() * 365**0.5)
    share *= min(1.0, _AIM / swing if swing > 0 else 1.0, 1 / max(float(np.abs(share).sum()), 1e-9))
    return np.asarray(share)


def wanted(
    close: Floats, names: Sequence[str], outputs: Sequence[Floats], may: Sequence[Marks]
) -> dict[str, Floats]:
    """outputs and may: of the last days, the newest last."""
    btc, last = list(names).index("BTC"), len(outputs)
    each = [
        gru_of_a_day(
            close[: len(close) - back], outputs[last - 1 - back], may[last - 1 - back], btc
        )
        for back in range(last)
    ]
    gru, simple = np.asarray(np.mean(each, axis=0)), rule(close, names)
    mix = _GRU * gru + (1 - _GRU) * simple
    return {"mix": mix, "half": (gru + simple) / 2, "gru": gru, "rule": simple}


class Networks(Positions):
    """The networks of the GRU, with the same lessons."""

    def outputs(self, past: Past) -> Floats:
        """What they want of each coin at the end of the past, from 0 to 1."""
        days = slice(max(len(past.close) - _WARM - _LOOK, 0), None)
        btc = past.names.index("BTC")
        x = torch.from_numpy(inputs(past.close[days], past.usd[days], btc)[-_LOOK:])
        torch.set_num_threads(1)
        each = [net(x.transpose(0, 1))[:, -1].double().numpy() for net in self._nets]
        return np.asarray(np.mean(each, axis=0))


def _taught(prices: Prices, rules: Rules, keep: Path) -> Networks:
    """They learn again every retrain_days, and are kept in between."""
    last = len(prices.close) - 1
    row = last - prices.day(last).toordinal() % rules.retrain_days
    lesson = lesson_of(prices, row, rules)
    same = hashlib.sha256(repr((lesson.names, prices.first, lesson.day)).encode())
    for code in (Path(__file__), Path(__file__).with_name("positions.py")):
        same.update(code.read_bytes())
    for x in (lesson.close, lesson.usd):
        same.update(x.tobytes())
    path = keep / f"perps-{lesson.day}-{same.hexdigest()[:16]}.pickle"

    def learn() -> Networks:
        model = Networks()
        model.train(lesson.past())
        return model

    return trained(path, Networks, learn)


# ---- The perps of Coinbase ----


def _perp(row: Mapping[str, Any], book: Mapping[str, Any]) -> tuple[str, Perp] | None:
    """The coin and its perp. None without a buyer or a seller."""
    if not book["bids"] or not book["asks"]:
        return None
    about, bid, ask = (
        row["future_product_details"],
        float(book["bids"][0]["price"]),
        float(book["asks"][0]["price"]),
    )
    middle = (bid + ask) / 2
    fee = max(_FEE, _LEAST_FEE / (middle * float(about["contract_size"])))
    name = str(about["contract_root_unit"]).removeprefix("1000")
    return name, Perp(middle, float(about["funding_rate"]), fee + (ask - bid) / 2 / middle)


def coinbase() -> dict[str, Perp]:
    with httpx.Client(base_url=URL, timeout=30, headers={"cache-control": "no-cache"}) as web:

        def get(what: str, **asked: str) -> Any:
            answer = web.get(what, params=asked)
            answer.raise_for_status()
            return answer.json()

        rows = [r for r in get("products", product_type="FUTURE")["products"] if is_perp(r)]
        found = [
            _perp(r, get("product_book", product_id=r["product_id"], limit="1")["pricebook"])
            for r in rows
        ]
        return dict(filter(None, found))


# ---- A forecast ----


def forecast(
    prices: Prices, rules: Rules, perps: Mapping[str, Perp], keep: Path, now: datetime
) -> Forecast:
    day = prices.day(len(prices.close) - 1)
    if day != now.date() - timedelta(days=1):
        raise ValueError(f"the prices end on {day}, and yesterday was needed")
    if lost := {"BTC", "ETH"} - perps.keys():
        raise ValueError(f"Coinbase gave no price for {sorted(lost)}")
    prices = replace(prices, close=np.where(prices.close > 0, prices.close, np.nan))
    model = _taught(prices, rules, keep)
    pasts = [
        lesson_of(prices, len(prices.close) - 1 - back, rules).past()
        for back in reversed(range(_DAYS))
    ]
    now_past = pasts[-1]
    names = now_past.names
    cheap = np.array([n in perps and perps[n].cost <= _TOO_DEAR for n in names])
    allowed, btc = model._allowed(now_past), names.index("BTC")
    chosen = much_traded(now_past.close, now_past.usd, allowed, btc, 0, model.coins)
    found = wanted(
        now_past.close,
        names,
        [model.outputs(p) for p in pasts],
        [chosen[len(p.close) - 1] & cheap for p in pasts],
    )
    shares = {
        account: {n: round(float(s), 6) for n, s in zip(names, found[account], strict=True) if s}
        for account in ACCOUNTS
    }
    return Forecast(day, now, shares, dict(perps))


def now_utc() -> datetime:
    return datetime.now(UTC)
