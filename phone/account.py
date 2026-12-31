"""The account of the paper bot over time, next to the price of Bitcoin, and its orders."""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx

from bot.venues.binance_us_history import API

PERIODS = (1, 7, 30, 91, 0)  # days; 0 is everything
_MOST = 400  # points in one line
_ORDERS = 50  # the newest
_DOLLAR = "USDT"  # it counts as one dollar
_FRESH = 600  # seconds
_NS = 10**9
# Seconds between two points, with the name that Binance.US has for it.
_STEPS = ((60, "1m"), (300, "5m"), (1800, "30m"), (7200, "2h"), (86_400, "1d"))
_LONGEST = _STEPS[-1]


def _step(seconds: float) -> tuple[int, str]:
    return next((s for s in _STEPS if seconds / s[0] <= _MOST), _LONGEST)


def _worth(path: Path, days: int, now: float) -> tuple[list[list[float]], int, str, float]:
    """The last value that the bot saved in each step. It saves one every minute, so this looks up
    a few hundred of them instead of reading all."""
    store = sqlite3.connect(f"{path.absolute().as_uri()}?mode=ro", uri=True, timeout=5)
    try:
        (first,) = store.execute("SELECT min(ts_ns) FROM equity_snapshots").fetchone()
        if first is None:
            return [], *_STEPS[0], now
        begun = first / _NS
        start = max(begun, now - days * 86_400) if days else begun
        step, name = _step(now - start)
        points = []
        for at in range(int(start // step) * step, int(now) + 1, step):
            row = store.execute(
                "SELECT equity_usd FROM equity_snapshots WHERE ts_ns >= ? AND ts_ns < ?"
                " ORDER BY ts_ns DESC LIMIT 1",
                (max(at, start) * _NS, (at + step) * _NS),
            ).fetchone()
            if row:  # none while the bot was off
                points.append([min(at + step, now), float(row[0])])
        return points, step, name, begun
    finally:
        store.close()


def _bitcoin(first: float, step: int, name: str, now: float) -> list[list[float]] | None:
    """Its price at the same moments. None if Binance.US does not answer: the page needs it not."""
    start = int(first // step) * step
    found: list[list[float]] = []
    try:
        while True:
            asked: dict[str, str | int] = {"symbol": "BTCUSDT", "interval": name}
            asked |= {"startTime": start * 1000, "limit": 1000}
            rows = httpx.get(f"{API}klines", params=asked, timeout=5)
            rows.raise_for_status()
            candles = rows.json()
            found += [[min(r[0] / 1000 + step, now), float(r[4])] for r in candles]
            if len(candles) < 1000:
                return found or None
            start = candles[-1][0] // 1000 + step
    except (httpx.HTTPError, ValueError, TypeError, IndexError):
        return None


def curve(path: Path, days: int, now: float, equity: float) -> dict[str, Any]:
    """equity: what the account is worth now."""
    points, step, name, begun = _worth(path, days, now)
    bitcoin = _bitcoin(points[0][0] - step, step, name, now) if points else None
    if points and points[-1][0] >= now:
        points.pop()
    # Both lines begin at the first moment that the bot has a value.
    since = points[0][0] if points else now
    return {
        "begun": begun,
        "points": [*points, [now, equity]],
        "bitcoin": [p for p in bitcoin or () if p[0] >= since] or None,
    }


def orders(path: Path) -> list[dict[str, Any]]:
    """The newest first. price: what was paid, or the limit while nothing was bought or sold."""
    store = sqlite3.connect(f"{path.absolute().as_uri()}?mode=ro", uri=True, timeout=5)
    try:
        rows = store.execute(
            "SELECT created_ns, instrument_id, side, state, quantity, filled_quantity,"
            " coalesce(average_fill_price, json_extract(intent_json, '$.limit_price'))"
            " FROM orders ORDER BY created_ns DESC, rowid DESC LIMIT ?",
            (_ORDERS,),
        ).fetchall()
    finally:
        store.close()
    return [
        {
            "at": at / _NS,
            "coin": name.split("-")[0],
            "side": side,
            "state": state,
            "quantity": float(quantity),
            "filled": float(filled),
            "price": None if price is None else float(price),
        }
        for at, name, side, state, quantity, filled, price in rows
    ]


def _found(path: str, asked: dict[str, str | int] | None = None) -> Any:
    rows = httpx.get(f"{API}{path}", params=asked or {}, timeout=5)
    rows.raise_for_status()
    return rows.json()


def prices() -> dict[str, list[float]] | None:
    """What each coin costs now, and its change in 24 hours. It asks for all coins at once."""
    try:
        found = {
            r["symbol"].removesuffix(_DOLLAR): [
                float(r["lastPrice"]),
                float(r["priceChangePercent"]) / 100,
            ]
            for r in _found("ticker/24hr")
            if r["symbol"].endswith(_DOLLAR)
        }
        return {coin: now for coin, now in found.items() if now[0] > 0}
    except (httpx.HTTPError, ValueError, TypeError, KeyError):
        return None


class Weeks:
    """The prices of a coin in the last week, for the small line in a list of coins."""

    def __init__(self) -> None:
        self._known: dict[str, tuple[float, list[float]]] = {}

    def _ask(self, coin: str) -> None:
        try:
            asked: dict[str, str | int] = {"symbol": coin + _DOLLAR, "interval": "4h", "limit": 42}
            rows = [float(r[4]) for r in _found("klines", asked)]
        except (httpx.HTTPError, ValueError, TypeError, IndexError, KeyError):
            rows = []  # the list works without it
        self._known[coin] = time.monotonic(), rows

    def get(self, coins: Iterable[str]) -> dict[str, list[float]]:
        wanted, now = set(coins), time.monotonic()
        old = [c for c in wanted if c not in self._known or now - self._known[c][0] > _FRESH]
        if old:
            with ThreadPoolExecutor(4) as pool:
                list(pool.map(self._ask, old))
        return {c: self._known[c][1] for c in wanted if self._known[c][1]}
