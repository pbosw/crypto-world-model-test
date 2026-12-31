"""Writes one page with all results of a test. It opens in any browser, offline."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from . import stats
from .account import Run, Tested
from .plug import Floats

_PAGE = Path(__file__).with_name("report.html")
_BINS = 41


@dataclass(frozen=True)
class Result:
    name: str
    tested: Tested
    sure: float  # that it is not luck, after all attempts
    counted: bool  # as an attempt, so `sure` is corrected for all of them
    ahead: Sequence[str] | None  # where it saw the future; None if that was not tested
    by_trading: Sequence[tuple[str, float]] = ()  # the gain of coins by how much they trade
    close: Floats | None = None  # the prices of the test, for what was held each day


def _short(values: Floats) -> list[float | None]:
    return [float(f"{v:.6g}") if math.isfinite(v) else None for v in values]


def _periods(run: Run, days: Sequence[date], length: int) -> dict[str, float]:
    """The return of each year (length 4) or month (length 7)."""
    ends: dict[str, float] = {}
    for day, value in zip(days, run.equity, strict=True):
        ends[day.isoformat()[:length]] = float(value)
    before, found = 1.0, {}
    for key, value in ends.items():
        found[key], before = value / before - 1 if before > 0 else 0.0, value
    return found


def _shape(returns: Floats) -> dict[str, Any]:
    """How often each size of day came, and how often if days were normally distributed."""
    mean, spread = float(returns.mean()), float(returns.std(ddof=1))
    if spread < 1e-12:
        return {"edges": [], "count": [], "normal": []}
    edges = np.linspace(mean - 5 * spread, mean + 5 * spread, _BINS + 1)
    inside = np.clip(returns, edges[0], edges[-1])
    count = np.histogram(inside, edges)[0]
    middle = (edges[1:] + edges[:-1]) / 2
    normal = np.exp(-(((middle - mean) / spread) ** 2) / 2) / (spread * math.sqrt(2 * math.pi))
    normal *= len(returns) * (edges[1] - edges[0])
    return {"edges": _short(edges), "count": count.tolist(), "normal": _short(normal)}


def _held(run: Run, close: Floats | None) -> list[list[list[Any]]]:
    """For each day: the coin, its part of the account, its price and how much that changed."""
    if close is None:
        return []
    found = []
    for row, shares in enumerate(run.diary.shares):
        now, some = close[row], np.flatnonzero(np.abs(shares) > 5e-4)
        change = now / close[max(row - 1, 0)] - 1
        found.append([[int(n), *_short(np.array([shares[n], now[n], change[n]]))] for n in some])
    return found


def _model(r: Result, holding: Run, days: Sequence[date], year: int) -> dict[str, Any]:
    run, late, double = r.tested.normal, r.tested.day_late, r.tested.double_cost
    diary = run.diary
    gains = diary.gains.sum(axis=0)
    order = [n for n in np.argsort(-np.abs(gains), kind="stable") if abs(gains[n]) > 1e-12]
    by_name = [[diary.names[n], float(gains[n])] for n in order[:12]]
    if len(order) > 12:
        by_name.append([f"{len(order) - 12} others", float(gains[order[12:]].sum())])
    returns, count = run.returns, Counter(t.name for t in diary.trades)
    return {
        "name": r.name,
        "sure": r.sure,
        "counted": r.counted,
        "ahead": None if r.ahead is None else list(r.ahead),
        "by_trading": [list(x) for x in r.by_trading],
        "books": max(stats.books_error(x) for x in (run, double, late)),
        "figures": [stats.figures(x, holding, year) for x in (run, double, late)],
        "break_even": stats.break_even(run, double),
        "equity": [_short(x.equity) for x in (run, double, late)],
        "falls": _short(stats.falls(run.equity)),
        "rolling": _short(np.append(np.nan, stats.rolling_sharpe(returns, year))),
        "gross": _short(np.abs(diary.shares).sum(axis=1)),
        "net": _short(diary.shares.sum(axis=1)),
        "costs": _short(diary.costs),
        "by_name": by_name,
        "coins": [[diary.names[n], float(gains[n]), count[diary.names[n]]] for n in order],
        "names": list(diary.names),
        "held": _held(run, r.close),
        "years": _periods(run, days, 4),
        "months": _periods(run, days, 7),
        "shape": _shape(returns),
        "before": _short(np.array(stats.depends_on_before(returns))),
        "lost": list(run.lost),
        "trades": [
            [
                days[max(t.row, 0)].isoformat(),
                t.name,
                *_short(np.array([t.units, t.price, t.amount, t.cost])),
            ]
            for t in diary.trades
        ],
    }


def numbers(
    results: Sequence[Result], days: Sequence[date], year: int, about: Mapping[str, Any]
) -> dict[str, Any]:
    """The first result is holding: the others are compared with it."""
    holding = results[0].tested.normal
    return {
        "about": dict(about),
        "year": year,
        "days": [d.isoformat() for d in days],
        "models": [_model(r, holding, days, year) for r in results],
    }


def write(
    path: Path,
    results: Sequence[Result],
    days: Sequence[date],
    year: int,
    about: Mapping[str, Any],
) -> None:
    found = numbers(results, days, year, about)
    text = json.dumps(found, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    path.parent.mkdir(parents=True, exist_ok=True)
    page = _PAGE.read_text(encoding="utf-8").replace("__DATA__", text)
    path.write_text(page, encoding="utf-8")
