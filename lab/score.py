"""Turns a test into plain numbers, and says when a result could be luck."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

from .account import Tested
from .plug import Floats

_NORMAL = NormalDist()
_EULER = 0.5772156649015329
_FEW = 10  # finished attempts: below this, how much they differ is not measured


def moments(returns: Floats) -> tuple[float, float, float]:
    """The daily Sharpe ratio (average return divided by its swings), skewness and kurtosis."""
    apart = returns - returns.mean()
    variance = float(np.mean(apart**2))
    if variance < 1e-18:
        return 0.0, 0.0, 3.0  # it never held anything
    sharpe = float(returns.mean() / returns.std(ddof=1))
    skew, kurtosis = (
        float(np.mean(apart**3)) / variance**1.5,
        float(np.mean(apart**4)) / variance**2,
    )
    return sharpe, skew, kurtosis


def best_by_luck(attempts: int, variance: float) -> float:
    """The best daily Sharpe ratio that this many worthless models give together."""
    if attempts <= 1:
        return 0.0
    first = _NORMAL.inv_cdf(1 - 1 / attempts)
    second = _NORMAL.inv_cdf(1 - 1 / (attempts * math.e))
    return math.sqrt(variance) * ((1 - _EULER) * first + _EULER * second)


def confidence(sharpe: float, against: float, days: int, skew: float, kurtosis: float) -> float:
    """How sure we are that the real ratio is above `against` (Bailey and Lopez de Prado, 2014)."""
    spread = 1 - skew * sharpe + (kurtosis - 1) / 4 * sharpe**2
    return _NORMAL.cdf((sharpe - against) * math.sqrt(days - 1) / math.sqrt(max(spread, 1e-12)))


def not_luck(returns: Floats, attempts: int, earlier: Sequence[float]) -> float:
    """Counts every attempt ever made, not only the good ones."""
    if len(returns) < 2:
        return 0.0
    smallest = 1 / (len(returns) - 1)
    measured = float(np.var(earlier, ddof=1)) if len(earlier) >= _FEW else 0.0
    sharpe, skew, kurtosis = moments(returns)
    best = best_by_luck(attempts, max(measured, smallest))
    return confidence(sharpe, best, len(returns), skew, kurtosis)


@dataclass(frozen=True)
class Score:
    model: str
    became: float  # what 1000 dollars became
    yearly: float
    fall: float  # the largest loss from a peak
    trades: int
    fees: float  # on 1000 dollars
    double_cost: float  # what 1000 dollars became
    day_late: float
    sharpe: float  # daily
    double_sharpe: float
    late_sharpe: float
    lost: tuple[str, ...]
    refused: int
    reduced: int
    year: int = 365  # days with a price in a year


def score(model: str, tested: Tested, year: int = 365) -> Score:
    run = tested.normal
    years, end = (len(run.equity) - 1) / year, float(run.equity[-1])
    fall = float((1 - run.equity / np.maximum.accumulate(run.equity)).max())
    return Score(
        model=model,
        became=1000 * end,
        yearly=end ** (1 / years) - 1 if end > 0 else -1.0,
        fall=max(fall, run.worst),
        trades=run.trades,
        fees=1000 * run.fees,
        double_cost=1000 * float(tested.double_cost.equity[-1]),
        day_late=1000 * float(tested.day_late.equity[-1]),
        sharpe=moments(run.returns)[0],
        double_sharpe=moments(tested.double_cost.returns)[0],
        late_sharpe=moments(tested.day_late.returns)[0],
        lost=run.lost,
        refused=run.refused,
        reduced=run.reduced,
        year=year,
    )


def table(scores: Sequence[Score]) -> str:
    head = ("Model", "$1,000 became", "a year", "worst fall", "trades", "fees",
            "double costs", "a day late", "return for risk")  # fmt: skip
    rows = [
        (s.model, f"${s.became:,.0f}", f"{s.yearly:+.0%}", f"-{s.fall:.0%}", f"{s.trades:,}",
         f"${s.fees:,.0f}", f"${s.double_cost:,.0f}", f"${s.day_late:,.0f}",
         f"{s.sharpe * math.sqrt(s.year):.2f}")
        for s in scores
    ]  # fmt: skip
    wide = [max(len(r[n]) for r in (head, *rows)) for n in range(len(head))]
    lines = []
    for row in (head, *rows):
        first, *others = zip(row, wide, strict=True)
        cells = [first[0].ljust(first[1]), *(c.rjust(w) for c, w in others)]
        lines.append("  ".join(cells))
    return "\n".join([lines[0], "-" * len(lines[0]), *lines[1:]])
