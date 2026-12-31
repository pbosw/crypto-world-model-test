"""The figures of a report. Every ratio is for a year, and cash earns nothing."""

from __future__ import annotations

import math

import numpy as np

from .account import Run
from .plug import Floats
from .score import confidence, moments

_DRAWS = 2000
_BLOCK = 20  # days that stay together in a draw, so that quiet and wild periods stay whole


def falls(equity: Floats) -> Floats:
    return np.asarray(equity / np.maximum.accumulate(equity) - 1, dtype=np.float64)


def under_water(equity: Floats) -> int:
    """The most days in a row below an earlier peak."""
    longest = now = 0
    for fall in falls(equity):
        now = now + 1 if fall < 0 else 0
        longest = max(longest, now)
    return longest


def _long_run_error(x: Floats) -> float:
    """The standard error of the average, when days may depend on each other (Newey-West)."""
    apart, n = x - x.mean(), len(x)
    lags = int(4 * (n / 100) ** (2 / 9))
    total = float(apart @ apart)
    for lag in range(1, lags + 1):
        total += 2 * (1 - lag / (lags + 1)) * float(apart[lag:] @ apart[:-lag])
    return math.sqrt(max(total, 0.0)) / n


def sharpe_range(returns: Floats, year: int) -> tuple[float, float]:
    """95% of the Sharpe ratios when blocks of days are drawn again at random."""
    n = len(returns)
    rng = np.random.default_rng(1)
    found = []
    for _ in range(_DRAWS // 100):
        starts = rng.integers(0, n, (100, -(-n // _BLOCK)))
        rows = (starts[:, :, None] + np.arange(_BLOCK)).reshape(100, -1)[:, :n] % n
        drawn = returns[rows]
        spread = drawn.std(axis=1, ddof=1)
        found.append(np.divide(drawn.mean(axis=1), spread, np.zeros(100), where=spread > 1e-12))
    low, high = np.percentile(np.concatenate(found), [2.5, 97.5]) * math.sqrt(year)
    return float(low), float(high)


def rolling_sharpe(returns: Floats, year: int) -> Floats:
    """Of the year up to each day. NaN before there is a full year."""
    found = np.full(len(returns), np.nan)
    if len(returns) >= year:
        parts = np.lib.stride_tricks.sliding_window_view(returns, year)
        spread = parts.std(axis=1, ddof=1)
        found[year - 1 :] = np.divide(
            parts.mean(axis=1) * math.sqrt(year), spread, np.zeros(len(parts)), where=spread > 1e-12
        )
    return found


def depends_on_before(returns: Floats, lags: int = 20) -> list[float]:
    """The correlation of a day with the day 1, 2, 3 ... days earlier."""
    apart = returns - returns.mean()
    total = float(apart @ apart)
    if total < 1e-18 or len(returns) <= lags:
        return [0.0] * lags
    return [float(apart[lag:] @ apart[:-lag]) / total for lag in range(1, lags + 1)]


def books_error(run: Run) -> float:
    """Gains minus costs must explain every change of the account."""
    changes = np.diff(run.equity, prepend=1.0)
    explained = run.diary.gains.sum(axis=1) - run.diary.costs
    return float(np.abs(changes - explained).max())


def worst_part(returns: Floats, part: float = 0.05) -> float:
    """The average of exactly the worst 5% of the days, also when many days are equal."""
    ordered, count = np.sort(returns), part * len(returns)
    weight = np.clip(count - np.arange(len(ordered)), 0, 1)
    return float(ordered @ weight / count)


def _ratio(a: float, b: float) -> float | None:
    return a / b if abs(b) > 1e-12 else None


def figures(run: Run, holding: Run, year: int) -> dict[str, float | None]:
    r, h = run.returns, holding.returns
    years, end = len(r) / year, float(run.equity[-1])
    growth = end ** (1 / years) - 1 if end > 0 else -1.0
    sharpe, skew, kurtosis = moments(r)
    swings, root = float(r.std(ddof=1)), math.sqrt(year)
    below = math.sqrt(float(np.mean(np.minimum(r, 0) ** 2)))
    deepest = max(-float(falls(run.equity).min()), run.worst)
    tail = float(np.percentile(r, 5))
    held = np.abs(run.diary.shares).sum(axis=1)
    traded = np.zeros(len(run.equity))
    for t in run.diary.trades:
        traded[max(t.row, 0)] += abs(t.amount)
    equity = np.maximum(run.equity, 1e-9)  # after a total loss there is nothing to divide by
    low, high = sharpe_range(r, year)

    spread = float(np.var(h, ddof=1))
    beta = float(np.cov(r, h)[0, 1]) / spread if spread > 1e-18 else 0.0
    rest = r - beta * h
    error, own_error = _long_run_error(rest), _long_run_error(r)
    apart = r - h
    same = swings < 1e-12 or spread < 1e-18
    needed = None
    if sharpe > 0:
        shape = 1 - skew * sharpe + (kurtosis - 1) / 4 * sharpe**2
        needed = (1 + shape * (1.645 / sharpe) ** 2) / year
    return {
        "became": 1000 * end,
        "growth": growth,
        "swings": swings * root,
        "sharpe": sharpe * root,
        "sharpe_low": low,
        "sharpe_high": high,
        "sortino": _ratio(float(r.mean()) * root, below),
        "calmar": _ratio(growth, deepest),
        "fall": -deepest,
        "under_water": under_water(run.equity),
        "t": _ratio(float(r.mean()), own_error),
        "sure_above_zero": confidence(sharpe, 0.0, len(r), skew, kurtosis) if swings > 0 else 0.0,
        "years_needed": needed,
        "years": years,
        "skew": skew,
        "kurtosis": kurtosis - 3,
        "worst": float(r.min()),
        "best": float(r.max()),
        "var": tail,
        "es": worst_part(r),
        "days_up": float(np.mean(r[r != 0] > 0)) if (r != 0).any() else None,
        "profit_factor": _ratio(float(r[r > 0].sum()), -float(r[r < 0].sum())),
        "beta": beta,
        "alpha": float(rest.mean()) * year,
        "alpha_t": _ratio(float(rest.mean()), error),
        "correlation": None if same else float(np.corrcoef(r, h)[0, 1]),
        "information": _ratio(float(apart.mean()) * root, float(apart.std(ddof=1))),
        "invested": float(held.mean()),
        "most_invested": float(held.max()),
        "time_in": float(np.mean(held > 1e-9)),
        "turnover": float((traded / equity).sum()) / years,
        "trades": run.trades,
        "costs_year": float((run.diary.costs[1:] / equity[:-1]).sum()) / years,
        "lost": len(run.lost),
        "refused": run.refused,
    }


def break_even(normal: Run, double: Run) -> float | None:
    """Estimated: how many times the costs may be before nothing is left of the gain."""
    one, two = math.log(max(normal.equity[-1], 1e-9)), math.log(max(double.equity[-1], 1e-9))
    return 1 + one / (one - two) if one > 0 and one - two > 1e-9 else None


_SIZES = (
    (1e4, "under $10K"),
    (1e5, "$10K to $100K"),
    (1e6, "$100K to $1M"),
)


def by_trading(run: Run, usd: Floats, first: int) -> list[tuple[str, float]]:
    """The gain, before costs, of coins that trade little and of those that trade much. In small
    coins a price is often not one at which you could have traded. first: the row of day 0."""
    found = dict.fromkeys([name for _, name in _SIZES] + ["over $1M"], 0.0)
    gains = run.diary.gains
    for day, coin in zip(*np.nonzero(gains), strict=True):
        row = first + int(day)
        traded = float(np.median(np.nan_to_num(usd[max(row - 28, 0) : row, coin])))
        name = next((name for most, name in _SIZES if traded < most), "over $1M")
        found[name] += float(gains[day, coin])
    return list(found.items())
