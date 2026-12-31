"""Returns, losses and trading costs. Figures that need more data are left out, not guessed."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import Context, Decimal, localcontext
from itertools import pairwise

from bot.kernel.costs import TradeCost
from bot.kernel.order_manager import MONEY_PRECISION
from bot.types.base import NS_PER_SECOND, Frozen
from bot.types.instruments import FeeSchedule

DAYS_PER_YEAR = 365
MIN_RETURNS = 30
MAX_COST_RATIO = 1.5
_ZERO = Decimal(0)


class PerformanceReport(Frozen, frozen=True, kw_only=True):
    first_day: str
    last_day: str
    days: int
    total_return: Decimal
    annual_return: float | None
    annual_volatility: float | None
    sharpe: float | None
    max_drawdown: Decimal
    worst_day: Decimal
    exposure_share: float  # share of days with a position at 00:00 UTC
    turnover_per_year: float | None
    trade_count: int
    fees_usd: Decimal
    slippage_usd: Decimal
    cost_share_of_gross_profit: float | None
    average_cost_bps: Decimal | None
    modelled_cost_bps: Decimal | None
    cost_ratio: float | None  # average_cost_bps / modelled_cost_bps
    maker_share: Decimal | None
    warnings: tuple[str, ...]


def modelled_cost_bps(
    costs: Iterable[TradeCost], fees: Mapping[str, FeeSchedule], slippage_bps: Decimal
) -> Decimal | None:
    """What the fee schedule and one slippage step predict. fees is keyed by instrument."""
    with localcontext(Context(prec=MONEY_PRECISION)):
        total = notional = _ZERO
        for cost in costs:
            fee = fees[cost.instrument_id]
            taker = (1 - cost.maker_share) * (fee.taker_bps + slippage_bps)
            total += cost.decision_notional_usd * (cost.maker_share * fee.maker_bps + taker)
            notional += cost.decision_notional_usd
        return total / notional if notional else None


def day_start_ns(utc_date: str) -> int:
    day = datetime.combine(date.fromisoformat(utc_date), datetime.min.time(), UTC)
    return int(day.timestamp()) * NS_PER_SECOND


def in_period(
    costs: Sequence[TradeCost], daily_equity: Sequence[tuple[str, Decimal]]
) -> list[TradeCost]:
    start, end = day_start_ns(daily_equity[0][0]), day_start_ns(daily_equity[-1][0])
    return [c for c in costs if c.quantity and start <= c.ts_decision < end]


def _drawdown(start: Decimal, values: Iterable[Decimal]) -> Decimal:
    peak, worst = start, _ZERO
    for value in values:
        if value > peak:
            peak = value
        elif peak > 0:
            worst = max(worst, 1 - value / peak)
    return worst


def _exposure(days: Sequence[str], costs: Sequence[TradeCost]) -> float:
    held: dict[str, Decimal] = {}
    todo = sorted(costs, key=lambda c: c.ts_decision, reverse=True)
    exposed = 0
    for day in days:
        start = day_start_ns(day)
        while todo and todo[-1].ts_decision < start:
            cost = todo.pop()
            before = held.get(cost.instrument_id, _ZERO)
            held[cost.instrument_id] = before + cost.side.sign * cost.quantity
        exposed += any(held.values())
    return exposed / len(days)


def performance(
    daily_equity: Sequence[tuple[str, Decimal]],
    snapshots: Iterable[tuple[int, Decimal]],
    costs: Sequence[TradeCost],
    modelled_cost_bps: Decimal | None,
) -> PerformanceReport:
    """daily_equity holds the equity at 00:00 UTC; its last entry ends the last complete day.

    Pass every snapshot of the period. Pass all costs since the account started: older ones only
    show which positions were already open.
    """
    if len(daily_equity) < 2:
        raise ValueError("no complete day yet")
    for (before, _), (after, _) in pairwise(daily_equity):
        if date.fromisoformat(after) != date.fromisoformat(before) + timedelta(days=1):
            raise ValueError(f"no equity at 00:00 UTC between {before} and {after}")
    if any(equity <= 0 for _, equity in daily_equity):
        raise ValueError("equity must be above zero")
    with localcontext(Context(prec=MONEY_PRECISION)):
        values = [equity for _, equity in daily_equity]
        returns = [b / a - 1 for a, b in pairwise(values)]
        days = len(returns)
        total = values[-1] / values[0] - 1
        mean = sum(returns, _ZERO) / days
        deviation = _ZERO
        if days > 1:
            deviation = (sum(((r - mean) ** 2 for r in returns), _ZERO) / (days - 1)).sqrt()
        year = Decimal(DAYS_PER_YEAR)
        enough = days >= MIN_RETURNS
        warnings = []
        if not enough:
            warnings.append(f"fewer than {MIN_RETURNS} daily returns: no annual figures or ratios")
        if days < DAYS_PER_YEAR:
            warnings.append("less than one year of data")

        trades = in_period(costs, daily_equity)
        fees = sum((c.fees_usd for c in trades), _ZERO)
        slippage = sum((c.slippage_usd for c in trades), _ZERO)
        spent = fees + slippage
        notional = sum((c.decision_notional_usd for c in trades), _ZERO)
        gross = values[-1] - values[0] + spent
        average_cost = spent / notional * 10_000 if notional else None
        ratio = None
        if enough and average_cost is not None and modelled_cost_bps:
            ratio = float(average_cost / modelled_cost_bps)
            if ratio > MAX_COST_RATIO:
                warnings.append(f"costs are {ratio:.2f} times the modelled costs")
        maker = sum((c.maker_share * c.decision_notional_usd for c in trades), _ZERO)
        turnover = notional / (sum(values, _ZERO) / len(values)) * year / days
        return PerformanceReport(
            first_day=daily_equity[0][0],
            last_day=daily_equity[-2][0],
            days=days,
            total_return=total,
            annual_return=float((1 + total) ** (year / days) - 1) if enough else None,
            annual_volatility=float(deviation * year.sqrt()) if enough else None,
            sharpe=float(mean / deviation * year.sqrt()) if enough and deviation else None,
            max_drawdown=_drawdown(values[0], (equity for _, equity in snapshots)),
            worst_day=min(returns),
            exposure_share=_exposure([day for day, _ in daily_equity[:-1]], costs),
            turnover_per_year=float(turnover) if enough else None,
            trade_count=len(trades),
            fees_usd=fees,
            slippage_usd=slippage,
            cost_share_of_gross_profit=float(spent / gross) if enough and gross > 0 else None,
            average_cost_bps=average_cost,
            modelled_cost_bps=modelled_cost_bps,
            cost_ratio=ratio,
            maker_share=maker / notional if notional else None,
            warnings=tuple(warnings),
        )
