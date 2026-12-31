"""The performance figures of a ledger, for `sq report`."""

from __future__ import annotations

from itertools import chain

from bot.kernel.costs import trade_costs
from bot.performance import (
    PerformanceReport,
    day_start_ns,
    in_period,
    modelled_cost_bps,
    performance,
)
from bot.storage.store import CoreStore
from bot.types.base import decode
from bot.types.config import AppConfig


def ledger_performance(store: CoreStore, first_day: str, before_day: str) -> PerformanceReport:
    """Complete days from first_day up to, not including, before_day. Raises ValueError if there
    is no complete day or the figures would be wrong."""
    run = store.last_run()
    if run is None:
        raise ValueError("no run yet")
    slippage = decode(run.config_json, AppConfig).simulator.slippage_bps
    anchors = [a for a in store.day_anchors() if first_day <= a[0] <= before_day]
    costs = trade_costs(store.orders(), store.fills(), store.multipliers())
    if len(anchors) < 2:
        raise ValueError("no complete day yet")
    traded = sorted({c.instrument_id for c in costs})
    fees = {s.instrument_id: s.fees for s in store.instruments(traded)}  # with the minimum fee
    modelled = modelled_cost_bps(in_period(costs, anchors), fees, slippage)
    start, end = day_start_ns(anchors[0][0]), day_start_ns(anchors[-1][0])
    # The last anchor is recorded just after `end`, so the snapshots miss it.
    points = chain(store.equity_between(start, end), [(end, anchors[-1][1])])
    return performance(anchors, points, costs, modelled)
