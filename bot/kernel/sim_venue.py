"""Simulated venue for spot and perps. When in doubt it fills later, worse or not at all."""

from __future__ import annotations

import heapq
from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import (
    ROUND_CEILING,
    ROUND_FLOOR,
    Context,
    Decimal,
    localcontext,
)
from enum import IntEnum

from bot.kernel.order_manager import MONEY_PRECISION
from bot.types.base import NS_PER_HOUR, NS_PER_SECOND
from bot.types.config import SimulatorConfig
from bot.types.determinism import RngFactory
from bot.types.instruments import AssetClass, InstrumentSpec
from bot.types.market import AnyMarketEvent, BarEvent, BarStatus, DataOrigin, QuoteEvent
from bot.types.orders import (
    ExecutionReport,
    Fill,
    Liquidity,
    Order,
    OrderEventKind,
    OrderIntent,
    OrderOrigin,
    Side,
    TimeInForce,
)

_NS_PER_MS = 1_000_000
_BPS = Decimal(10_000)
_FEE_STEP = Decimal("0.00000001")
_MAX_LEVELS = 100  # an immediate order larger than this many quoted sizes stays unfilled


_CLOSING = (OrderEventKind.CANCEL_ACK, OrderEventKind.VENUE_REJECT, OrderEventKind.EXPIRE)


def _number(name: str) -> int:
    return int(name.rsplit("-", 1)[1])


class _Action(IntEnum):
    ARRIVE = 0
    CANCEL = 1
    EXPIRE = 2


@dataclass
class _VenueOrder:
    intent: OrderIntent
    remaining: Decimal
    rejected: bool
    arrival_ns: int
    working_since_ns: int | None = None
    done: bool = False
    last_report_ns: int = 0
    reports: list[ExecutionReport] = field(default_factory=list)


class SimVenue:
    def __init__(
        self, config: SimulatorConfig, instruments: Sequence[InstrumentSpec], rng: RngFactory
    ) -> None:
        self._config = config
        self._specs = {s.instrument_id: s for s in instruments}
        self._latency_rng = rng.stream("sim.latency")
        self._reject_rng = rng.stream("sim.reject")
        self._disconnect_rng = rng.stream("sim.disconnect")
        self._orders: dict[str, _VenueOrder] = {}
        self._working: dict[str, None] = {}
        self._quotes: dict[str, QuoteEvent] = {}
        self._consumed: dict[tuple[str, Side], Decimal] = {}
        self._actions: list[tuple[int, int, _Action, str]] = []
        self._outbox: list[tuple[int, int, ExecutionReport]] = []
        self._action_count = 0
        self._report_count = 0
        self._fill_count = 0
        self._hour: int | None = None
        self._outages: list[tuple[int, int]] = []
        self._resumed: list[str] = []

    @property
    def venue_names(self) -> frozenset[str]:
        return frozenset(s.venue for s in self._specs.values())

    def restore(self, orders: Sequence[Order], reports: Sequence[ExecutionReport]) -> None:
        """Rebuild the venue from what the core recorded. An order without a venue report was
        never accepted, so the venue does not know it. Give old quotes to on_market first."""
        by_order: dict[str, dict[str, ExecutionReport]] = {}
        for report in reports:
            if report.report_id.startswith("sim-r-"):
                by_order.setdefault(report.client_order_id, {})[report.report_id] = report
                self._report_count = max(self._report_count, _number(report.report_id))
                if report.fill is not None:
                    self._fill_count = max(self._fill_count, _number(report.fill.fill_id))
        for item in orders:
            intent = item.intent
            seen = list(by_order.get(intent.client_order_id, {}).values())
            if not seen:
                continue
            filled = sum((r.fill.quantity for r in seen if r.fill is not None), Decimal(0))
            order = _VenueOrder(intent, intent.quantity - filled, False, seen[0].ts_event)
            order.reports, order.last_report_ns = seen, seen[-1].ts_available
            order.done = order.remaining == 0 or any(r.kind in _CLOSING for r in seen)
            self._orders[intent.client_order_id] = order
            if order.done:
                continue
            if intent.time_in_force is TimeInForce.IOC:
                self._close(
                    order,
                    OrderEventKind.CANCEL_ACK,
                    order.last_report_ns,
                    "immediate order remainder",
                )
                continue
            self._working[intent.client_order_id] = None
            self._resumed.append(intent.client_order_id)
            if intent.ts_expire is not None:
                expire = max(order.last_report_ns, intent.ts_expire)
                self._schedule(expire, _Action.EXPIRE, intent.client_order_id)

    # Trader side

    def submit(self, intent: OrderIntent, now_ns: int) -> None:
        if intent.client_order_id in self._orders:
            return
        rejected = self._reject_rng.random() < self._config.reject_probability
        arrival = now_ns + self._latency()
        order = _VenueOrder(intent, intent.quantity, rejected, arrival)
        self._orders[intent.client_order_id] = order
        self._schedule(arrival, _Action.ARRIVE, intent.client_order_id)

    def cancel(self, client_order_id: str, now_ns: int) -> None:
        order = self._orders.get(client_order_id)
        if order is not None and not order.done:
            arrival = max(now_ns + self._latency(), order.arrival_ns)
            self._schedule(arrival, _Action.CANCEL, client_order_id)

    def advance(self, now_ns: int) -> None:
        """Carry out everything that is due, such as expiries."""
        self._run_until(now_ns)

    def due_reports(self, now_ns: int) -> tuple[ExecutionReport, ...]:
        self._run_until(now_ns)
        due = []
        while self._outbox and self._outbox[0][0] <= now_ns:
            due.append(heapq.heappop(self._outbox)[2])
        return tuple(due)

    def next_due_ns(self) -> int | None:
        times = [queue[0][0] for queue in (self._actions, self._outbox) if queue]
        return min(times, default=None)

    def known_reports(self, client_order_id: str) -> tuple[ExecutionReport, ...]:
        order = self._orders.get(client_order_id)
        return tuple(order.reports) if order is not None else ()

    def open_order_ids(self) -> frozenset[str]:
        return frozenset(self._working)

    def fills(self) -> tuple[Fill, ...]:
        """Every fill so far, in fill order."""
        found = [r.fill for o in self._orders.values() for r in o.reports if r.fill is not None]
        return tuple(sorted(found, key=lambda f: _number(f.fill_id)))

    # Market side

    def on_market(self, event: AnyMarketEvent) -> None:
        if event.origin is DataOrigin.BACKFILL:
            return  # a repaired minute is over, so nothing can fill in it any more
        self._run_until(event.ts_available)
        for client_order_id in self._resumed:  # nothing fills for the time the core was stopped
            self._orders[client_order_id].working_since_ns = event.ts_available
        self._resumed.clear()
        if isinstance(event, QuoteEvent):
            self._quotes[event.instrument_id] = event
            for side in Side:
                self._consumed.pop((event.instrument_id, side), None)
        elif isinstance(event, BarEvent) and event.status is BarStatus.TRADED:
            self._fill_resting(event)

    def _fill_resting(self, bar: BarEvent) -> None:
        assert bar.low is not None and bar.high is not None
        spec = self._specs[bar.instrument_id]
        with localcontext(Context(prec=MONEY_PRECISION)):
            budget = bar.volume * self._config.max_volume_participation
            for client_order_id in tuple(self._working):
                order = self._orders[client_order_id]
                intent, since = order.intent, order.working_since_ns
                if intent.instrument_id != bar.instrument_id or intent.limit_price is None:
                    continue
                if since is None or since > bar.ts_event - bar.interval_ns:
                    continue
                buying = intent.side is Side.BUY
                through = bar.low < intent.limit_price if buying else bar.high > intent.limit_price
                quantity = spec.round_quantity(min(order.remaining, budget))
                if through and quantity > 0:
                    budget -= quantity
                    self._fill(
                        order,
                        quantity,
                        intent.limit_price,
                        Liquidity.MAKER,
                        bar.ts_event,
                        bar.ts_available,
                    )

    # Venue internals

    def _run_until(self, now_ns: int) -> None:
        while self._actions and self._actions[0][0] <= now_ns:
            ts, _, action, client_order_id = heapq.heappop(self._actions)
            order = self._orders[client_order_id]
            if order.done:
                continue
            if action is _Action.ARRIVE:
                self._arrive(order, ts)
            elif action is _Action.CANCEL:
                self._close(order, OrderEventKind.CANCEL_ACK, ts, "cancelled on request")
            else:
                self._close(order, OrderEventKind.EXPIRE, ts, "time in force ended")

    def _arrive(self, order: _VenueOrder, ts: int) -> None:
        intent = order.intent
        quote = self._quotes.get(intent.instrument_id)
        if order.rejected or quote is None:
            reason = "simulated reject" if order.rejected else "no market"
            self._close(order, OrderEventKind.VENUE_REJECT, ts, reason)
            return
        self._report(order, OrderEventKind.ACK, ts, ts)
        order.working_since_ns = ts
        self._working[intent.client_order_id] = None
        with localcontext(Context(prec=MONEY_PRECISION)):
            self._take(order, quote, ts)
        if order.done:
            return
        if intent.time_in_force is TimeInForce.IOC:
            self._close(order, OrderEventKind.CANCEL_ACK, ts, "immediate order remainder")
        elif intent.ts_expire is not None:
            self._schedule(max(ts, intent.ts_expire), _Action.EXPIRE, intent.client_order_id)

    def _take(self, order: _VenueOrder, quote: QuoteEvent, ts: int) -> None:
        """Fill against the quote, one slippage step worse for each quoted size consumed."""
        intent, spec = order.intent, self._specs[order.intent.instrument_id]
        buying = intent.side is Side.BUY
        touch, size = (
            (quote.ask_price, quote.ask_quantity)
            if buying
            else (quote.bid_price, quote.bid_quantity)
        )
        key = (intent.instrument_id, intent.side)
        while size > 0 and not order.done:
            used = self._consumed.get(key, Decimal(0))
            level = int(used // size) + 1
            if level > _MAX_LEVELS:
                return
            slip = intent.side.sign * level * self._config.slippage_bps / _BPS
            steps = touch * (1 + slip) / spec.price_increment
            rounding = ROUND_CEILING if buying else ROUND_FLOOR
            price = steps.to_integral_value(rounding=rounding) * spec.price_increment
            limit = intent.limit_price
            if price <= 0 or (limit is not None and (price > limit if buying else price < limit)):
                return
            left = level * size - used
            quantity = spec.round_quantity(min(order.remaining, left))
            if quantity <= 0:  # less than one step: nothing to trade at this level
                self._consumed[key] = used + left
                continue
            self._consumed[key] = used + quantity
            self._fill(order, quantity, price, Liquidity.TAKER, ts, ts)

    def _fill(
        self,
        order: _VenueOrder,
        quantity: Decimal,
        price: Decimal,
        liquidity: Liquidity,
        ts: int,
        known_ns: int,
    ) -> None:
        intent, spec = order.intent, self._specs[order.intent.instrument_id]
        rate = spec.fees.maker_bps if liquidity is Liquidity.MAKER else spec.fees.taker_bps
        if spec.asset_class is AssetClass.PERP and intent.origin is OrderOrigin.FLATTEN:
            rate *= 2  # stands in for a liquidation fee, which we could not verify
        fee = (spec.notional(quantity, price) * rate / _BPS / _FEE_STEP).to_integral_value(
            rounding=ROUND_CEILING
        ) * _FEE_STEP
        order.remaining -= quantity
        full = order.remaining == 0
        self._fill_count += 1
        arrives = self._delivery(order, known_ns)
        fill = Fill(
            fill_id=f"sim-f-{self._fill_count}",
            client_order_id=intent.client_order_id,
            instrument_id=intent.instrument_id,
            side=intent.side,
            price=price,
            quantity=quantity,
            liquidity=liquidity,
            fee_asset="USD",
            fee_amount=fee,
            ts_event=ts,
            ts_available=arrives,
        )
        kind = OrderEventKind.FULL_FILL if full else OrderEventKind.PARTIAL_FILL
        self._send(order, kind, ts, arrives, "", fill)
        if full:
            self._finish(order)

    def _close(self, order: _VenueOrder, kind: OrderEventKind, ts: int, reason: str) -> None:
        self._report(order, kind, ts, ts, reason)
        self._finish(order)

    def _finish(self, order: _VenueOrder) -> None:
        order.done = True
        self._working.pop(order.intent.client_order_id, None)

    def _report(
        self, order: _VenueOrder, kind: OrderEventKind, ts: int, known_ns: int, reason: str = ""
    ) -> None:
        self._send(order, kind, ts, self._delivery(order, known_ns), reason, None)

    def _send(
        self,
        order: _VenueOrder,
        kind: OrderEventKind,
        ts: int,
        arrives: int,
        reason: str,
        fill: Fill | None,
    ) -> None:
        self._report_count += 1
        client_order_id = order.intent.client_order_id
        report = ExecutionReport(
            report_id=f"sim-r-{self._report_count}",
            client_order_id=client_order_id,
            kind=kind,
            venue_order_id=f"sim-{client_order_id}",
            fill=fill,
            reason=reason,
            ts_event=ts,
            ts_available=arrives,
        )
        order.last_report_ns = arrives
        order.reports.append(report)
        heapq.heappush(self._outbox, (arrives, self._report_count, report))

    def _delivery(self, order: _VenueOrder, created_ns: int) -> int:
        """Reports of one order keep their order. An outage delays them until it ends."""
        ready = created_ns
        for start, end in self._outages_at(created_ns):
            if start <= created_ns < end:
                ready = end
        return max(ready + self._latency(), order.last_report_ns)

    def _outages_at(self, ts: int) -> list[tuple[int, int]]:
        hour = ts // NS_PER_HOUR
        if self._hour is None:
            self._hour = hour - 1
        rng = self._disconnect_rng
        while self._hour < hour:
            self._hour += 1
            if rng.random() < self._config.disconnect_probability_per_hour:
                start = self._hour * NS_PER_HOUR + rng.randrange(NS_PER_HOUR)
                length = rng.randint(30 * NS_PER_SECOND, 120 * NS_PER_SECOND)
                self._outages.append((start, start + length))
        self._outages = [o for o in self._outages if o[1] > ts - NS_PER_HOUR]
        return self._outages

    def _latency(self) -> int:
        config = self._config
        return self._latency_rng.randint(
            config.latency_ms_min * _NS_PER_MS, config.latency_ms_max * _NS_PER_MS
        )

    def _schedule(self, ts: int, action: _Action, client_order_id: str) -> None:

        self._action_count += 1
        heapq.heappush(self._actions, (ts, self._action_count, action, client_order_id))
