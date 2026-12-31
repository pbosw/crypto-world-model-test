"""Cleans raw venue events before they reach the kernel. Trades leave here only as bars."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from statistics import median

from bot.kernel.bar_builder import MinuteBarBuilder
from bot.types.base import NS_PER_SECOND
from bot.types.instruments import InstrumentSpec
from bot.types.kernel import IncidentKind, Severity
from bot.types.market import AnyMarketEvent, FeedStatusEvent, QuoteEvent, TradeEvent

MAX_JUMP = Decimal("0.10")
CONFIRM_BAND = Decimal("0.02")
REMEMBERED_TRADE_IDS = 10_000


@dataclass(frozen=True)
class GateFinding:
    kind: IncidentKind
    severity: Severity
    instrument_id: str
    detail: str


@dataclass(frozen=True)
class GateResult:
    accepted: tuple[AnyMarketEvent, ...]
    findings: tuple[GateFinding, ...]


class _TickFilter[T]:
    """Holds a price that jumps too far until the next two prices confirm it."""

    def __init__(self) -> None:
        self._history: deque[Decimal] = deque(maxlen=5)
        self._held: list[tuple[Decimal, T]] = []

    def push(self, price: Decimal, item: T) -> tuple[list[T], list[Decimal]]:
        """Return accepted items in order and the prices that were rejected."""
        accepted: list[T] = []
        rejected: list[Decimal] = []
        queue = deque([(price, item)])
        while queue:
            tick = queue.popleft()
            if self._held:
                anchor = self._held[0][0]
                if abs(tick[0] - anchor) > anchor * CONFIRM_BAND:
                    rejected.append(anchor)
                    queue.extendleft(reversed([*self._held[1:], tick]))
                    self._held = []
                    continue
                self._held.append(tick)
                if len(self._held) == 3:
                    self._history.extend(p for p, _ in self._held)
                    accepted += [i for _, i in self._held]
                    self._held = []
                continue
            if self._history:
                reference = median(self._history)
                if abs(tick[0] - reference) > reference * MAX_JUMP:
                    self._held = [tick]
                    continue
            self._history.append(tick[0])
            accepted.append(tick[1])
        return accepted, rejected


@dataclass
class _State:
    builder: MinuteBarBuilder | None = None
    trades: _TickFilter[TradeEvent] = field(default_factory=_TickFilter)
    quotes: _TickFilter[QuoteEvent] = field(default_factory=_TickFilter)
    trade_ids: dict[str, None] = field(default_factory=dict)
    pending_quote: QuoteEvent | None = None
    last_quote_second: int = -1


class DataGate:
    def __init__(self, instruments: Sequence[InstrumentSpec]) -> None:
        self._states = {i: _State() for i in sorted(s.instrument_id for s in instruments)}

    def on_event(self, event: AnyMarketEvent) -> GateResult:
        state = self._states.get(event.instrument_id)
        if state is None:
            raise ValueError(f"{event.instrument_id} is not registered")
        if isinstance(event, TradeEvent):
            return self._on_trade(state, event)
        if isinstance(event, QuoteEvent):
            return self._on_quote(state, event)
        if isinstance(event, FeedStatusEvent):
            self._builder(state, event).on_feed_state(event.state, event.ts_event)
        return GateResult((event,), ())

    def on_time(self, now_ns: int) -> GateResult:
        accepted: list[AnyMarketEvent] = []
        for state in self._states.values():
            if state.builder is not None:
                accepted += state.builder.on_time(now_ns)
            quote = state.pending_quote
            if quote is not None and now_ns // NS_PER_SECOND > quote.ts_event // NS_PER_SECOND:
                accepted.append(self._emit_quote(state, quote))
        return GateResult(tuple(accepted), ())

    @staticmethod
    def _builder(state: _State, event: TradeEvent | FeedStatusEvent) -> MinuteBarBuilder:
        if state.builder is None:
            state.builder = MinuteBarBuilder(event.instrument_id, event.origin)
        return state.builder

    def _on_trade(self, state: _State, event: TradeEvent) -> GateResult:
        if event.venue_trade_id in state.trade_ids:
            return GateResult((), ())
        state.trade_ids[event.venue_trade_id] = None
        if len(state.trade_ids) > REMEMBERED_TRADE_IDS:
            del state.trade_ids[next(iter(state.trade_ids))]
        builder = self._builder(state, event)
        if builder.is_closed(event.ts_event):
            return GateResult((), (self._late(event),))
        trades, rejected = state.trades.push(event.price, event)
        findings = [self._bad_tick(event.instrument_id, "trade", p) for p in rejected]
        bars: list[AnyMarketEvent] = []
        for trade in trades:
            if builder.is_closed(trade.ts_event):  # it was held while its bar closed
                findings.append(self._late(trade))
            else:
                bars += builder.on_trade(trade)
        return GateResult(tuple(bars), tuple(findings))

    def _on_quote(self, state: _State, event: QuoteEvent) -> GateResult:
        quotes, rejected = state.quotes.push((event.bid_price + event.ask_price) / 2, event)
        accepted: list[AnyMarketEvent] = []
        for quote in quotes:
            second = quote.ts_event // NS_PER_SECOND
            if second <= state.last_quote_second:
                continue
            pending = state.pending_quote
            if pending is not None:
                if quote.ts_event < pending.ts_event:
                    continue
                if second > pending.ts_event // NS_PER_SECOND:
                    accepted.append(self._emit_quote(state, pending))
            state.pending_quote = quote
        findings = [self._bad_tick(event.instrument_id, "quote", p) for p in rejected]
        return GateResult(tuple(accepted), tuple(findings))

    @staticmethod
    def _emit_quote(state: _State, quote: QuoteEvent) -> QuoteEvent:
        state.pending_quote = None
        state.last_quote_second = quote.ts_event // NS_PER_SECOND
        return quote

    @staticmethod
    def _late(trade: TradeEvent) -> GateFinding:
        return GateFinding(
            IncidentKind.DATA_GAP,
            Severity.WARNING,
            trade.instrument_id,
            f"trade {trade.venue_trade_id} arrived after its bar closed",
        )

    @staticmethod
    def _bad_tick(instrument_id: str, source: str, price: Decimal) -> GateFinding:
        return GateFinding(
            IncidentKind.BAD_TICK,
            Severity.WARNING,
            instrument_id,
            f"unconfirmed {source} price {price}",
        )
