"""Protocols implemented by other packages."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from decimal import Decimal
from typing import Protocol

from bot.types.base import Frozen, TsNs
from bot.types.instruments import InstrumentSpec
from bot.types.kernel import Wish
from bot.types.market import AnyMarketEvent, BarEvent, QuoteEvent
from bot.types.mode import ExecutionMode
from bot.types.orders import ExecutionReport, Fill, OrderIntent
from bot.types.portfolio import AccountSnapshot, TargetWeight
from bot.types.risk import KillSwitch, RiskDecision


class MarketDataSource(Protocol):
    """Live or historical data. Implementations emit FeedStatusEvent when health changes."""

    async def connect(self, instruments: Sequence[InstrumentSpec]) -> None: ...

    def events(self) -> AsyncIterator[AnyMarketEvent]: ...

    async def backfill(
        self, instrument: InstrumentSpec, start_ns: int, end_ns: int
    ) -> Sequence[BarEvent]:
        """Closed bars with start_ns < ts_event <= end_ns, oldest first."""
        ...

    def min_latency_ns(self) -> int | None:
        """Smallest raw receive time minus venue time in the last 60 seconds. Can be negative."""
        ...

    async def close(self) -> None: ...


class ExecutionAdapter(Protocol):
    """One venue. submit() and cancel() must be safe to repeat with the same client_order_id."""

    @property
    def mode(self) -> ExecutionMode: ...

    @property
    def venue(self) -> str: ...

    async def connect(self) -> None: ...

    async def submit(self, intent: OrderIntent) -> None:
        """Return after handing the order over. The outcome arrives through reports()."""
        ...

    async def cancel(self, client_order_id: str) -> None: ...

    def reports(self) -> AsyncIterator[ExecutionReport]: ...

    async def open_order_ids(self) -> frozenset[str]: ...

    async def lookup(self, client_order_id: str) -> tuple[ExecutionReport, ...]:
        """Reports that describe the venue's view of one order; empty if it does not know it."""
        ...

    async def fills_since(self, ts_ns: int) -> tuple[Fill, ...]: ...

    async def position_quantities(self) -> dict[str, Decimal]:
        """Signed quantity by instrument_id, without zero positions."""
        ...

    async def close(self) -> None: ...


class StrategyContext(Protocol):
    """Read-only view. It contains nothing with ts_available later than now_ns."""

    @property
    def now_ns(self) -> int: ...

    @property
    def account(self) -> AccountSnapshot: ...

    def instrument(self, instrument_id: str) -> InstrumentSpec: ...

    def bars(self, instrument_id: str, interval_ns: int, count: int) -> Sequence[BarEvent]:
        """The latest closed bars, oldest first. It can return fewer than count."""
        ...

    def quote(self, instrument_id: str) -> QuoteEvent | None: ...

    @property
    def wish(self) -> Wish | None:
        """The newest answer of a model of the lab, if one is used."""
        ...


class Strategy(Protocol):
    @property
    def strategy_id(self) -> str: ...

    @property
    def decision_interval_ns(self) -> int: ...

    def decide(self, context: StrategyContext) -> tuple[TargetWeight, ...]:
        """Pure function of the context: no I/O, clock reads or unseeded randomness."""
        ...


class RiskInputs(Frozen, frozen=True, kw_only=True):
    """Everything the risk engine may consider. Pending values include unfilled open orders."""

    now_ns: TsNs
    account: AccountSnapshot
    instrument: InstrumentSpec
    market_open: bool
    quote: QuoteEvent | None
    last_bar_available_ns: TsNs | None
    position_quantity: Decimal
    pending_buy_quantity: Decimal
    pending_sell_quantity: Decimal
    pending_gross_notional_usd: Decimal
    spendable_cash_usd: Decimal
    open_order_count: int
    orders_last_minute: int
    instrument_has_unknown_order: bool
    any_unknown_order: bool
    order_id_already_used: bool
    clock_drift_ns: int
    kill_switch: KillSwitch


class RiskEngine(Protocol):
    def evaluate(self, intent: OrderIntent, inputs: RiskInputs) -> RiskDecision:
        """Pure function. It runs every check and lists every failure."""
        ...
