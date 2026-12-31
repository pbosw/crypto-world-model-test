"""The synchronous trading kernel. The same inputs always give the same effects and state."""

from __future__ import annotations

import hashlib
from collections import deque
from collections.abc import Sequence
from datetime import UTC, datetime
from decimal import ROUND_CEILING, ROUND_FLOOR, Context, Decimal, localcontext

from msgspec.structs import replace

from bot.kernel.accounting import SpotAccount, SpotAccountState
from bot.kernel.changes import (
    DayAnchor,
    KernelChanges,
    KillEventRecord,
    OrderEventRecord,
)
from bot.kernel.context import BarStore, KernelContext
from bot.kernel.order_manager import MONEY_PRECISION, OrderManager, OrderManagerState
from bot.kernel.perp_accounting import PerpAccount, PerpState
from bot.kernel.portfolio_construction import (
    MIN_RETURNS,
    UNSCALED_STRATEGY,
    PortfolioResult,
    construct,
)
from bot.kernel.sizing import buy_room, is_dust, perp_room, slice_quantity
from bot.types.base import (
    NS_PER_DAY,
    NS_PER_HOUR,
    NS_PER_MINUTE,
    NS_PER_SECOND,
    Frozen,
    decode,
    encode,
    require,
)
from bot.types.config import AppConfig, OrderStyle
from bot.types.determinism import make_client_order_id
from bot.types.instruments import AssetClass, CalendarId, InstrumentSpec
from bot.types.interfaces import RiskEngine, RiskInputs, Strategy
from bot.types.kernel import (
    AnyKernelEffect,
    AnyKernelInput,
    CancelEffect,
    CommandInput,
    IncidentEffect,
    IncidentKind,
    MarketInput,
    ReportInput,
    Severity,
    SubmitEffect,
    TimerInput,
    Wish,
    WishInput,
)
from bot.types.market import (
    AnyMarketEvent,
    BarEvent,
    BarStatus,
    FeedState,
    FeedStatusEvent,
    FundingEvent,
    QuoteEvent,
)
from bot.types.orders import (
    TERMINAL_STATES,
    ExecutionReport,
    InvalidTransition,
    Order,
    OrderEventKind,
    OrderIntent,
    OrderOrigin,
    OrderState,
    OrderType,
    Side,
    TimeInForce,
)
from bot.types.portfolio import AccountSnapshot
from bot.types.risk import (
    KillCommand,
    KillCommandRefused,
    KillState,
    KillSwitch,
    KillTrigger,
    RiskReason,
    apply_command,
    apply_trigger,
)

DECISION_DELAY_NS = 5 * NS_PER_SECOND
DECISION_TIMEOUT_NS = 120 * NS_PER_SECOND  # after this a decision only lowers positions
LATE_DECISION_NS = 6 * NS_PER_HOUR  # after this it uses only the instruments that are known
EXPIRY_GRACE_NS = 5 * NS_PER_SECOND  # the venue expires orders; we cancel only if it does not
FLATTEN_RETRY_NS = 10 * NS_PER_SECOND
KEPT_EXTRA_BARS = 3
LATE = "decision"  # the name of an alarm
MAX_MARGIN_AT_LEVERAGE = Decimal("0.60")
_ZERO = Decimal(0)
_CANCELLABLE = (OrderState.SUBMITTED, OrderState.ACKNOWLEDGED, OrderState.PARTIALLY_FILLED)


class PendingSlice(Frozen, frozen=True, kw_only=True, omit_defaults=True):
    """An order we still want to send. It waits for a fresh quote and for the order rate."""

    instrument_id: str
    side: Side
    quantity: Decimal
    order_type: OrderType
    leg: int
    ts_boundary: int
    ts_decision: int
    decision_price: Decimal
    opens: bool = False  # perps only: adds to a position, so it waits for the close


class FollowUp(Frozen, frozen=True, kw_only=True):
    """A resting limit order whose remainder becomes a market order when it expires."""

    client_order_id: str
    leg: int
    ts_boundary: int
    expiry_requested: bool = False


class BarStoreState(Frozen, frozen=True, kw_only=True):
    instrument_id: str
    bars: tuple[BarEvent, ...]
    last_close: int
    last_available_ns: int | None


class KernelState(Frozen, frozen=True, kw_only=True, omit_defaults=True):
    start_ns: int
    seq: int | None
    now_ns: int
    orders: OrderManagerState
    event_numbers: tuple[tuple[str, int], ...]
    account: SpotAccountState
    kill_switch: KillSwitch
    quotes: tuple[QuoteEvent, ...]
    bars: tuple[BarStoreState, ...]
    feeds: tuple[tuple[str, FeedState], ...]
    submit_times: tuple[int, ...]
    slices: tuple[PendingSlice, ...]
    follow_ups: tuple[FollowUp, ...]
    alarms: tuple[str, ...]
    clock_drift_ns: int
    utc_day: int | None
    snapshot_minute: int
    decided_boundary: int
    perp: PerpState | None = None  # left out for spot, so its state and hash stay the same
    day_waits: bool = False
    cancelling: tuple[str, ...] = ()
    wish: Wish | None = None  # left out if no model of the lab is used


class TradingKernel:
    def __init__(
        self,
        config: AppConfig,
        instruments: Sequence[InstrumentSpec],
        strategy: Strategy,
        risk: RiskEngine,
        start_ns: int,
    ) -> None:
        self._config = config
        self._specs = {s.instrument_id: s for s in instruments}
        missing = [i for i in config.strategy.instruments if i not in self._specs]
        require(not missing, f"no specification for {', '.join(missing)}")
        self._strategy = strategy
        self._risk = risk
        self._bar_ns = config.strategy.bar_interval_minutes * NS_PER_MINUTE
        self._start_ns = start_ns
        self._seq: int | None = None
        self._now = start_ns
        self._orders = OrderManager()
        self._event_numbers: dict[str, int] = {}
        perps = [s for s in instruments if s.asset_class is AssetClass.PERP]
        require(len(perps) in (0, len(instruments)), "an account holds either spot or perps")
        cash = config.account.initial_cash_usd
        self._perps = PerpAccount(cash, start_ns, perps) if perps else None
        self._account = self._perps or SpotAccount(cash, start_ns)
        leverage, fall = config.risk.max_perp_gross_leverage, config.risk.max_total_drawdown
        for spec in perps:
            assert spec.perp is not None
            margin = spec.perp.maintenance_margin_rate
            # A short grows while it loses: after this fall it is worth leverage + fall accounts of
            # the peak. The margin for that must still be there, so that the halt comes first.
            require(
                margin * leverage <= MAX_MARGIN_AT_LEVERAGE
                and margin * (leverage + fall) < 1 - fall,
                f"{spec.instrument_id}: liquidation would come too close at the allowed leverage",
            )
        history = config.strategy
        if history.strategy_id not in (UNSCALED_STRATEGY, "cash"):
            # Late in the day the oldest day is cut off, so shorter bars need almost a day extra.
            kept = (history.lookback_bars + KEPT_EXTRA_BARS + 1) * self._bar_ns
            days = history.lookback_bars * self._bar_ns // NS_PER_DAY
            require(
                days >= MIN_RETURNS and kept >= (MIN_RETURNS + 2) * NS_PER_DAY,
                f"lookback_bars is too short for {MIN_RETURNS} daily returns, so every weight"
                " would be zero",
            )
        self._switch = KillSwitch()
        self._quotes: dict[str, QuoteEvent] = {}
        self._bars = {
            i: BarStore(self._bar_ns, config.strategy.lookback_bars + KEPT_EXTRA_BARS)
            for i in sorted(self._specs)
        }
        self._feeds: dict[str, FeedState] = {}
        self._submit_times: deque[int] = deque()
        self._slices: list[PendingSlice] = []
        self._follow_ups: dict[str, FollowUp] = {}
        self._alarms: dict[str, None] = {}
        self._drift = 0
        self._utc_day: int | None = None
        self._day_waits = False  # the daily loss still counts from the day before
        self._cancelling: dict[str, None] = {}  # cancels to repeat once an order is found again
        self._snapshot_minute = -1
        interval = strategy.decision_interval_ns
        self._decided = start_ns // interval * interval
        self._wish: Wish | None = None
        self._waits = bool(getattr(strategy, "waits_for_wish", False))
        if self._waits:  # its answer for the last day comes later, and still counts
            self._decided -= interval
        self._effects: list[AnyKernelEffect] = []
        self._touched: dict[str, Order] = {}
        self._changes = KernelChanges()
        self._portfolio: PortfolioResult | None = None

    # Public interface

    def handle(self, item: AnyKernelInput) -> tuple[AnyKernelEffect, ...]:
        if self._seq is not None and item.seq != self._seq + 1:
            raise RuntimeError(f"input {item.seq} does not follow {self._seq}")
        if item.ts < self._now:
            raise RuntimeError("input time went backwards")
        self._seq, self._now, self._effects = item.seq, item.ts, []
        with localcontext(Context(prec=MONEY_PRECISION)):
            if isinstance(item, MarketInput):
                self._on_market(item.event)
            elif isinstance(item, ReportInput):
                self._on_report(item.report)
            elif isinstance(item, CommandInput):
                self._on_command(item)
            elif isinstance(item, WishInput):
                self._wish = item.wish
                self._decide()
            else:
                self._on_timer(item)
        return tuple(self._effects)

    def take_changes(self) -> KernelChanges:
        """Everything that changed since the last call."""
        changes = replace(self._changes, orders=tuple(self._touched.values()))
        self._changes, self._touched = KernelChanges(), {}
        return changes

    def take_portfolio(self) -> PortfolioResult | None:
        """For the log only: how the last decision was scaled. It is not part of the state."""
        result, self._portfolio = self._portfolio, None
        return result

    def snapshot(self) -> AccountSnapshot:
        """Read-only: looking at the account must not change what replay would compute."""
        return self._account.mark(self._mids(), self._now, record_peak=False)

    def held_weights(self) -> tuple[tuple[str, Decimal], ...]:
        """For the log only: signed position value as a share of equity."""
        account, mids = self.snapshot(), self._mids()
        return tuple(
            (
                p.instrument_id,
                self._specs[p.instrument_id].multiplier
                * p.quantity
                * mids[p.instrument_id]
                / account.equity_usd,
            )
            for p in account.positions
            if p.quantity and account.equity_usd > 0
        )

    def orders(self) -> tuple[Order, ...]:
        return self._orders.all_orders()

    def order(self, client_order_id: str) -> Order | None:
        return self._orders.get(client_order_id)

    def open_orders(self) -> tuple[Order, ...]:
        return self._orders.open_orders()

    @property
    def kill_switch(self) -> KillSwitch:
        return self._switch

    @property
    def instruments(self) -> tuple[InstrumentSpec, ...]:
        return tuple(self._specs.values())

    def bar_store(self, instrument_id: str) -> BarStore:
        """For reading only: the shell uses it to find out which bars are absent."""
        return self._bars[instrument_id]

    @property
    def last_seq(self) -> int | None:
        return self._seq

    @property
    def now_ns(self) -> int:
        return self._now

    def quote_is_old(self, instrument_id: str) -> bool:
        return f"quote:{instrument_id}" in self._alarms

    def export_state(self) -> bytes:
        return encode(
            KernelState(
                start_ns=self._start_ns,
                seq=self._seq,
                now_ns=self._now,
                orders=self._orders.export(),
                event_numbers=tuple(sorted(self._event_numbers.items())),
                account=self._account.export(),
                kill_switch=self._switch,
                quotes=tuple(q for _, q in sorted(self._quotes.items())),
                bars=tuple(
                    BarStoreState(
                        instrument_id=i,
                        bars=b.export(),
                        last_close=b.last_close,
                        last_available_ns=b.last_available_ns,
                    )
                    for i, b in self._bars.items()
                ),
                feeds=tuple(sorted(self._feeds.items())),
                submit_times=tuple(self._submit_times),
                slices=tuple(self._slices),
                follow_ups=tuple(self._follow_ups.values()),
                alarms=tuple(sorted(self._alarms)),
                clock_drift_ns=self._drift,
                utc_day=self._utc_day,
                snapshot_minute=self._snapshot_minute,
                decided_boundary=self._decided,
                day_waits=self._day_waits,
                cancelling=tuple(self._cancelling),
                wish=self._wish,
                perp=self._perps.export_perp() if self._perps is not None else None,
            )
        )

    def import_state(self, data: bytes) -> None:
        state = decode(data, KernelState)
        known = {b.instrument_id for b in state.bars}
        same = known <= set(self._specs) if self._waits else known == set(self._specs)
        require(same, "instruments differ")  # for a model, new coins of the exchange can be added
        self._start_ns, self._seq, self._now = state.start_ns, state.seq, state.now_ns
        self._orders.restore(state.orders)
        self._event_numbers = dict(state.event_numbers)
        self._account.restore(state.account)
        require((state.perp is None) == (self._perps is None), "the state is of another account")
        if self._perps is not None and state.perp is not None:
            self._perps.restore_perp(state.perp)
        self._switch = state.kill_switch
        self._quotes = {q.instrument_id: q for q in state.quotes}
        for item in state.bars:
            self._bars[item.instrument_id].restore(
                item.bars, item.last_close, item.last_available_ns
            )
        self._feeds = dict(state.feeds)
        self._submit_times = deque(state.submit_times)
        self._slices = list(state.slices)
        self._follow_ups = {f.client_order_id: f for f in state.follow_ups}
        self._alarms = dict.fromkeys(state.alarms)
        self._drift = state.clock_drift_ns
        self._utc_day = state.utc_day
        self._snapshot_minute = state.snapshot_minute
        self._decided = state.decided_boundary
        self._day_waits = state.day_waits
        self._cancelling = dict.fromkeys(state.cancelling)
        self._wish = state.wish
        self._changes, self._touched, self._effects = KernelChanges(), {}, []

    def state_sha256(self) -> str:
        return hashlib.sha256(self.export_state()).hexdigest()

    # Input handlers

    def _on_market(self, event: AnyMarketEvent) -> None:
        if event.ts_available > self._now:
            raise RuntimeError("market event is not available yet")
        instrument_id = event.instrument_id
        require(instrument_id in self._specs, f"{instrument_id} is not registered")
        if isinstance(event, QuoteEvent):
            old = self._quotes.get(instrument_id)
            if old is None or event.ts_event >= old.ts_event:
                self._quotes[instrument_id] = event
        elif isinstance(event, BarEvent):
            self._bars[instrument_id].add(event)
        elif isinstance(event, FundingEvent) and self._perps is not None:
            self._perps.add_funding(event)
        elif isinstance(event, FeedStatusEvent):
            before = self._feeds.get(instrument_id)
            self._feeds[instrument_id] = event.state
            if event.state not in (before, FeedState.HEALTHY):
                maintenance = event.state is FeedState.MAINTENANCE
                self._incident(
                    IncidentKind.VENUE_MAINTENANCE if maintenance else IncidentKind.STALE_FEED,
                    Severity.WARNING,
                    f"{instrument_id} feed is {event.state.value}: {event.detail}",
                )

    def _on_report(self, report: ExecutionReport) -> None:
        before = self._orders.get(report.client_order_id)
        try:
            order, fill = self._orders.apply_report(report)
            if before is None or order is before:
                return  # repeated delivery
            kind = report.kind
            if fill is not None:
                filled = order.state is OrderState.FILLED
                kind = OrderEventKind.FULL_FILL if filled else OrderEventKind.PARTIAL_FILL
            self._record_event(before, order, kind)
            if fill is not None:
                txns = self._account.apply_fill(fill, self._specs[fill.instrument_id])
                self._changes = replace(
                    self._changes,
                    fills=(*self._changes.fills, fill),
                    ledger_txns=(*self._changes.ledger_txns, *txns),
                    snapshot=self._mark(),
                )
        except (InvalidTransition, ValueError) as error:
            detail = f"order {report.client_order_id}: {error}"
            self._incident(IncidentKind.LEDGER_MISMATCH, Severity.CRITICAL, detail)
            self._trigger(KillTrigger.LEDGER_MISMATCH)
            self._cancel_everything()
            return
        self._repeat_cancel(before, order)
        if order.state is OrderState.UNKNOWN and before.state is not OrderState.UNKNOWN:
            self._incident(
                IncidentKind.ORDER_UNKNOWN,
                Severity.WARNING,
                f"order {report.client_order_id} has no confirmed state",
            )
        self._follow_up(order)
        self._send_slices()

    def _on_command(self, item: CommandInput) -> None:
        command = item.command
        try:
            after = apply_command(self._switch, command)
        except KillCommandRefused as refused:
            self._incident(
                IncidentKind.KILL_STATE_CHANGE,
                Severity.WARNING,
                f"{command.value} from {item.operator} refused: {refused}",
            )
            return
        if command in (KillCommand.CANCEL_ALL, KillCommand.FLATTEN_ALL):
            self._cancel_everything()
        if command is KillCommand.RESET_HALT:
            self._account.reset_peak(self._mark().equity_usd)
        if command is KillCommand.RESUME and self._perps is not None:
            hours = self._perps.accept_missing_funding()
            if hours:
                detail = f"funding of {len(hours)} hours stays unknown, accepted by {item.operator}"
                self._incident(IncidentKind.DATA_GAP, Severity.WARNING, detail)
        self._set_switch(after, command.value, f"by {item.operator}: {item.reason}")

    def _on_timer(self, item: TimerInput) -> None:
        self._drift = item.clock_drift_ns
        while self._submit_times and self._submit_times[0] <= self._now - NS_PER_MINUTE:
            self._submit_times.popleft()
        self._settle_funding()
        account = self._mark_day()
        self._check_losses(account)
        self._check_margin(account)
        self._check_staleness()
        self._expire_orders()
        self._progress_flatten()
        self._decide()
        self._send_slices()

    # Timer steps

    def _mark_day(self) -> AccountSnapshot:
        account = self._mark()
        day = self._now // NS_PER_DAY
        if day != self._utc_day:
            if self._utc_day is None:
                opening = self._account.opening_txn(self._config.account.account_id)
                if opening is not None:
                    self._changes = replace(
                        self._changes, ledger_txns=(*self._changes.ledger_txns, opening)
                    )
            self._utc_day, self._day_waits = day, True
            anchor = DayAnchor(
                utc_date=datetime.fromtimestamp(self._now // NS_PER_SECOND, UTC).date().isoformat(),
                start_equity_usd=account.equity_usd,
                recorded_ns=self._now,
            )
            self._changes = replace(self._changes, day_anchor=anchor)
        # The anchor is a record. The loss limit starts again only from prices that are known.
        if self._day_waits and self._held_quotes_within(self._config.risk.max_quote_age_ns):
            self._day_waits = False
            self._account.start_utc_day(account.equity_usd)
            account = self._mark()
            self._trigger(KillTrigger.UTC_DAY_ROLLOVER)
        minute = self._now // NS_PER_MINUTE
        if minute != self._snapshot_minute:
            self._snapshot_minute = minute
            self._changes = replace(self._changes, snapshot=account)
        return account

    def _check_losses(self, account: AccountSnapshot) -> None:
        limits, switch = self._config.risk, self._switch
        if account.daily_loss >= limits.max_daily_loss and not switch.paused_by_daily_loss:
            self._trigger(KillTrigger.DAILY_LOSS)
            for order in self._orders.open_orders():
                if not order.intent.reduce_only:
                    self._cancel(order)
        flattening = switch.state is KillState.FLATTENING and switch.halt_after_flatten
        if (
            account.total_drawdown >= limits.max_total_drawdown
            and switch.state is not KillState.HALTED
            and not flattening
        ):
            self._cancel_everything()
            self._trigger(KillTrigger.TOTAL_DRAWDOWN)

    def _settle_funding(self) -> None:
        if self._perps is None:
            return
        txns = self._perps.settle_funding(self._now)
        if txns:
            self._changes = replace(
                self._changes,
                ledger_txns=(*self._changes.ledger_txns, *txns),
                snapshot=self._mark(),
            )
        missing = {f"funding:{i}:{ts}": (i, ts) for i, ts in self._perps.missing_funding}
        for name in [a for a in self._alarms if a.startswith("funding:") and a not in missing]:
            del self._alarms[name]
        for name, (instrument_id, ts) in missing.items():
            hour = datetime.fromtimestamp(ts // NS_PER_SECOND, UTC).isoformat()
            detail = f"no funding rate for {instrument_id} at {hour}, so no new exposure"
            self._alarm(name, True, IncidentKind.DATA_GAP, detail)

    def _check_margin(self, account: AccountSnapshot) -> None:
        """Too little margin ends like the largest drawdown: everything is closed, then a halt."""
        if self._perps is None or self._switch.state is KillState.HALTED:
            return
        needed = self._perps.maintenance_margin_usd(self._mids())
        short = needed > 0 and account.equity_usd < needed
        if short and "margin" not in self._alarms:
            detail = f"equity {account.equity_usd:.2f} USD is below the margin of {needed:.2f} USD"
            self._incident(IncidentKind.RISK_REJECTION, Severity.CRITICAL, detail)
            self._alarms["margin"] = None
            self._cancel_everything()
            self._trigger(KillTrigger.TOTAL_DRAWDOWN)
        elif not short:
            self._alarms.pop("margin", None)

    def _check_staleness(self) -> None:
        limits = self._config.risk
        for instrument_id in self._config.strategy.instruments:
            quote = self._quotes.get(instrument_id)
            since = quote.ts_available if quote is not None else self._start_ns
            self._alarm(
                f"quote:{instrument_id}",
                self._now - since > limits.max_quote_age_ns,
                IncidentKind.STALE_FEED,
                f"no fresh quote for {instrument_id}",
            )
        self._alarm(
            "drift",
            abs(self._drift) > limits.max_clock_drift_ns,
            IncidentKind.CLOCK_DRIFT,
            f"clock drift is {self._drift} ns",
        )

    def _expire_orders(self) -> None:
        for order in self._orders.open_orders():
            expire = order.intent.ts_expire
            if (
                expire is not None
                and self._now >= expire + EXPIRY_GRACE_NS
                and order.state in _CANCELLABLE
            ):
                follow = self._follow_ups.get(order.intent.client_order_id)
                if follow is not None:
                    self._follow_ups[follow.client_order_id] = replace(
                        follow, expiry_requested=True
                    )
                self._cancel(order)

    def _progress_flatten(self) -> None:
        if self._switch.state is not KillState.FLATTENING:
            return
        busy = {o.intent.instrument_id for o in self._orders.open_orders()}
        remaining = bool(busy)
        for leg, instrument_id in enumerate(sorted(self._specs)):
            quantity = self._account.quantity(instrument_id)
            quote = self._quotes.get(instrument_id)
            if quantity == 0 or quote is None or instrument_id in busy:
                continue
            price = quote.bid_price if quantity > 0 else quote.ask_price
            # The step can have grown since we bought. What is left below one step needs a person.
            sellable = self._specs[instrument_id].round_quantity(abs(quantity))
            if sellable != abs(quantity):
                self._alarm(
                    f"rest:{instrument_id}",
                    True,
                    IncidentKind.RISK_REJECTION,
                    f"{abs(quantity) - sellable:f} {instrument_id} is less than one step, so it"
                    " cannot be closed",
                )
            if is_dust(sellable, price, self._specs[instrument_id]):
                continue
            remaining = True
            if self._is_fresh(quote) and not self._just_refused(instrument_id):
                self._place(
                    instrument_id,
                    Side.SELL if quantity > 0 else Side.BUY,
                    sellable,
                    OrderType.MARKET,
                    OrderOrigin.FLATTEN,
                    self._order_id("flatten", instrument_id, self._now, leg),
                    self._now,
                    _mid(quote),
                )
        if not remaining:
            self._trigger(KillTrigger.FLATTEN_COMPLETE)

    def _just_refused(self, instrument_id: str) -> bool:
        """What was refused a second ago will be refused now too."""
        return any(
            o.state is OrderState.REJECTED
            and o.intent.origin is OrderOrigin.FLATTEN
            and o.intent.instrument_id == instrument_id
            and self._now - o.ts_updated < FLATTEN_RETRY_NS
            for o in self._orders.all_orders()
        )

    def _decide(self) -> None:
        interval = self._strategy.decision_interval_ns
        latest = (self._now - DECISION_DELAY_NS) // interval * interval
        if latest <= self._decided or self._switch.state not in (
            KillState.RUNNING,
            KillState.PAUSED,
        ):
            return
        if self._decided + interval < latest:
            self._decided = latest - interval
            self._incident(
                IncidentKind.DATA_GAP, Severity.WARNING, "earlier decisions were skipped"
            )
        if self._waits:
            if self._wish is None or self._wish.boundary != latest:
                late = self._now >= latest + LATE_DECISION_NS
                detail = "the model has not answered for this day yet, so nothing is traded"
                self._alarm(LATE, late, IncidentKind.DATA_GAP, detail)
                return
            self._decided = latest
            self._alarms.pop(LATE, None)
            self._plan_known(latest)
            return
        problem = self._history_problem(latest)
        if problem is None:
            late = self._can_be_late and self._now >= latest + DECISION_TIMEOUT_NS
            self._decided = latest
            self._alarms.pop(LATE, None)
            self._plan(latest, only_lower=late)
        elif self._can_be_late and self._now < latest + LATE_DECISION_NS:
            if self._now >= latest + DECISION_TIMEOUT_NS:
                detail = f"decision is late: {problem} bars. It can still sell, but not buy"
                self._alarm(LATE, True, IncidentKind.DATA_GAP, detail)
        elif (
            # A lost minute can still be repaired. Waiting for it is no use if the next decision
            # comes before the time limit.
            (problem == "missing" and interval <= DECISION_TIMEOUT_NS)
            or self._now >= latest + DECISION_TIMEOUT_NS
        ):
            self._decided = latest
            if getattr(self._strategy, "partial_history", False):
                self._plan_known(latest)
                return
            self._incident(
                IncidentKind.DATA_GAP, Severity.WARNING, f"decision skipped: {problem} bars"
            )
            if self._can_be_late:  # one unknown instrument must not hold the others
                self._plan(latest, only_lower=True)

    def wish_due(self, now_ns: int) -> int | None:
        """The close of the day for which a model still has to answer."""
        interval = self._strategy.decision_interval_ns
        latest = (now_ns - DECISION_DELAY_NS) // interval * interval
        answered = self._wish is not None and self._wish.boundary >= latest
        return latest if self._waits and not answered else None

    @property
    def _can_be_late(self) -> bool:
        """A daily decision that is lost costs a day. A strategy that leaves out instruments
        without a history by itself never waits."""
        daily = self._strategy.decision_interval_ns >= NS_PER_DAY
        return daily and not getattr(self._strategy, "partial_history", False)

    @property
    def decision_is_late(self) -> bool:
        return LATE in self._alarms

    def _plan_known(self, boundary: int) -> None:
        """For a strategy that leaves out instruments without a full history by itself. Such an
        instrument gets no target, so a position in it stays as it is, and that is reported."""
        names = self._config.strategy.instruments
        lost = [i for i in names if self._account.quantity(i) and self._incomplete(i, boundary)]
        if lost:
            detail = f"no decision for {', '.join(lost)}: absent bars"
            self._incident(IncidentKind.DATA_GAP, Severity.WARNING, detail)
        self._plan(boundary)

    def _history_problem(self, boundary: int) -> str | None:
        found = {self._incomplete(i, boundary) for i in self._config.strategy.instruments}
        return "missing" if "missing" in found else "absent" if "absent" in found else None

    def _incomplete(self, instrument_id: str, boundary: int) -> str | None:
        count = self._config.strategy.lookback_bars + 1
        bars = self._bars[instrument_id].latest(self._bar_ns, count, self._now)
        due = boundary // self._bar_ns * self._bar_ns
        if any(b.status is BarStatus.MISSING for b in bars):
            return "missing"
        absent = len(bars) < count or bars[-1].ts_event < due or instrument_id not in self._quotes
        return "absent" if absent else None

    # Decisions and orders

    def _plan(self, boundary: int, *, only_lower: bool = False) -> None:
        account = self._mark()
        context = KernelContext(
            self._now,
            account,
            self._specs,
            self._bars,
            self._quotes,
            self._wish,
        )
        result = construct(
            self._strategy.decide(context),
            self._daily_closes(),
            self._config.strategy,
            gross_cap=self._leverage * Decimal("0.99"),
        )
        self._portfolio = result
        weights = {t.instrument_id: t.weight for t in result.targets}
        if only_lower:
            weights = {i: w for i, w in weights.items() if i in self._quotes}
        busy = {o.intent.instrument_id for o in self._orders.open_orders()}
        config, planned = self._config, []
        for instrument_id, weight in sorted(weights.items()):
            require(instrument_id in config.strategy.instruments, "target is not configured")
            if instrument_id in busy or account.equity_usd <= 0:
                continue
            spec, quote = self._specs[instrument_id], self._quotes[instrument_id]
            position, mid = self._account.quantity(instrument_id), _mid(quote)
            if self._perps is not None:
                planned += self._plan_perp(spec, quote, weight, account.equity_usd, boundary)
                continue
            gap = weight - spec.notional(position, mid) / account.equity_usd
            closing = weight == 0 and position > 0
            small = abs(gap) < config.strategy.rebalance_threshold
            # The threshold saves fees on small corrections. A new position is not a correction.
            opening = weight > 0 and is_dust(position, mid, spec)
            if gap == 0 or (small and not closing and not opening):
                continue
            wanted = abs(gap) * account.equity_usd / spec.notional(Decimal(1), mid)
            side = Side.BUY if gap > 0 else Side.SELL
            quantity = position if closing else spec.round_quantity(wanted)
            price = spec.round_price(quote.bid_price if gap > 0 else quote.ask_price)
            pieces = slice_quantity(quantity, price, spec, config.risk.max_order_notional_usd)
            planned += [
                PendingSlice(
                    instrument_id=instrument_id,
                    side=side,
                    quantity=piece,
                    order_type=self._first_order,
                    leg=2 * index,
                    ts_boundary=boundary,
                    ts_decision=self._now,
                    decision_price=mid,
                )
                for index, piece in enumerate(pieces)
            ]
        # What closes a position goes first, because it frees cash or margin.
        perps = self._perps is not None
        if only_lower:
            planned = [s for s in planned if not self._adds(s)]
        self._slices = sorted(planned, key=lambda s: s.opens if perps else s.side is Side.BUY)

    def _plan_perp(
        self, spec: InstrumentSpec, quote: QuoteEvent, weight: Decimal, equity: Decimal, ts: int
    ) -> list[PendingSlice]:
        """Whole contracts, rounded toward zero. A turnaround closes first and then opens."""
        held, mid = self._account.quantity(spec.instrument_id), _mid(quote)
        unit = spec.notional(Decimal(1), mid)
        target = spec.round_quantity(weight * equity / unit)
        gap = weight - held * unit / equity
        turns = (held == 0) != (weight == 0) or held * weight < 0  # opens, closes or turns around
        if abs(gap) < self._config.strategy.rebalance_threshold and not turns:
            return []
        change = target - held
        side = Side.BUY if change > 0 else Side.SELL
        closes = min(abs(change), abs(held)) if change * held < 0 else _ZERO
        price = spec.round_price(quote.bid_price if side is Side.BUY else quote.ask_price)
        planned: list[PendingSlice] = []
        for quantity, opens in ((closes, False), (abs(change) - closes, True)):
            pieces = slice_quantity(quantity, price, spec, self._config.risk.max_order_notional_usd)
            for piece in pieces:
                planned.append(
                    PendingSlice(
                        instrument_id=spec.instrument_id,
                        side=side,
                        quantity=piece,
                        order_type=self._first_order,
                        leg=2 * len(planned),
                        ts_boundary=ts,
                        ts_decision=self._now,
                        decision_price=mid,
                        opens=opens,
                    )
                )
        return planned

    @property
    def _leverage(self) -> Decimal:
        limits = self._config.risk
        spot = self._perps is None
        return limits.max_spot_gross_leverage if spot else limits.max_perp_gross_leverage

    def _daily_closes(self) -> dict[str, list[Decimal]]:
        """The unbroken days up to now within the lookback period, plus the one before."""
        days = self._config.strategy.lookback_bars * self._bar_ns // NS_PER_DAY
        closes: dict[str, list[Decimal]] = {}
        for instrument_id in self._config.strategy.instruments:
            found = closes[instrument_id] = []
            for bar in self._bars[instrument_id].latest(NS_PER_DAY, days + 1, self._now):
                if bar.close is None:
                    found.clear()
                else:
                    found.append(bar.close)
        return closes

    @property
    def _first_order(self) -> OrderType:
        at_once = self._config.strategy.order_style is OrderStyle.MARKET
        return OrderType.MARKET if at_once else OrderType.LIMIT

    def _follow_up(self, order: Order) -> None:
        if order.state not in (OrderState.EXPIRED, OrderState.CANCELLED, OrderState.FILLED):
            return
        intent = order.intent
        follow = self._follow_ups.pop(intent.client_order_id, None)
        if follow is None or order.remaining == 0:
            return
        if order.state is OrderState.EXPIRED or follow.expiry_requested:
            self._slices.append(
                PendingSlice(
                    instrument_id=intent.instrument_id,
                    side=intent.side,
                    quantity=order.remaining,
                    order_type=OrderType.MARKET,
                    leg=follow.leg + 1,
                    ts_boundary=follow.ts_boundary,
                    ts_decision=intent.ts_decision,
                    decision_price=intent.decision_price,
                    opens=self._perps is not None and not intent.reduce_only,
                )
            )

    def _send_slices(self) -> None:
        waiting = []
        state = self._switch.state
        for item in self._slices:
            adds = self._adds(item)
            if state is not KillState.RUNNING and (adds or state is not KillState.PAUSED):
                continue  # the switch forbids it, so the plan is dropped
            if item.opens and self._other_side_stays(item):
                continue
            if self._must_wait(item):
                waiting.append(item)
                continue
            self._place(
                item.instrument_id,
                item.side,
                item.quantity,
                item.order_type,
                OrderOrigin.STRATEGY,
                self._order_id(
                    self._config.strategy.strategy_id,
                    item.instrument_id,
                    item.ts_boundary,
                    item.leg,
                ),
                item.ts_decision,
                item.decision_price,
                follow_boundary=item.ts_boundary,
                leg=item.leg,
                opens=item.opens,
            )
        self._slices = waiting

    def _adds(self, item: PendingSlice) -> bool:
        return item.opens if self._perps is not None else item.side is Side.BUY

    def _closing(self, instrument_id: str) -> bool:
        """An order that closes the position is planned or still open."""
        planned = (s for s in self._slices if s.instrument_id == instrument_id)
        working = (o.intent for o in self._orders.open_orders())
        return any(not s.opens for s in planned) or any(
            i.reduce_only and i.instrument_id == instrument_id for i in working
        )

    def _other_side_stays(self, item: PendingSlice) -> bool:
        """The close did not fill completely, so the new side must wait for the next decision."""
        against = self._account.quantity(item.instrument_id) * item.side.sign < 0
        return against and not self._closing(item.instrument_id)

    def _must_wait(self, item: PendingSlice) -> bool:
        quote = self._quotes.get(item.instrument_id)
        unknown = self._orders.instruments_with_unknown_orders()
        if quote is None or not self._is_fresh(quote) or item.instrument_id in unknown:
            return True
        full = len(self._submit_times) >= self._config.risk.max_orders_per_minute
        if item.opens and self._closing(item.instrument_id):
            return True
        if not self._adds(item):
            return False
        # The first live bar after a start takes up to two minutes. Without it an order is refused.
        bar = self._bars[item.instrument_id].last_available_ns
        if bar is None or self._now - bar > self._config.risk.max_bar_age_ns:
            return True
        # Without a current price for all that is held, equity and every limit on it are unknown.
        known = self._now // NS_PER_DAY == self._utc_day and not self._day_waits
        known = known and all(self._is_fresh(q) for q in self._held_quotes())
        return bool(unknown) or full or not known

    def _place(
        self,
        instrument_id: str,
        side: Side,
        quantity: Decimal,
        order_type: OrderType,
        origin: OrderOrigin,
        client_order_id: str,
        ts_decision: int,
        decision_price: Decimal,
        *,
        follow_boundary: int = 0,
        leg: int = 0,
        opens: bool = False,
    ) -> None:
        """Create, check and submit one order. Nothing is sent unless risk approves it."""
        spec, quote = self._specs[instrument_id], self._quotes[instrument_id]
        inputs = self._risk_inputs(spec, quote)
        buying, resting = side is Side.BUY, order_type is OrderType.LIMIT
        if resting:
            price = spec.round_price(quote.bid_price if buying else quote.ask_price)
        else:
            price = quote.ask_price if buying else quote.bid_price
        reduce_only = not buying if self._perps is None else not opens
        # New exposure never pays more than a set margin. Closing orders have no such limit.
        capped = not resting and not reduce_only
        if capped:
            price = self._worst_price(spec, quote, side)
        held = inputs.position_quantity
        if self._perps is not None:
            pending = inputs.pending_buy_quantity if buying else inputs.pending_sell_quantity
            if opens:
                room = perp_room(inputs, self._config.risk, price)
                room = room if held * side.sign >= 0 else _ZERO
            else:
                room = max(-held * side.sign - pending, _ZERO)
            quantity = min(quantity, room)
        elif buying:
            quantity = min(quantity, buy_room(inputs, self._config.risk, price))
        else:
            quantity = min(quantity, inputs.position_quantity - inputs.pending_sell_quantity)
        if is_dust(quantity, price, spec):
            return
        if self._orders.get(client_order_id) is not None:
            detail = f"{RiskReason.DUPLICATE_ORDER_ID.value}: {client_order_id}"
            self._incident(IncidentKind.RISK_REJECTION, Severity.CRITICAL, detail)
            return
        config = self._config.strategy
        intent = OrderIntent(
            client_order_id=client_order_id,
            mode=self._config.mode,
            strategy_id=config.strategy_id,
            instrument_id=instrument_id,
            side=side,
            order_type=OrderType.LIMIT if capped else order_type,
            quantity=quantity,
            limit_price=price if resting or capped else None,
            time_in_force=TimeInForce.GTD if resting else TimeInForce.IOC,
            ts_expire=self._now + config.limit_rest_minutes * NS_PER_MINUTE if resting else None,
            reduce_only=reduce_only,
            origin=origin,
            ts_decision=ts_decision,
            decision_price=decision_price,
        )
        self._touched[client_order_id] = self._orders.create(intent, self._now)
        decision = self._risk.evaluate(intent, inputs)
        self._changes = replace(
            self._changes, risk_decisions=(*self._changes.risk_decisions, decision)
        )
        if not decision.approved:
            reasons = ", ".join(r.value for r in decision.reasons)
            self._transition(client_order_id, OrderEventKind.RISK_REJECT, reasons)
            self._incident(
                IncidentKind.RISK_REJECTION, Severity.WARNING, f"{client_order_id}: {reasons}"
            )
            return
        self._transition(client_order_id, OrderEventKind.RISK_APPROVE)
        order = self._transition(client_order_id, OrderEventKind.SUBMIT)
        self._submit_times.append(self._now)
        if resting and config.order_style is OrderStyle.LIMIT_THEN_MARKET:
            self._follow_ups[client_order_id] = FollowUp(
                client_order_id=client_order_id, leg=leg, ts_boundary=follow_boundary
            )
        assert order.state is OrderState.SUBMITTED
        self._effects.append(SubmitEffect(cause_seq=self._cause, intent=intent))

    def _risk_inputs(self, spec: InstrumentSpec, quote: QuoteEvent) -> RiskInputs:
        """Called before the new order exists, so open orders never include it."""
        pending = {Side.BUY: _ZERO, Side.SELL: _ZERO}
        gross = reserved = _ZERO
        open_orders = self._orders.open_orders()
        for order in open_orders:
            intent = order.intent
            other = self._specs[intent.instrument_id]
            if intent.instrument_id == spec.instrument_id:
                pending[intent.side] += order.remaining
            if not intent.reduce_only:
                open_quote = self._quotes[intent.instrument_id]
                price = intent.limit_price or open_quote.ask_price
                if intent.side is Side.SELL:  # a short is worth the market price, not its limit
                    price = max(price, _mid(open_quote))
                notional = other.notional(order.remaining, price)
                gross += notional
                margin = 1 if intent.limit_price else 1 + self._config.risk.max_price_deviation
                share = other.perp.initial_margin_rate if other.perp is not None else 1
                reserved += notional * margin * (share + other.fees.taker_bps / 10_000)
        unknown = self._orders.instruments_with_unknown_orders()
        account, spendable = self._mark(), self._account.cash_usd
        last_bar = self._bars[spec.instrument_id].last_available_ns
        if self._perps is not None:
            spendable = account.equity_usd - self._perps.initial_margin_usd(self._mids())
            if self._perps.missing_funding:
                last_bar = None  # equity is not known exactly, so the risk engine sees stale data
        return RiskInputs(
            now_ns=self._now,
            account=account,
            instrument=spec,
            market_open=spec.calendar is CalendarId.CRYPTO_24_7,
            quote=quote,
            last_bar_available_ns=last_bar,
            position_quantity=self._account.quantity(spec.instrument_id),
            pending_buy_quantity=pending[Side.BUY],
            pending_sell_quantity=pending[Side.SELL],
            pending_gross_notional_usd=gross,
            spendable_cash_usd=spendable - reserved,
            open_order_count=len(open_orders),
            orders_last_minute=len(self._submit_times),
            instrument_has_unknown_order=spec.instrument_id in unknown,
            any_unknown_order=bool(unknown),
            order_id_already_used=False,
            clock_drift_ns=self._drift,
            kill_switch=self._switch,
        )

    def _cancel_everything(self) -> None:
        self._slices, self._follow_ups = [], {}
        for order in self._orders.open_orders():
            self._cancel(order)

    def _cancel(self, order: Order) -> None:
        client_order_id = order.intent.client_order_id
        if order.state in _CANCELLABLE:
            self._transition(client_order_id, OrderEventKind.CANCEL_REQUEST)
        elif order.state is OrderState.UNKNOWN:
            self._cancelling[client_order_id] = None
        self._effects.append(CancelEffect(cause_seq=self._cause, client_order_id=client_order_id))

    def _repeat_cancel(self, before: Order, order: Order) -> None:
        """A cancel can get lost with the contact, so it is sent again when the order is found."""
        client_order_id = order.intent.client_order_id
        if order.state is OrderState.UNKNOWN:
            if before.state is OrderState.CANCEL_PENDING:
                self._cancelling[client_order_id] = None
        elif before.state is OrderState.UNKNOWN:
            wanted = client_order_id in self._cancelling
            self._cancelling.pop(client_order_id, None)
            stopped = self._switch.state in (KillState.FLATTENING, KillState.HALTED)
            if order.state not in TERMINAL_STATES and (wanted or stopped):
                self._cancel(order)

    @property
    def lost_cancels(self) -> tuple[str, ...]:
        """Orders without a known state that must not stay open."""
        stopped = self._switch.state in (KillState.FLATTENING, KillState.HALTED)
        return tuple(
            o.intent.client_order_id
            for o in self._orders.open_orders()
            if o.state is OrderState.UNKNOWN
            and (stopped or o.intent.client_order_id in self._cancelling)
        )

    # Helpers

    @property
    def _cause(self) -> int:
        assert self._seq is not None
        return self._seq

    def _order_id(self, strategy_id: str, instrument_id: str, ts: int, leg: int) -> str:
        return make_client_order_id(
            account_id=self._config.account.account_id,
            mode=self._config.mode.value,
            strategy_id=strategy_id,
            instrument_id=instrument_id,
            ts_decision=ts,
            leg=leg,
        )

    def _transition(self, client_order_id: str, kind: OrderEventKind, reason: str = "") -> Order:
        before = self._orders.get(client_order_id)
        assert before is not None
        after = self._orders.transition(client_order_id, kind, self._now, reason)
        self._record_event(before, after, kind)
        return after

    def _record_event(self, before: Order, after: Order, kind: OrderEventKind) -> None:
        client_order_id = after.intent.client_order_id
        number = self._event_numbers.get(client_order_id, 0) + 1
        self._event_numbers[client_order_id] = number
        self._touched[client_order_id] = after
        record = OrderEventRecord(
            client_order_id=client_order_id,
            event_no=number,
            cause_seq=self._cause,
            kind=kind,
            from_state=before.state,
            to_state=after.state,
            ts=self._now,
        )
        self._changes = replace(self._changes, order_events=(*self._changes.order_events, record))

    def _incident(self, kind: IncidentKind, severity: Severity, detail: str) -> None:
        effect = IncidentEffect(cause_seq=self._cause, kind=kind, severity=severity, detail=detail)
        self._effects.append(effect)
        self._changes = replace(self._changes, incidents=(*self._changes.incidents, effect))

    def _alarm(self, name: str, active: bool, kind: IncidentKind, detail: str) -> None:
        """One incident when a problem starts, not one per second."""
        if active and name not in self._alarms:
            self._alarms[name] = None
            self._incident(kind, Severity.WARNING, detail)
        elif not active:
            self._alarms.pop(name, None)

    def _trigger(self, trigger: KillTrigger) -> None:
        after = apply_trigger(self._switch, trigger)
        if after != self._switch:
            self._set_switch(after, trigger.value, "automatic")

    def _set_switch(self, after: KillSwitch, cause: str, detail: str) -> None:
        before, self._switch = self._switch, after
        record = KillEventRecord(cause_seq=self._cause, cause=cause, after=after, ts=self._now)
        self._changes = replace(self._changes, kill_events=(*self._changes.kill_events, record))
        serious = after.state in (KillState.HALTED, KillState.FLATTENING)
        self._incident(
            IncidentKind.KILL_STATE_CHANGE,
            Severity.CRITICAL if serious else Severity.WARNING,
            f"{before.state.value} to {after.state.value}, {cause} {detail}",
        )

    def _mark(self) -> AccountSnapshot:
        return self._account.mark(self._mids(), self._now)

    def _is_fresh(self, quote: QuoteEvent) -> bool:
        if self._perps is not None and (
            self._feeds.get(quote.instrument_id) is FeedState.MAINTENANCE
        ):
            return False  # perps have closed hours; the last quote is not tradable then
        return self._now - quote.ts_available <= self._config.risk.max_quote_age_ns

    def _held_quotes(self) -> list[QuoteEvent]:
        return [q for i, q in self._quotes.items() if self._account.quantity(i)]

    def _held_quotes_within(self, age_ns: int) -> bool:
        return all(self._now - q.ts_available <= age_ns for q in self._held_quotes())

    def _worst_price(self, spec: InstrumentSpec, quote: QuoteEvent, side: Side) -> Decimal:
        price = _mid(quote) * (1 + side.sign * self._config.risk.max_price_deviation)
        rounding = ROUND_FLOOR if side is Side.BUY else ROUND_CEILING
        steps = (price / spec.price_increment).to_integral_value(rounding=rounding)
        return steps * spec.price_increment

    def _mids(self) -> dict[str, Decimal]:
        return {i: _mid(q) for i, q in self._quotes.items()}


def _mid(quote: QuoteEvent) -> Decimal:
    return (quote.bid_price + quote.ask_price) / 2
