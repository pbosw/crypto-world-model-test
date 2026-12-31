"""USD account for perps: signed contracts, average entry price, hourly funding and margin."""

from __future__ import annotations

import uuid
from collections.abc import Iterator, Mapping, Sequence
from decimal import Context, Decimal, localcontext

from bot.kernel.accounting import _TXN_NAMESPACE, SpotAccount, _Holding, _txn
from bot.kernel.order_manager import MONEY_PRECISION, venue_of
from bot.types.base import NS_PER_HOUR, NS_PER_MINUTE, Frozen, require, require_positive
from bot.types.instruments import AssetClass, InstrumentSpec, PerpTerms
from bot.types.market import FundingEvent
from bot.types.orders import Fill
from bot.types.portfolio import (
    AccountSnapshot,
    LedgerAccount,
    LedgerLine,
    LedgerTxn,
    LedgerTxnKind,
    Position,
)

FUNDING_DELAY_NS = 5 * NS_PER_MINUTE  # fills of the hour have arrived by then
FUNDING_MEMORY_NS = 48 * NS_PER_HOUR
_ZERO = Decimal(0)
_MONEY_STEP = Decimal("1E-10")  # keeps cash and the ledger exactly equal

FundingKey = tuple[str, int]  # instrument_id, hour


class FundingState(Frozen, frozen=True, kw_only=True):
    event: FundingEvent
    booked: bool


class PositionMove(Frozen, frozen=True, kw_only=True):
    instrument_id: str
    ts_event: int
    quantity: Decimal  # signed


class PerpState(Frozen, frozen=True, kw_only=True):
    """What a perp account knows besides cash, fees and positions."""

    funding_paid: Decimal
    funding: tuple[FundingState, ...]
    moves: tuple[PositionMove, ...]
    checked: tuple[FundingKey, ...]
    missing: tuple[FundingKey, ...]
    kept_from_ns: int


def _terms(spec: InstrumentSpec) -> PerpTerms:
    require(spec.asset_class is AssetClass.PERP, "only perps are supported")
    assert spec.perp is not None
    return spec.perp


def _money(value: Decimal) -> Decimal:
    return value.quantize(_MONEY_STEP)


class PerpAccount(SpotAccount):
    """A holding's quantity is in signed contracts and its cost is the signed entry value."""

    def __init__(
        self, initial_cash_usd: Decimal, ts: int, instruments: Sequence[InstrumentSpec]
    ) -> None:
        super().__init__(initial_cash_usd, ts)
        self._specs = {s.instrument_id: s for s in instruments}
        self._terms = {i: _terms(s) for i, s in sorted(self._specs.items())}
        self._funding_paid = _ZERO
        self._funding: dict[FundingKey, FundingState] = {}
        self._moves: list[PositionMove] = []
        self._checked: dict[str, int] = {}  # the last hour that was looked at
        self._missing: dict[FundingKey, None] = {}
        self._kept_from = 0

    def export_perp(self) -> PerpState:
        return PerpState(
            funding_paid=self._funding_paid,
            funding=tuple(f for _, f in sorted(self._funding.items())),
            moves=tuple(self._moves),
            checked=tuple(sorted(self._checked.items())),
            missing=tuple(sorted(self._missing)),
            kept_from_ns=self._kept_from,
        )

    def restore_perp(self, state: PerpState) -> None:
        self._funding_paid = state.funding_paid
        self._funding = {(f.event.instrument_id, f.event.ts_event): f for f in state.funding}
        self._moves = list(state.moves)
        self._checked = dict(state.checked)
        self._missing = dict.fromkeys(state.missing)
        self._kept_from = state.kept_from_ns

    # Trades

    def apply_fill(self, fill: Fill, spec: InstrumentSpec) -> tuple[LedgerTxn, ...]:
        """A fill that crosses zero closes the position first and opens the rest at its price."""
        require(fill.instrument_id == spec.instrument_id, "fill and spec are not the same")
        size = _terms(spec).contract_multiplier
        require(spec.quote_asset == "USD", "only USD-quoted instruments are supported")
        require(fill.fee_asset == "USD", "fees must be in USD")
        held = self._holdings.get(fill.instrument_id) or _Holding(_ZERO, _ZERO, _ZERO, 0)
        with localcontext(Context(prec=MONEY_PRECISION)):
            change = fill.side.sign * fill.quantity
            closed = min(abs(held.quantity), fill.quantity) if held.quantity * change < 0 else _ZERO
            opened = fill.side.sign * (fill.quantity - closed)
            profit, cost = _ZERO, held.cost
            if closed:
                received = -fill.side.sign * closed * size * fill.price
                share = held.cost * closed / abs(held.quantity)
                profit = _money(received - share)
                cost = held.cost - (received - profit) if closed < abs(held.quantity) else _ZERO
            cost += opened * size * fill.price
            asset = fill.instrument_id
            txns = [
                _txn(
                    LedgerTxnKind.TRADE,
                    fill,
                    (LedgerAccount.HOLDINGS, asset, change),
                    (LedgerAccount.TRADE_CLEARING, asset, -change),
                )
            ]
            for kind, account, amount in (
                (LedgerTxnKind.PERP_SETTLEMENT, LedgerAccount.PERP_PNL, profit),
                (LedgerTxnKind.FEE, LedgerAccount.FEES, -fill.fee_amount),
            ):
                if amount:
                    moves = (LedgerAccount.CASH, "USD", amount), (account, "USD", -amount)
                    txns.append(_txn(kind, fill, *moves))
            self._cash += profit - fill.fee_amount
            self._fees += fill.fee_amount
            self._holdings[fill.instrument_id] = _Holding(
                held.quantity + change,
                cost,
                held.realized + profit,
                max(held.ts_updated, fill.ts_available),
            )
            self._moves.append(
                PositionMove(instrument_id=asset, ts_event=fill.ts_event, quantity=change)
            )
            return (*txns, *self._late_funding(fill, change))

    def _late_funding(self, fill: Fill, change: Decimal) -> Iterator[LedgerTxn]:
        """Funding of hours that were booked before this fill was known."""
        for ts in self._hours(fill.instrument_id, fill.ts_event):
            key = (fill.instrument_id, ts)
            known = self._funding.get(key)
            if known is None:
                if self.quantity_at(*key):
                    self._missing[key] = None
                else:  # nothing was held, so nothing is due
                    self._missing.pop(key, None)
            elif known.booked:
                yield from self._pay(known.event, change, f"{ts}|{fill.fill_id}")

    def _hours(self, instrument_id: str, from_ns: int) -> range:
        """The hours from from_ns up to the last one that was looked at."""
        step = self._terms[instrument_id].funding_interval_ns
        return range(-(-from_ns // step) * step, self._checked.get(instrument_id, -1) + 1, step)

    # Funding

    def add_funding(self, event: FundingEvent) -> bool:
        """Remembers a rate until it is due. False when it is a repeat or too old to book."""
        key = (event.instrument_id, event.ts_event)
        if key in self._funding or event.ts_event < self._kept_from:
            return False
        require(
            event.ts_event % self._terms[event.instrument_id].funding_interval_ns == 0,
            "funding must be on its interval",
        )
        self._funding[key] = FundingState(event=event, booked=False)
        return True

    def settle_funding(self, now_ns: int) -> tuple[LedgerTxn, ...]:
        """Books every rate that is due and notes each hour that has a position but no rate."""
        due = now_ns - FUNDING_DELAY_NS
        txns: list[LedgerTxn] = []
        for instrument_id, terms in self._terms.items():
            hour = due // terms.funding_interval_ns * terms.funding_interval_ns
            last = self._checked.get(instrument_id)
            self._checked[instrument_id] = max(hour, last or 0)
            for ts in self._hours(instrument_id, hour if last is None else last + 1):
                if (instrument_id, ts) not in self._funding and self.quantity_at(instrument_id, ts):
                    self._missing[instrument_id, ts] = None
        for (_, ts), item in sorted(self._funding.items()):
            if not item.booked and ts <= due:
                txns += self.apply_funding(item.event, self._specs[item.event.instrument_id])
        self._kept_from = max(self._kept_from, now_ns - FUNDING_MEMORY_NS)
        self._funding = {k: f for k, f in self._funding.items() if k[1] >= self._kept_from}
        self._moves = [m for m in self._moves if m.ts_event >= self._kept_from]
        return tuple(txns)

    def apply_funding(self, event: FundingEvent, spec: InstrumentSpec) -> tuple[LedgerTxn, ...]:
        """Books one hour, for the position that was held at ts_event."""
        _terms(spec)
        key = (event.instrument_id, event.ts_event)
        known = self._funding.get(key)
        if known is not None and known.booked:
            return ()
        self._funding[key] = FundingState(event=event, booked=True)
        self._missing.pop(key, None)
        held = self.quantity_at(event.instrument_id, event.ts_event)
        return tuple(self._pay(event, held, str(event.ts_event)))

    def _pay(self, event: FundingEvent, quantity: Decimal, reference: str) -> Iterator[LedgerTxn]:
        with localcontext(Context(prec=MONEY_PRECISION)):
            size = self._terms[event.instrument_id].contract_multiplier
            paid = _money(quantity * size * event.mark_price * event.rate)
            self._cash -= paid
            self._funding_paid += paid
        if not paid:
            return
        kind, reference = LedgerTxnKind.FUNDING, f"{event.instrument_id}|{reference}"
        key = f"{kind.value}|{venue_of(event.instrument_id)}|{reference}"
        yield LedgerTxn(
            txn_id=str(uuid.uuid5(_TXN_NAMESPACE, key)),
            kind=kind,
            instrument_id=event.instrument_id,
            reference_id=reference,
            ts_event=event.ts_event,
            lines=(
                LedgerLine(account=LedgerAccount.CASH, asset="USD", amount=-paid),
                LedgerLine(account=LedgerAccount.FUNDING, asset="USD", amount=paid),
            ),
        )

    def quantity_at(self, instrument_id: str, ts: int) -> Decimal:
        moves = [m for m in self._moves if m.instrument_id == instrument_id and m.ts_event > ts]
        return self.quantity(instrument_id) - sum((m.quantity for m in moves), _ZERO)

    @property
    def missing_funding(self) -> tuple[FundingKey, ...]:
        return tuple(sorted(self._missing))

    def accept_missing_funding(self) -> tuple[FundingKey, ...]:
        """The operator accepts that these hours are unknown. A rate that still arrives counts."""
        found, self._missing = self.missing_funding, {}
        return found

    # Value and margin

    def mark(
        self, prices: Mapping[str, Decimal], ts: int, *, record_peak: bool = True
    ) -> AccountSnapshot:
        with localcontext(Context(prec=MONEY_PRECISION)):
            exposure, equity, positions = _ZERO, self._cash, []
            for instrument_id, held in sorted(self._holdings.items()):
                size = self._terms[instrument_id].contract_multiplier
                if held.quantity:
                    value = held.quantity * size * _price(prices, instrument_id)
                    exposure += abs(value)
                    equity += value - held.cost
                average = held.cost / (held.quantity * size) if held.quantity else None
                positions.append(
                    Position(
                        instrument_id=instrument_id,
                        quantity=held.quantity,
                        average_entry_price=average,
                        realized_pnl_usd=held.realized,
                        ts_updated=held.ts_updated,
                    )
                )
            peak = max(self._peak, equity)
        if record_peak:
            self._peak = peak
        return AccountSnapshot(
            ts=ts,
            cash_usd=self._cash,
            equity_usd=equity,
            gross_exposure_usd=exposure,
            day_start_equity_usd=self._day_start,
            peak_equity_usd=peak,
            fees_paid_usd=self._fees,
            funding_paid_usd=self._funding_paid,
            positions=tuple(positions),
        )

    def maintenance_margin_usd(self, prices: Mapping[str, Decimal]) -> Decimal:
        return self._margin(prices, {i: t.maintenance_margin_rate for i, t in self._terms.items()})

    def initial_margin_usd(self, prices: Mapping[str, Decimal]) -> Decimal:
        return self._margin(prices, {i: t.initial_margin_rate for i, t in self._terms.items()})

    def _margin(self, prices: Mapping[str, Decimal], rates: Mapping[str, Decimal]) -> Decimal:
        with localcontext(Context(prec=MONEY_PRECISION)):
            return sum(
                (
                    self._specs[i].notional(h.quantity, _price(prices, i)) * rates[i]
                    for i, h in self._holdings.items()
                    if h.quantity
                ),
                _ZERO,
            )


def _price(prices: Mapping[str, Decimal], instrument_id: str) -> Decimal:
    price = prices.get(instrument_id)
    if price is None:
        raise ValueError(f"no price for held instrument {instrument_id}")
    require_positive("price", price)
    return price
