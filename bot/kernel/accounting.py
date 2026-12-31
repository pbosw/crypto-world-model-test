"""Double-entry USD spot account with average-cost positions."""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Context, Decimal, localcontext

from bot.kernel.order_manager import MONEY_PRECISION, venue_of
from bot.types.base import Frozen, require, require_non_negative, require_positive
from bot.types.instruments import AssetClass, InstrumentSpec
from bot.types.orders import Fill, Side
from bot.types.portfolio import (
    AccountSnapshot,
    LedgerAccount,
    LedgerLine,
    LedgerTxn,
    LedgerTxnKind,
    Position,
)

_TXN_NAMESPACE = uuid.UUID("0b0d3a52-52a5-5a3c-8a0e-5c7b7f3f9e21")
_ZERO = Decimal(0)


class HoldingState(Frozen, frozen=True, kw_only=True):
    instrument_id: str
    quantity: Decimal
    cost: Decimal
    realized: Decimal
    ts_updated: int


class SpotAccountState(Frozen, frozen=True, kw_only=True):
    cash: Decimal
    day_start: Decimal
    peak: Decimal
    fees: Decimal
    holdings: tuple[HoldingState, ...]


@dataclass(slots=True)
class _Holding:
    quantity: Decimal
    cost: Decimal
    realized: Decimal
    ts_updated: int


def _txn(kind: LedgerTxnKind, fill: Fill, *moves: tuple[LedgerAccount, str, Decimal]) -> LedgerTxn:
    key = f"{kind.value}|{venue_of(fill.instrument_id)}|{fill.fill_id}"
    return LedgerTxn(
        txn_id=str(uuid.uuid5(_TXN_NAMESPACE, key)),
        kind=kind,
        instrument_id=fill.instrument_id,
        reference_id=fill.fill_id,
        ts_event=fill.ts_event,
        lines=tuple(LedgerLine(account=a, asset=s, amount=m) for a, s, m in moves),
    )


class SpotAccount:
    def __init__(self, initial_cash_usd: Decimal, ts: int) -> None:
        require_non_negative("initial_cash_usd", initial_cash_usd)
        self._opening = (initial_cash_usd, ts)
        self._cash = initial_cash_usd
        self._day_start = initial_cash_usd
        self._peak = initial_cash_usd
        self._fees = _ZERO
        self._holdings: dict[str, _Holding] = {}

    def opening_txn(self, account_id: str) -> LedgerTxn | None:
        """Books the initial cash, so that ledger totals equal the balances."""
        cash, ts = self._opening
        if cash == 0:
            return None
        kind = LedgerTxnKind.OPENING_BALANCE
        return LedgerTxn(
            txn_id=str(uuid.uuid5(_TXN_NAMESPACE, f"{kind.value}|{account_id}")),
            kind=kind,
            instrument_id=None,
            reference_id=account_id,
            ts_event=ts,
            lines=(
                LedgerLine(account=LedgerAccount.CASH, asset="USD", amount=cash),
                LedgerLine(account=LedgerAccount.CAPITAL, asset="USD", amount=-cash),
            ),
        )

    def quantity(self, instrument_id: str) -> Decimal:
        held = self._holdings.get(instrument_id)
        return held.quantity if held is not None else _ZERO

    @property
    def cash_usd(self) -> Decimal:
        return self._cash

    def export(self) -> SpotAccountState:
        return SpotAccountState(
            cash=self._cash,
            day_start=self._day_start,
            peak=self._peak,
            fees=self._fees,
            holdings=tuple(
                HoldingState(
                    instrument_id=instrument_id,
                    quantity=h.quantity,
                    cost=h.cost,
                    realized=h.realized,
                    ts_updated=h.ts_updated,
                )
                for instrument_id, h in sorted(self._holdings.items())
            ),
        )

    def restore(self, state: SpotAccountState) -> None:
        self._cash, self._day_start = state.cash, state.day_start
        self._peak, self._fees = state.peak, state.fees
        self._holdings = {
            h.instrument_id: _Holding(h.quantity, h.cost, h.realized, h.ts_updated)
            for h in state.holdings
        }

    def apply_fill(self, fill: Fill, spec: InstrumentSpec) -> tuple[LedgerTxn, ...]:
        require(fill.instrument_id == spec.instrument_id, "fill and spec are not the same")
        require(spec.asset_class is AssetClass.SPOT, "only spot instruments are supported")
        require(spec.quote_asset == "USD", "only USD-quoted instruments are supported")
        require(fill.fee_asset == "USD", "fees must be in USD")
        held = self._holdings.get(fill.instrument_id) or _Holding(_ZERO, _ZERO, _ZERO, 0)
        with localcontext(Context(prec=MONEY_PRECISION)):
            value = fill.quantity * fill.price
            if fill.side is Side.BUY:
                quantity, cost = held.quantity + fill.quantity, held.cost + value
                realized = held.realized
            else:
                require(fill.quantity <= held.quantity, "sale is larger than the holding")
                average = held.cost / held.quantity
                quantity = held.quantity - fill.quantity
                cost = held.cost - average * fill.quantity if quantity else _ZERO
                realized = held.realized + (fill.price - average) * fill.quantity
            base, cash = fill.side.sign * fill.quantity, -fill.side.sign * value
            txns = [
                _txn(
                    LedgerTxnKind.TRADE,
                    fill,
                    (LedgerAccount.HOLDINGS, spec.base_asset, base),
                    (LedgerAccount.TRADE_CLEARING, spec.base_asset, -base),
                    (LedgerAccount.CASH, "USD", cash),
                    (LedgerAccount.TRADE_CLEARING, "USD", -cash),
                )
            ]
            if fill.fee_amount != 0:
                txns.append(
                    _txn(
                        LedgerTxnKind.FEE,
                        fill,
                        (LedgerAccount.CASH, "USD", -fill.fee_amount),
                        (LedgerAccount.FEES, "USD", fill.fee_amount),
                    )
                )
            self._cash += cash - fill.fee_amount
            self._fees += fill.fee_amount
        self._holdings[fill.instrument_id] = _Holding(
            quantity, cost, realized, max(held.ts_updated, fill.ts_available)
        )
        return tuple(txns)

    def mark(
        self, prices: Mapping[str, Decimal], ts: int, *, record_peak: bool = True
    ) -> AccountSnapshot:
        with localcontext(Context(prec=MONEY_PRECISION)):
            exposure = _ZERO
            positions = []
            for instrument_id, held in sorted(self._holdings.items()):
                if held.quantity:
                    price = prices.get(instrument_id)
                    if price is None:
                        raise ValueError(f"no price for held instrument {instrument_id}")
                    require_positive("price", price)
                    exposure += held.quantity * price
                positions.append(
                    Position(
                        instrument_id=instrument_id,
                        quantity=held.quantity,
                        average_entry_price=held.cost / held.quantity if held.quantity else None,
                        realized_pnl_usd=held.realized,
                        ts_updated=held.ts_updated,
                    )
                )
            equity = self._cash + exposure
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
            funding_paid_usd=_ZERO,
            positions=tuple(positions),
        )

    def start_utc_day(self, equity_usd: Decimal) -> None:
        self._day_start = equity_usd

    def reset_peak(self, equity_usd: Decimal) -> None:
        self._peak = equity_usd
