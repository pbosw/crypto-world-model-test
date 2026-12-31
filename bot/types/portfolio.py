"""Accounting records. Amounts are signed; each transaction sums to zero for every asset."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
from enum import StrEnum

from bot.types.base import Frozen, InstrumentId, Slug, TsNs, UuidStr, require, require_non_negative


class LedgerAccount(StrEnum):
    CASH = "CASH"
    HOLDINGS = "HOLDINGS"
    TRADE_CLEARING = "TRADE_CLEARING"
    PERP_MARGIN = "PERP_MARGIN"
    PERP_PNL = "PERP_PNL"
    FEES = "FEES"
    FUNDING = "FUNDING"
    DIVIDENDS = "DIVIDENDS"
    CAPITAL = "CAPITAL"


class LedgerTxnKind(StrEnum):
    OPENING_BALANCE = "OPENING_BALANCE"
    TRADE = "TRADE"
    FEE = "FEE"
    FUNDING = "FUNDING"
    PERP_SETTLEMENT = "PERP_SETTLEMENT"
    DIVIDEND = "DIVIDEND"
    SPLIT = "SPLIT"


class LedgerLine(Frozen, frozen=True, kw_only=True):
    account: LedgerAccount
    asset: str
    amount: Decimal


class LedgerTxn(Frozen, frozen=True, kw_only=True):
    txn_id: UuidStr
    kind: LedgerTxnKind
    instrument_id: InstrumentId | None
    reference_id: str  # fill_id, funding event key or corporate action_id
    ts_event: TsNs
    lines: tuple[LedgerLine, ...]

    def __post_init__(self) -> None:
        require(len(self.lines) >= 2, "a transaction needs at least two lines")
        totals: dict[str, Decimal] = defaultdict(lambda: Decimal(0))
        for line in self.lines:
            require(line.amount.is_finite() and line.amount != 0, "line amounts must be non-zero")
            totals[line.asset] += line.amount
        unbalanced = sorted(asset for asset, total in totals.items() if total != 0)
        require(not unbalanced, f"transaction does not balance for {', '.join(unbalanced)}")


class Position(Frozen, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    quantity: Decimal  # negative is short
    average_entry_price: Decimal | None
    realized_pnl_usd: Decimal
    ts_updated: TsNs

    def __post_init__(self) -> None:
        require(
            (self.average_entry_price is not None) == (self.quantity != 0),
            "average_entry_price is required exactly when the position is open",
        )


class AccountSnapshot(Frozen, frozen=True, kw_only=True):
    ts: TsNs
    cash_usd: Decimal
    equity_usd: Decimal
    gross_exposure_usd: Decimal
    day_start_equity_usd: Decimal
    peak_equity_usd: Decimal
    fees_paid_usd: Decimal
    funding_paid_usd: Decimal
    positions: tuple[Position, ...]

    def __post_init__(self) -> None:
        require_non_negative("gross_exposure_usd", self.gross_exposure_usd)
        require(self.peak_equity_usd >= self.equity_usd, "peak equity is below current equity")
        ids = [p.instrument_id for p in self.positions]
        require(ids == sorted(set(ids)), "positions must be unique and sorted by instrument_id")

    @property
    def daily_loss(self) -> Decimal:
        if self.day_start_equity_usd <= 0:
            return Decimal(1)
        return max(Decimal(0), 1 - self.equity_usd / self.day_start_equity_usd)

    @property
    def total_drawdown(self) -> Decimal:
        if self.peak_equity_usd <= 0:
            return Decimal(1)
        return max(Decimal(0), 1 - self.equity_usd / self.peak_equity_usd)


class TargetWeight(Frozen, frozen=True, kw_only=True):
    """Strategy output. weight is a signed share of equity."""

    strategy_id: Slug
    instrument_id: InstrumentId
    weight: Decimal
    ts_decision: TsNs

    def __post_init__(self) -> None:
        require(self.weight.is_finite() and abs(self.weight) <= 2, "weight must be within 2x")
