"""Inputs and effects of the synchronous kernel. All I/O happens outside it."""

from __future__ import annotations

from decimal import Decimal
from enum import StrEnum

from bot.types.base import Frozen, InstrumentId, Seq, Slug, TsNs, UuidStr, require
from bot.types.market import AnyMarketEvent
from bot.types.orders import ExecutionReport, OrderIntent
from bot.types.risk import KillCommand


class KernelInputBase(Frozen, tag_field="type", frozen=True, kw_only=True):
    """seq is assigned by the single input loop and has no gaps."""

    seq: Seq
    ts: TsNs


class MarketInput(KernelInputBase, tag="market", frozen=True, kw_only=True):
    event: AnyMarketEvent


class ReportInput(KernelInputBase, tag="report", frozen=True, kw_only=True):
    report: ExecutionReport


class CommandInput(KernelInputBase, tag="command", frozen=True, kw_only=True):
    command_id: UuidStr
    command: KillCommand
    operator: Slug
    reason: str

    def __post_init__(self) -> None:
        require(len(self.reason) > 0, "operator commands need a reason")


class TimerInput(KernelInputBase, tag="timer", frozen=True, kw_only=True):
    """One per second. Drives staleness checks, order expiry and the 00:00 UTC rollover."""

    clock_drift_ns: int  # shell's estimate; negative means the local clock is behind


class Wish(Frozen, frozen=True, kw_only=True):
    """What a model of the lab wants to hold from the close of one day on, as shares of the
    account. None leaves a coin as it is. A coin that is not named is sold."""

    boundary: TsNs  # the close of the day that the model saw last
    weights: tuple[tuple[InstrumentId, Decimal | None], ...]

    def __post_init__(self) -> None:
        shares = [w for _, w in self.weights if w is not None]
        require(all(w.is_finite() and w >= 0 for w in shares), "shares are zero or more")
        require(sum(shares) <= Decimal("1.000001"), "a model cannot want more than the account")


class WishInput(KernelInputBase, tag="wish", frozen=True, kw_only=True):
    wish: Wish


AnyKernelInput = MarketInput | ReportInput | CommandInput | TimerInput | WishInput


class KernelEffectBase(Frozen, tag_field="type", frozen=True, kw_only=True):
    """Every effect names the input that caused it."""

    cause_seq: Seq


class SubmitEffect(KernelEffectBase, tag="submit", frozen=True, kw_only=True):
    intent: OrderIntent


class CancelEffect(KernelEffectBase, tag="cancel", frozen=True, kw_only=True):
    client_order_id: UuidStr


class Severity(StrEnum):
    INFO = "INFO"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


class IncidentKind(StrEnum):
    STALE_FEED = "STALE_FEED"
    DATA_GAP = "DATA_GAP"
    BAD_TICK = "BAD_TICK"
    CLOCK_DRIFT = "CLOCK_DRIFT"
    LEDGER_MISMATCH = "LEDGER_MISMATCH"
    ORDER_UNKNOWN = "ORDER_UNKNOWN"
    KILL_STATE_CHANGE = "KILL_STATE_CHANGE"
    RISK_REJECTION = "RISK_REJECTION"
    VENUE_MAINTENANCE = "VENUE_MAINTENANCE"


class IncidentEffect(KernelEffectBase, tag="incident", frozen=True, kw_only=True):
    kind: IncidentKind
    severity: Severity
    detail: str


AnyKernelEffect = SubmitEffect | CancelEffect | IncidentEffect
