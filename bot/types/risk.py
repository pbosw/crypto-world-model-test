"""Pre-trade risk limits, decisions and the internal kill switch."""

from __future__ import annotations

from decimal import Decimal
from enum import StrEnum

from msgspec.structs import replace

from bot.types.base import Frozen, TsNs, UuidStr, require, require_positive


class RiskLimits(Frozen, frozen=True, kw_only=True):
    max_order_notional_usd: Decimal
    max_instrument_weight: Decimal  # share of equity, for spot
    max_spot_gross_leverage: Decimal
    max_perp_gross_leverage: Decimal
    max_daily_loss: Decimal  # fraction of equity at 00:00 UTC
    max_total_drawdown: Decimal  # fraction of the highest recorded equity
    max_orders_per_minute: int
    max_open_orders: int
    max_price_deviation: Decimal  # limit price versus mid
    max_quote_age_ns: TsNs
    max_bar_age_ns: TsNs
    max_clock_drift_ns: TsNs
    allow_equity_short: bool  # always false; saved accounts have it in their settings

    def __post_init__(self) -> None:
        for name in (
            "max_order_notional_usd",
            "max_instrument_weight",
            "max_spot_gross_leverage",
            "max_perp_gross_leverage",
            "max_daily_loss",
            "max_total_drawdown",
            "max_price_deviation",
        ):
            require_positive(name, getattr(self, name))
        # These ceilings are locked. Configuration may only make them tighter.
        require(self.max_spot_gross_leverage <= 1, "spot leverage is locked at 1x or less")
        require(self.max_perp_gross_leverage <= 2, "perp leverage is locked at 2x or less")
        require(self.max_daily_loss <= Decimal("0.02"), "daily loss is locked at 2% or less")
        # Above 15% only with fake money, for some strategies: see AppConfig.
        require(self.max_total_drawdown <= Decimal("0.50"), "drawdown is locked at 50% or less")
        require(not self.allow_equity_short, "equity shorting is locked off")
        require(self.max_orders_per_minute > 0, "max_orders_per_minute must be above zero")
        require(self.max_open_orders > 0, "max_open_orders must be above zero")


class RiskReason(StrEnum):
    OK = "OK"
    KILL_SWITCH = "KILL_SWITCH"
    INSTRUMENT_NOT_TRADABLE = "INSTRUMENT_NOT_TRADABLE"
    MARKET_CLOSED = "MARKET_CLOSED"
    BAD_INCREMENT = "BAD_INCREMENT"
    BELOW_MINIMUM = "BELOW_MINIMUM"
    ORDER_NOTIONAL = "ORDER_NOTIONAL"
    INSTRUMENT_WEIGHT = "INSTRUMENT_WEIGHT"
    GROSS_LEVERAGE = "GROSS_LEVERAGE"
    INSUFFICIENT_CASH = "INSUFFICIENT_CASH"
    SHORT_NOT_ALLOWED = "SHORT_NOT_ALLOWED"
    NOT_REDUCING = "NOT_REDUCING"
    ORDER_RATE = "ORDER_RATE"
    OPEN_ORDERS = "OPEN_ORDERS"
    PRICE_DEVIATION = "PRICE_DEVIATION"
    STALE_QUOTE = "STALE_QUOTE"
    STALE_BAR = "STALE_BAR"
    CLOCK_DRIFT = "CLOCK_DRIFT"
    UNRESOLVED_ORDER = "UNRESOLVED_ORDER"
    DAILY_LOSS = "DAILY_LOSS"
    TOTAL_DRAWDOWN = "TOTAL_DRAWDOWN"
    DUPLICATE_ORDER_ID = "DUPLICATE_ORDER_ID"


class RiskDecision(Frozen, frozen=True, kw_only=True):
    """All failed checks are listed, not only the first one."""

    client_order_id: UuidStr
    approved: bool
    reasons: tuple[RiskReason, ...]
    equity_usd: Decimal
    gross_exposure_usd: Decimal
    ts_decided: TsNs

    def __post_init__(self) -> None:
        require(len(self.reasons) > 0, "at least one reason is required")
        require(self.approved == (self.reasons == (RiskReason.OK,)), "approval must match reasons")


class KillState(StrEnum):
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    FLATTENING = "FLATTENING"
    HALTED = "HALTED"


class KillCommand(StrEnum):
    PAUSE_SIGNALS = "PAUSE_SIGNALS"
    CANCEL_ALL = "CANCEL_ALL"
    FLATTEN_ALL = "FLATTEN_ALL"
    RESUME = "RESUME"
    RESET_HALT = "RESET_HALT"


class KillTrigger(StrEnum):
    DAILY_LOSS = "DAILY_LOSS"
    TOTAL_DRAWDOWN = "TOTAL_DRAWDOWN"
    LEDGER_MISMATCH = "LEDGER_MISMATCH"
    FLATTEN_COMPLETE = "FLATTEN_COMPLETE"
    UTC_DAY_ROLLOVER = "UTC_DAY_ROLLOVER"


class KillSwitch(Frozen, frozen=True, kw_only=True):
    """A pause can have two causes at once, and each cause has its own release."""

    state: KillState = KillState.RUNNING
    paused_by_operator: bool = False  # released only by RESUME
    paused_by_daily_loss: bool = False  # released only by the 00:00 UTC rollover
    halt_after_flatten: bool = False

    def __post_init__(self) -> None:
        held = self.paused_by_operator or self.paused_by_daily_loss
        if self.state is KillState.RUNNING:
            require(not held, "a running switch cannot have a pause cause")
        if self.state is KillState.PAUSED:
            require(held, "a paused switch needs a cause")

    def allows(self, *, reduce_only: bool, is_flatten: bool) -> bool:
        if self.state is KillState.RUNNING:
            return True
        if self.state is KillState.PAUSED:
            return reduce_only
        if self.state is KillState.FLATTENING:
            return is_flatten and reduce_only
        return False


class KillCommandRefused(RuntimeError):
    pass


def _settle(*, operator: bool, daily_loss: bool) -> KillSwitch:
    state = KillState.PAUSED if operator or daily_loss else KillState.RUNNING
    return KillSwitch(state=state, paused_by_operator=operator, paused_by_daily_loss=daily_loss)


def apply_command(switch: KillSwitch, command: KillCommand) -> KillSwitch:
    """CANCEL_ALL and FLATTEN_ALL also cancel every open order; the kernel emits those effects."""
    state = switch.state
    if command is KillCommand.FLATTEN_ALL:
        if state is KillState.HALTED:
            raise KillCommandRefused("RESET_HALT is required first")
        return replace(switch, state=KillState.FLATTENING, paused_by_operator=True)
    if command in (KillCommand.PAUSE_SIGNALS, KillCommand.CANCEL_ALL):
        if state in (KillState.FLATTENING, KillState.HALTED):
            return switch
        return _settle(operator=True, daily_loss=switch.paused_by_daily_loss)
    if command is KillCommand.RESUME:
        if state is not KillState.PAUSED:
            raise KillCommandRefused(f"cannot resume from {state}")
        if switch.paused_by_daily_loss:
            raise KillCommandRefused("the daily loss limit holds until 00:00 UTC")
        return KillSwitch()
    if state is not KillState.HALTED:
        raise KillCommandRefused("RESET_HALT is only valid when halted")
    return _settle(operator=True, daily_loss=switch.paused_by_daily_loss)


def apply_trigger(switch: KillSwitch, trigger: KillTrigger) -> KillSwitch:
    state = switch.state
    if trigger is KillTrigger.LEDGER_MISMATCH:
        return replace(switch, state=KillState.HALTED, halt_after_flatten=False)
    if trigger is KillTrigger.TOTAL_DRAWDOWN:
        if state is KillState.HALTED:
            return switch
        return replace(switch, state=KillState.FLATTENING, halt_after_flatten=True)
    if trigger is KillTrigger.DAILY_LOSS:
        if state in (KillState.RUNNING, KillState.PAUSED):
            return _settle(operator=switch.paused_by_operator, daily_loss=True)
        return replace(switch, paused_by_daily_loss=True)
    if trigger is KillTrigger.FLATTEN_COMPLETE:
        if state is not KillState.FLATTENING:
            return switch
        if switch.halt_after_flatten:
            return replace(switch, state=KillState.HALTED, halt_after_flatten=False)
        return _settle(operator=True, daily_loss=switch.paused_by_daily_loss)
    if state is KillState.PAUSED:
        return _settle(operator=switch.paused_by_operator, daily_loss=False)
    return replace(switch, paused_by_daily_loss=False)
