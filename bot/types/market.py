"""Market data events. ts_event is when it happened; ts_available is when we could know it."""

from __future__ import annotations

from decimal import Decimal
from enum import StrEnum

from bot.types.base import (
    Frozen,
    InstrumentId,
    TsNs,
    require,
    require_non_negative,
    require_positive,
)


class BarStatus(StrEnum):
    TRADED = "TRADED"
    NO_TRADE = "NO_TRADE"  # the venue was up and nothing traded
    MISSING = "MISSING"  # we do not know what happened


class DataOrigin(StrEnum):
    LIVE = "LIVE"
    BACKFILL = "BACKFILL"
    HISTORICAL_FILE = "HISTORICAL_FILE"
    FIXTURE = "FIXTURE"


class MarketEvent(Frozen, tag_field="type", frozen=True, kw_only=True):
    instrument_id: InstrumentId
    ts_event: TsNs
    ts_available: TsNs
    origin: DataOrigin

    def __post_init__(self) -> None:
        require(self.ts_available >= self.ts_event, "data cannot be available before it happens")


class BarEvent(MarketEvent, tag="bar", frozen=True, kw_only=True):
    """ts_event is the bar's close. Prices are None only when status is MISSING."""

    interval_ns: TsNs
    status: BarStatus
    open: Decimal | None
    high: Decimal | None
    low: Decimal | None
    close: Decimal | None
    volume: Decimal
    trade_count: int

    def __post_init__(self) -> None:
        super().__post_init__()
        require(self.interval_ns > 0, "interval_ns must be above zero")
        require(self.ts_event % self.interval_ns == 0, "bar close must align to its interval")
        require_non_negative("volume", self.volume)
        require(self.trade_count >= 0, "trade_count must be zero or more")
        prices = (self.open, self.high, self.low, self.close)
        if self.status is BarStatus.MISSING:
            require(all(p is None for p in prices), "a missing bar has no prices")
            require(self.volume == 0 and self.trade_count == 0, "a missing bar has no volume")
            return
        for name, price in zip(("open", "high", "low", "close"), prices, strict=True):
            require(price is not None, f"{name} is required")
            assert price is not None
            require_positive(name, price)
        assert self.open and self.high and self.low and self.close
        require(self.low <= min(self.open, self.close), "low is above open or close")
        require(self.high >= max(self.open, self.close), "high is below open or close")
        if self.status is BarStatus.NO_TRADE:
            require(self.volume == 0 and self.trade_count == 0, "a no-trade bar has no volume")
            require(self.open == self.high == self.low == self.close, "a no-trade bar is flat")


class QuoteEvent(MarketEvent, tag="quote", frozen=True, kw_only=True):
    bid_price: Decimal
    bid_quantity: Decimal
    ask_price: Decimal
    ask_quantity: Decimal

    def __post_init__(self) -> None:
        super().__post_init__()
        require_positive("bid_price", self.bid_price)
        require_positive("ask_price", self.ask_price)
        require_non_negative("bid_quantity", self.bid_quantity)
        require_non_negative("ask_quantity", self.ask_quantity)
        require(self.ask_price > self.bid_price, "quote is crossed or locked")


class TradeEvent(MarketEvent, tag="trade", frozen=True, kw_only=True):
    venue_trade_id: str
    price: Decimal
    quantity: Decimal

    def __post_init__(self) -> None:
        super().__post_init__()
        require_positive("price", self.price)
        require_positive("quantity", self.quantity)


class FundingEvent(MarketEvent, tag="funding", frozen=True, kw_only=True):
    """A positive rate means long positions pay short positions."""

    rate: Decimal
    mark_price: Decimal

    def __post_init__(self) -> None:
        super().__post_init__()
        require(self.rate.is_finite(), "rate must be finite")
        require_positive("mark_price", self.mark_price)


class FeedState(StrEnum):
    HEALTHY = "HEALTHY"
    STALE = "STALE"
    DISCONNECTED = "DISCONNECTED"
    MAINTENANCE = "MAINTENANCE"


class FeedStatusEvent(MarketEvent, tag="feed_status", frozen=True, kw_only=True):
    state: FeedState
    detail: str


AnyMarketEvent = BarEvent | QuoteEvent | TradeEvent | FundingEvent | FeedStatusEvent
