from decimal import Decimal
from pathlib import Path

import pytest

from bot.kernel.bar_builder import MinuteBarBuilder, aggregate_bars
from bot.kernel.data_gate import DataGate, GateFinding
from bot.types.base import NS_PER_MINUTE, NS_PER_SECOND, decode
from bot.types.instruments import InstrumentSpec
from bot.types.kernel import IncidentKind
from bot.types.market import (
    AnyMarketEvent,
    BarEvent,
    BarStatus,
    DataOrigin,
    FeedState,
    QuoteEvent,
    TradeEvent,
)

FIXTURES = Path(__file__).resolve().parents[2] / "tests/fixtures"
T0 = 1_798_761_600 * NS_PER_SECOND


def load(name: str) -> list[AnyMarketEvent]:
    lines = (FIXTURES / name).read_text().splitlines()
    return [decode(line, AnyMarketEvent) for line in lines]  # type: ignore[arg-type]


def test_raw_ticks() -> None:
    specs = [
        decode(line, InstrumentSpec)
        for line in (FIXTURES / "instruments.jsonl").read_text().splitlines()
    ]
    gate = DataGate(specs)
    out: list[AnyMarketEvent] = []
    findings: list[GateFinding] = []
    events = load("raw_ticks.jsonl")
    for second in range(130):
        now = T0 + second * NS_PER_SECOND
        while events and events[0].ts_available <= now:
            result = gate.on_event(events.pop(0))
            out += result.accepted
            findings += result.findings
        result = gate.on_time(now)
        for event in result.accepted:
            assert event.ts_available <= now
        out += result.accepted
    assert [f.kind for f in findings] == [IncidentKind.BAD_TICK, IncidentKind.DATA_GAP]
    assert "150000" in findings[0].detail
    assert not any(isinstance(e, TradeEvent) for e in out)
    first, second_bar = [e for e in out if isinstance(e, BarEvent)]
    assert (first.trade_count, first.high, first.close) == (11, Decimal(100012), Decimal(100012))
    assert second_bar.trade_count == 1
    mids = [e.bid_price + Decimal("0.5") for e in out if isinstance(e, QuoteEvent)]
    assert mids == [Decimal(100014)] + [Decimal(88000)] * 5


def test_gap_statuses_survive_aggregation() -> None:
    bars = {e.ts_event: e for e in load("gaps.jsonl") if isinstance(e, BarEvent)}

    def five(end: int) -> BarEvent:
        parts = [bars[T0 + m * NS_PER_MINUTE] for m in range(end - 4, end + 1)]
        return aggregate_bars(parts, 5 * NS_PER_MINUTE)

    assert five(10).status is BarStatus.TRADED
    assert five(15).status is BarStatus.MISSING
    assert five(5).ts_available == bars[T0 + 5 * NS_PER_MINUTE].ts_available
    no_trade = [bars[T0 + 10 * NS_PER_MINUTE]]
    assert aggregate_bars(no_trade, NS_PER_MINUTE).status is BarStatus.NO_TRADE
    with pytest.raises(ValueError, match="consecutive"):
        aggregate_bars([bars[T0 + m * NS_PER_MINUTE] for m in (1, 2, 3, 3, 5)], 5 * NS_PER_MINUTE)


def test_partly_observed_minute_is_missing() -> None:
    builder = MinuteBarBuilder("BTC-USD.SPOT.KRAKEN", DataOrigin.FIXTURE)
    builder.on_feed_state(FeedState.HEALTHY, T0)

    def trade(second: int) -> None:
        ts = T0 + second * NS_PER_SECOND
        builder.on_trade(
            TradeEvent(
                instrument_id="BTC-USD.SPOT.KRAKEN",
                ts_event=ts,
                ts_available=ts,
                origin=DataOrigin.FIXTURE,
                venue_trade_id=str(second),
                price=Decimal(100),
                quantity=Decimal(1),
            )
        )

    trade(60)  # exactly on the close, so it belongs to the first minute
    trade(130)
    builder.on_feed_state(FeedState.DISCONNECTED, T0 + 140 * NS_PER_SECOND)
    builder.on_feed_state(FeedState.HEALTHY, T0 + 150 * NS_PER_SECOND)
    bars = builder.on_time(T0 + 242 * NS_PER_SECOND)
    assert [b.status.value for b in bars] == ["TRADED", "NO_TRADE", "MISSING", "MISSING"]
