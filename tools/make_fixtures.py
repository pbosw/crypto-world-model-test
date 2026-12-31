"""Write the edge-case fixture pack. The same code always writes the same bytes.

uv run python tools/make_fixtures.py          write the pack
uv run python tools/make_fixtures.py --check  fail if the stored pack differs
"""

from __future__ import annotations

import hashlib
import json
import sys
import uuid
from collections.abc import Sequence
from decimal import Decimal as D
from pathlib import Path

from bot.types.base import NS_PER_DAY, NS_PER_HOUR, NS_PER_MINUTE, NS_PER_SECOND, encode
from bot.types.determinism import SeededRngFactory
from bot.types.instruments import (
    AssetClass,
    CalendarId,
    FeeSchedule,
    InstrumentSpec,
    InstrumentStatus,
    PerpTerms,
)
from bot.types.market import (
    AnyMarketEvent,
    BarEvent,
    BarStatus,
    DataOrigin,
    FeedState,
    FeedStatusEvent,
    FundingEvent,
    QuoteEvent,
    TradeEvent,
)
from bot.types.orders import ExecutionReport, Fill, Liquidity, OrderEventKind, Side

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures"
T0 = 1_798_761_600 * NS_PER_SECOND  # 2027-01-01T00:00:00Z
BTC, ETH = "BTC-USD.SPOT.KRAKEN", "ETH-USD.SPOT.KRAKEN"
PERP = "BTC-USD.PERP.COINBASE"
LATENCY = 50_000_000
FIX = DataOrigin.FIXTURE
RNG = SeededRngFactory(20261224)


def fees(maker: str, taker: str) -> FeeSchedule:
    return FeeSchedule(
        maker_bps=D(maker),
        taker_bps=D(taker),
        source_url="https://example.com/fixture",
        retrieved_on="2026-12-24",
    )


def spec(instrument_id: str, price: str, step: str, minimum: str, notional: str) -> InstrumentSpec:
    symbol, asset_class, venue = instrument_id.split(".")
    base, quote = symbol.split("-")
    kind = AssetClass(asset_class)
    terms = PerpTerms(
        contract_multiplier=D("0.01"),
        funding_interval_ns=NS_PER_HOUR,
        initial_margin_rate=D("0.20"),
        maintenance_margin_rate=D("0.10"),
    )
    return InstrumentSpec(
        instrument_id=instrument_id,
        asset_class=kind,
        venue=venue,
        venue_symbol=f"{base}/{quote}",
        base_asset=base,
        quote_asset=quote,
        price_increment=D(price),
        quantity_increment=D(step),
        min_quantity=D(minimum),
        min_notional=D(notional),
        fees=fees("40", "80"),
        calendar=CalendarId.CRYPTO_24_7,
        status=InstrumentStatus.ACTIVE,
        valid_from=0,
        perp=terms if kind is AssetClass.PERP else None,
    )


INSTRUMENTS = [
    spec(BTC, "0.1", "0.00000001", "0.0001", "0.5"),
    spec(ETH, "0.01", "0.00000001", "0.001", "0.5"),
    spec(PERP, "1", "1", "1", "0"),
]


def bar(instrument: str, close_ns: int, prices: Sequence[D], volume: str = "10") -> BarEvent:
    o, h, low, c = prices
    return BarEvent(
        instrument_id=instrument,
        ts_event=close_ns,
        ts_available=close_ns + 2 * NS_PER_SECOND,
        origin=FIX,
        interval_ns=NS_PER_MINUTE,
        status=BarStatus.TRADED,
        open=o,
        high=h,
        low=low,
        close=c,
        volume=D(volume),
        trade_count=20,
    )


def empty_bar(instrument: str, close_ns: int, status: BarStatus, price: D | None) -> BarEvent:
    return BarEvent(
        instrument_id=instrument,
        ts_event=close_ns,
        ts_available=close_ns + 2 * NS_PER_SECOND,
        origin=FIX,
        interval_ns=NS_PER_MINUTE,
        status=status,
        open=price,
        high=price,
        low=price,
        close=price,
        volume=D(0),
        trade_count=0,
    )


def quote(instrument: str, ts: int, mid: D, half: str = "0.5", size: str = "5") -> QuoteEvent:
    return QuoteEvent(
        instrument_id=instrument,
        ts_event=ts,
        ts_available=ts + LATENCY,
        origin=FIX,
        bid_price=mid - D(half),
        bid_quantity=D(size),
        ask_price=mid + D(half),
        ask_quantity=D(size),
    )


def status(instrument: str, ts: int, state: FeedState) -> FeedStatusEvent:
    return FeedStatusEvent(
        instrument_id=instrument,
        ts_event=ts,
        ts_available=ts + LATENCY,
        origin=FIX,
        state=state,
        detail="fixture",
    )


def path(name: str, start: str, minutes: int, drift: str, step: str) -> list[D]:
    """Reproducible random walk, rounded to the price increment of 0.1."""
    rng = RNG.stream(name)
    price, out = D(start), []
    for _ in range(minutes + 1):
        out.append(price)
        move = D(drift) + D(rng.randint(-10, 10)) * D(step) / 10
        price = (price * (1 + move)).quantize(D("0.1"))
    return out


def walk(instrument: str, closes: list[D], t0: int = T0) -> list[AnyMarketEvent]:
    events: list[AnyMarketEvent] = []
    for i in range(1, len(closes)):
        o, c = closes[i - 1], closes[i]
        end = t0 + i * NS_PER_MINUTE
        events.append(quote(instrument, end - 30 * NS_PER_SECOND, o))
        events.append(bar(instrument, end, (o, max(o, c) + 1, min(o, c) - 1, c)))
        events.append(quote(instrument, end + 3 * NS_PER_SECOND, c))
    return events


def normal() -> list[AnyMarketEvent]:
    btc = walk(BTC, path("normal.btc", "100000.0", 180, "0.0001", "0.0005"))
    return btc + walk(ETH, path("normal.eth", "4000.0", 180, "0.00005", "0.0007"))


def gaps() -> list[AnyMarketEvent]:
    closes = path("gaps", "100000.0", 30, "0", "0.0003")
    kept = [
        e
        for e in walk(BTC, closes)
        if not T0 + 9 * NS_PER_MINUTE < e.ts_event < T0 + 16 * NS_PER_MINUTE
    ]
    extra: list[AnyMarketEvent] = [
        empty_bar(BTC, T0 + 10 * NS_PER_MINUTE, BarStatus.NO_TRADE, closes[9]),
        empty_bar(BTC, T0 + 11 * NS_PER_MINUTE, BarStatus.NO_TRADE, closes[9]),
        status(BTC, T0 + 11 * NS_PER_MINUTE + NS_PER_SECOND, FeedState.DISCONNECTED),
        *(
            empty_bar(BTC, T0 + m * NS_PER_MINUTE, BarStatus.MISSING, None)
            for m in (12, 13, 14, 15)
        ),
        status(BTC, T0 + 15 * NS_PER_MINUTE + NS_PER_SECOND, FeedState.HEALTHY),
    ]
    return kept + extra


def raw_ticks() -> list[AnyMarketEvent]:
    """Input for the data gate: a duplicate, a one-tick spike, a late trade and a real jump."""

    def trade(number: int, second: int, price: str, late: int = 0) -> TradeEvent:
        ts = T0 + second * NS_PER_SECOND
        return TradeEvent(
            instrument_id=BTC,
            ts_event=ts,
            ts_available=ts + LATENCY + late * NS_PER_SECOND,
            origin=FIX,
            venue_trade_id=str(number),
            price=D(price),
            quantity=D("0.01"),
        )

    events: list[AnyMarketEvent] = [status(BTC, T0, FeedState.HEALTHY)]
    events += [trade(n, n * 5, f"{100000 + n}.0") for n in range(1, 11)]
    events += [trade(10, 50, "100010.0"), trade(11, 55, "150000.0"), trade(12, 58, "100012.0")]
    events += [trade(13, 59, "100013.0", late=30), trade(14, 65, "100014.0")]
    events += [
        quote(BTC, T0 + 70 * NS_PER_SECOND + i * 100_000_000, D("100014.0")) for i in range(5)
    ]
    events += [quote(BTC, T0 + (80 + i) * NS_PER_SECOND, D("88000.0")) for i in range(5)]
    return events


def thin_book() -> list[AnyMarketEvent]:
    """Quoted sizes and bar volumes small enough to force partial fills."""
    events: list[AnyMarketEvent] = []
    for i in range(1, 21):
        end = T0 + i * NS_PER_MINUTE
        mid = D("100000.0") - 5 * i
        events.append(quote(BTC, end - 30 * NS_PER_SECOND, mid, size="0.002"))
        events.append(bar(BTC, end, (mid + 5, mid + 6, mid - 6, mid), volume="0.05"))
    return events


def funding() -> list[AnyMarketEvent]:
    events: list[AnyMarketEvent] = []
    marks = ["100000", "101000", "99000", "80000"]
    for hour, (rate, mark) in enumerate(
        zip(["0.0001", "-0.0002", "0", "0.0003"], marks, strict=True), 1
    ):
        ts = T0 + hour * NS_PER_HOUR
        common = {
            "instrument_id": PERP,
            "ts_event": ts,
            "ts_available": ts + LATENCY,
            "origin": FIX,
        }
        events.append(quote(PERP, ts, D(mark), half="1", size="100"))
        events.append(FundingEvent(**common, rate=D(rate), mark_price=D(mark)))  # type: ignore[arg-type]
    return events


def feed_loss() -> list[AnyMarketEvent]:
    """Healthy, then silent with no disconnect message, then disconnected, then healthy."""
    closes = path("feed_loss", "100000.0", 20, "0", "0.0002")
    silent = (T0 + 5 * NS_PER_MINUTE, T0 + 12 * NS_PER_MINUTE)
    events = [e for e in walk(BTC, closes) if not silent[0] < e.ts_event < silent[1]]
    events.append(status(BTC, T0, FeedState.HEALTHY))
    events.append(status(BTC, T0 + 9 * NS_PER_MINUTE, FeedState.DISCONNECTED))
    events.append(status(BTC, T0 + 12 * NS_PER_MINUTE, FeedState.HEALTHY))
    return events


def crash_over_midnight() -> list[AnyMarketEvent]:
    """Falls 5% before 00:00 UTC, recovers a little, then falls 35% the next day."""
    start = T0 + NS_PER_DAY - 20 * NS_PER_MINUTE
    closes = [D("100000.0")] * 5
    closes += [D(100000 - 1000 * i) for i in range(1, 6)] + [D("95500.0")] * 15
    closes += [D(95500 - 2200 * i) for i in range(1, 16)]
    return walk(BTC, [c.quantize(D("0.1")) for c in closes], start)


def reports() -> list[ExecutionReport]:
    """Scripted venue messages for the order manager. Each order ID is one situation."""
    out: list[ExecutionReport] = []
    k = OrderEventKind

    def add(
        case: int, kind: OrderEventKind, second: int, fill: tuple[str, str] | None = None
    ) -> None:
        order = str(uuid.UUID(int=case, version=4))
        ts = T0 + second * NS_PER_SECOND
        item = None
        if fill is not None:
            item = Fill(
                fill_id=fill[0],
                client_order_id=order,
                instrument_id=BTC,
                side=Side.BUY,
                price=D("100000.0"),
                quantity=D(fill[1]),
                liquidity=Liquidity.TAKER,
                fee_asset="USD",
                fee_amount=D(fill[1]) * 100000 * D("0.008"),
                ts_event=ts,
                ts_available=ts + LATENCY,
            )
        out.append(
            ExecutionReport(
                report_id=f"r{len(out) + 1}",
                client_order_id=order,
                kind=kind,
                venue_order_id=f"V{case}",
                fill=item,
                reason="insufficient funds" if kind is k.VENUE_REJECT else "",
                ts_event=ts,
                ts_available=ts + LATENCY,
            )
        )

    # 1: normal partial then full. 2: rejected. 3: fill arrives before the acknowledgement.
    (
        add(1, k.ACK, 1),
        add(1, k.PARTIAL_FILL, 2, ("f1", "0.004")),
        add(1, k.FULL_FILL, 3, ("f2", "0.006")),
    )
    add(2, k.VENUE_REJECT, 1)
    (
        add(3, k.PARTIAL_FILL, 1, ("f3", "0.004")),
        add(3, k.ACK, 2),
        add(3, k.FULL_FILL, 3, ("f4", "0.006")),
    )
    # 4: the same fill is delivered twice. 5: a fill races a cancel request sent at second 2.
    (
        add(4, k.ACK, 1),
        add(4, k.PARTIAL_FILL, 2, ("f5", "0.004")),
        add(4, k.PARTIAL_FILL, 2, ("f5", "0.004")),
    )
    add(5, k.ACK, 1), add(5, k.PARTIAL_FILL, 3, ("f6", "0.004")), add(5, k.CANCEL_ACK, 4)
    # 6: a new fill after a confirmed cancel. This must halt the kernel.
    add(6, k.ACK, 1), add(6, k.CANCEL_ACK, 3), add(6, k.PARTIAL_FILL, 4, ("f7", "0.004"))
    return out


SCENARIOS = {
    "normal": (normal, "180 minutes of BTC and ETH bars and quotes"),
    "gaps": (gaps, "two NO_TRADE bars, then four MISSING bars during a disconnect"),
    "raw_ticks": (raw_ticks, "duplicate trade, one-tick spike, late trade, real 12% jump"),
    "thin_book": (thin_book, "small quote sizes and volumes that force partial fills"),
    "funding": (funding, "positive, negative and zero perp funding, then a 19% mark drop"),
    "feed_loss": (feed_loss, "silent feed, disconnect and recovery"),
    "crash_over_midnight": (crash_over_midnight, "2% daily and 15% total loss across 00:00 UTC"),
}


def lines(items: Sequence[object]) -> bytes:
    return b"".join(encode(item) + b"\n" for item in items)


def build() -> dict[str, bytes]:
    files = {"instruments.jsonl": lines(INSTRUMENTS), "execution_reports.jsonl": lines(reports())}
    described = {
        "instruments.jsonl": "two spot pairs and one perp",
        "execution_reports.jsonl": "scripted reports for six order situations",
    }
    for name, (make, text) in SCENARIOS.items():
        events = sorted(
            make(), key=lambda e: (e.ts_available, e.ts_event, e.instrument_id, encode(e))
        )
        files[f"{name}.jsonl"] = lines(events)
        described[f"{name}.jsonl"] = text
    manifest = {
        name: {
            "description": described[name],
            "lines": data.count(b"\n"),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        for name, data in sorted(files.items())
    }
    files["manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    return files


def main() -> int:
    files = build()
    if "--check" in sys.argv[1:]:
        changed = [
            n for n, d in files.items() if not (OUT / n).exists() or (OUT / n).read_bytes() != d
        ]
        print("fixtures match" if not changed else f"fixtures differ: {', '.join(changed)}")
        return 1 if changed else 0
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (OUT / name).write_bytes(data)
    print(f"wrote {len(files)} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
