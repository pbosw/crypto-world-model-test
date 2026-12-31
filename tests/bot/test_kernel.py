import contextlib
import uuid
from collections.abc import Sequence
from decimal import Decimal as D
from pathlib import Path

import pytest
from msgspec.structs import replace

from bot.kernel.kernel import TradingKernel
from bot.kernel.risk_engine import StandardRiskEngine
from bot.kernel.strategies import make_strategy
from bot.types.base import NS_PER_HOUR, NS_PER_SECOND, decode
from bot.types.config import AppConfig, load_config
from bot.types.instruments import InstrumentSpec
from bot.types.kernel import (
    AnyKernelEffect,
    AnyKernelInput,
    CancelEffect,
    CommandInput,
    IncidentEffect,
    IncidentKind,
    MarketInput,
    ReportInput,
    SubmitEffect,
    TimerInput,
)
from bot.types.market import AnyMarketEvent, BarEvent, BarStatus, DataOrigin, QuoteEvent
from bot.types.orders import (
    ExecutionReport,
    Fill,
    Liquidity,
    OrderEventKind,
    OrderOrigin,
    OrderState,
    TimeInForce,
)
from bot.types.risk import KillCommand, KillState

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/fixtures"
BTC = "BTC-USD.SPOT.KRAKEN"
SPECS = [
    decode(line, InstrumentSpec)
    for line in (FIXTURES / "instruments.jsonl").read_text().splitlines()
]


def smoke(*instruments: str) -> AppConfig:
    config = load_config([ROOT / "config/base.toml", ROOT / "config/smoke.toml", ROOT / "none"])
    if instruments:
        config = replace(config, strategy=replace(config.strategy, instruments=instruments))
    return config


def load(name: str) -> list[AnyMarketEvent]:
    lines = (FIXTURES / name).read_text().splitlines()
    return [decode(line, AnyMarketEvent) for line in lines]  # type: ignore[arg-type]


class Runner:
    """Feeds a kernel and fills every order at once, at its decision price."""

    def __init__(self, config: AppConfig, start_ns: int, *, fills: bool = True) -> None:
        self.config, self.start_ns, self.fills = config, start_ns, fills
        self.kernel = self.fresh()
        self.seq = 0
        self.effects: list[AnyKernelEffect] = []

    def fresh(self) -> TradingKernel:
        strategy = make_strategy(self.config.strategy)
        engine = StandardRiskEngine(self.config.risk)
        return TradingKernel(self.config, SPECS[:2], strategy, engine, self.start_ns)

    def restart(self) -> None:
        state = self.kernel.export_state()
        self.kernel = self.fresh()
        self.kernel.import_state(state)

    def give(self, make: type[AnyKernelInput], ts: int, **fields: object) -> None:
        self.seq += 1
        effects = self.kernel.handle(make(seq=self.seq, ts=ts, **fields))  # type: ignore[arg-type]
        stored = {o.intent.client_order_id: o for o in self.kernel.take_changes().orders}
        self.effects += effects
        for effect in effects:
            if isinstance(effect, SubmitEffect):
                order = stored[effect.intent.client_order_id]
                assert order.state is OrderState.SUBMITTED
                if self.fills:
                    self.fill(effect, ts)

    def fill(self, effect: SubmitEffect, ts: int) -> None:
        intent = effect.intent
        fill = Fill(
            fill_id=f"f{self.seq}",
            client_order_id=intent.client_order_id,
            instrument_id=intent.instrument_id,
            side=intent.side,
            price=intent.limit_price or intent.decision_price,
            quantity=intent.quantity,
            liquidity=Liquidity.MAKER,
            fee_asset="USD",
            fee_amount=D(0),
            ts_event=ts,
            ts_available=ts,
        )
        self.report(intent.client_order_id, OrderEventKind.FULL_FILL, ts, fill)

    def report(
        self, client_order_id: str, kind: OrderEventKind, ts: int, fill: Fill | None = None
    ) -> None:
        report = ExecutionReport(
            report_id=f"r{self.seq}",
            client_order_id=client_order_id,
            kind=kind,
            venue_order_id="v",
            fill=fill,
            reason="",
            ts_event=ts,
            ts_available=ts,
        )
        self.give(ReportInput, ts, report=report)

    def command(self, command: KillCommand, ts: int) -> None:
        number = str(uuid.UUID(int=self.seq))
        self.give(
            CommandInput, ts, command_id=number, command=command, operator="test", reason="test"
        )

    def play(self, events: Sequence[AnyMarketEvent], restart_at: int | None = None) -> None:
        queue = list(events)
        now = self.start_ns
        while queue:
            now += NS_PER_SECOND
            while queue and queue[0].ts_available <= now:
                self.give(MarketInput, now, event=queue.pop(0))
            self.give(TimerInput, now, clock_drift_ns=0)
            if restart_at is not None and now >= restart_at:
                self.restart()
                restart_at = None

    def incidents(self, kind: IncidentKind) -> list[str]:
        return [e.detail for e in self.effects if isinstance(e, IncidentEffect) and e.kind is kind]

    def submits(self) -> list[SubmitEffect]:
        return [e for e in self.effects if isinstance(e, SubmitEffect)]


T0 = 1_798_761_600 * NS_PER_SECOND


def history(hours: int) -> list[AnyMarketEvent]:
    """Rising hourly bars that end at T0, with a different day each day."""
    bars: list[AnyMarketEvent] = []
    for n in range(hours):
        ts = T0 - (hours - 1 - n) * NS_PER_HOUR
        for spec, last in zip(SPECS[:2], (100_000, 4_000), strict=True):
            price = D(last) * (1000 - (hours - 1 - n) // 4 - n // 24 % 3) / 1000
            bars.append(
                BarEvent(
                    instrument_id=spec.instrument_id,
                    ts_event=ts,
                    ts_available=ts,
                    origin=DataOrigin.HISTORICAL_FILE,
                    interval_ns=NS_PER_HOUR,
                    status=BarStatus.TRADED,
                    open=price,
                    high=price,
                    low=price,
                    close=price,
                    volume=D(1),
                    trade_count=1,
                )
            )
    return bars


@pytest.mark.parametrize("strategy", ["buy-and-hold", "baseline-momentum"])
def test_same_inputs_give_the_same_hash_even_after_a_restart(strategy: str) -> None:
    config, events = smoke(), load("normal.jsonl")
    if strategy == "baseline-momentum":  # it needs 20 daily returns, so it starts with history
        config = replace(
            config,
            strategy=replace(
                config.strategy,
                strategy_id=strategy,
                bar_interval_minutes=60,
                decision_interval_minutes=60,
                lookback_bars=30 * 24,
            ),
            risk=replace(config.risk, max_order_notional_usd=D(200)),
        )
        events = [*history(30 * 24 + 1), *events]
    runs = []
    for restart_at in (None, None, T0 + 5432 * NS_PER_SECOND):
        run = Runner(config, T0)
        run.play(events, restart_at)
        runs.append((run.kernel.state_sha256(), run.effects))
    assert runs[0] == runs[1] == runs[2]
    assert len(run.submits()) > 10
    assert not run.incidents(IncidentKind.LEDGER_MISMATCH)


def test_crash_pauses_releases_at_midnight_and_halts() -> None:
    events = load("crash_over_midnight.jsonl")
    midnight = T0 + 86_400 * NS_PER_SECOND
    run = Runner(smoke(BTC), midnight - 1200 * NS_PER_SECOND)
    run.play(events)
    changes = run.incidents(IncidentKind.KILL_STATE_CHANGE)
    assert [c.split(" automatic")[0] for c in changes] == [
        "RUNNING to PAUSED, DAILY_LOSS",
        "PAUSED to RUNNING, UTC_DAY_ROLLOVER",
        "RUNNING to PAUSED, DAILY_LOSS",
        "PAUSED to FLATTENING, TOTAL_DRAWDOWN",
        "FLATTENING to HALTED, FLATTEN_COMPLETE",
    ]
    assert run.kernel.snapshot().gross_exposure_usd == 0
    assert run.submits()[-1].intent.origin is OrderOrigin.FLATTEN


def test_gaps_skip_decisions() -> None:
    run = Runner(smoke(BTC), T0)
    run.play(load("gaps.jsonl"))
    skipped = run.incidents(IncidentKind.DATA_GAP)
    # Two start-up minutes without enough history, then minutes 12 to 17 see a MISSING bar.
    assert skipped.count("decision skipped: missing bars") == 6
    outage = range(T0 + 720 * NS_PER_SECOND, T0 + 1080 * NS_PER_SECOND)
    assert not [e for e in run.submits() if e.intent.ts_decision in outage]


@pytest.mark.parametrize(("repaired_after", "decisions"), [(60, 1), (130, 0)])
def test_a_late_repair_at_midnight_no_longer_buys(repaired_after: int, decisions: int) -> None:
    base = smoke()
    strategy = replace(
        base.strategy,
        strategy_id="baseline-momentum",
        bar_interval_minutes=1440,
        decision_interval_minutes=1440,
        lookback_bars=28,
    )
    run = Runner(replace(base, strategy=strategy), T0 - NS_PER_HOUR)
    bars = [b for b in history(30 * 24 + 1) if isinstance(b, BarEvent)]
    events: list[AnyMarketEvent] = [b for b in bars if b.ts_event < T0]
    lost = T0 - 60 * NS_PER_SECOND
    for last in bars[-2:]:
        for close in range(T0 - 59 * 60 * NS_PER_SECOND, T0 + 1, 60 * NS_PER_SECOND):
            minute = replace(
                last,
                ts_event=close,
                ts_available=close + 2 * NS_PER_SECOND,
                origin=DataOrigin.LIVE,
                interval_ns=60 * NS_PER_SECOND,
            )
            if close != lost or last.instrument_id != BTC:
                events.append(minute)
                continue
            none = {"open": None, "high": None, "low": None, "close": None}
            events.append(
                replace(minute, status=BarStatus.MISSING, volume=D(0), trade_count=0, **none)
            )
            arrives = T0 + repaired_after * NS_PER_SECOND
            events.append(replace(minute, ts_available=arrives, origin=DataOrigin.BACKFILL))
        price = last.close
        assert price is not None
        for second in range(-60, 300, 5):
            ts = T0 + second * NS_PER_SECOND
            events.append(
                QuoteEvent(
                    instrument_id=last.instrument_id,
                    ts_event=ts,
                    ts_available=ts,
                    origin=DataOrigin.LIVE,
                    bid_price=price - 1,
                    bid_quantity=D(100),
                    ask_price=price + 1,
                    ask_quantity=D(100),
                )
            )
    events.sort(key=lambda e: e.ts_available)
    run.play(events)
    times = {e.intent.ts_decision for e in run.submits()}
    assert len(times) == decisions
    assert all(ts >= T0 + repaired_after * NS_PER_SECOND for ts in times)
    late = [d for d in run.incidents(IncidentKind.DATA_GAP) if d.startswith("decision is late")]
    assert len(late) == 1 - decisions
    assert not run.kernel.decision_is_late  # it was taken in the end


def test_expired_limit_becomes_one_market_order_and_cancel_all_stops_it() -> None:
    events = [e for e in load("normal.jsonl") if e.instrument_id == BTC]
    run = Runner(smoke(BTC), T0, fills=False)
    cut = T0 + 190 * NS_PER_SECOND
    run.play([e for e in events if e.ts_available <= cut])
    limits = run.submits()
    assert len(limits) == 2
    assert sum(e.intent.quantity * D(100000) for e in limits) < 5100
    now = run.kernel.now_ns
    run.report(limits[0].intent.client_order_id, OrderEventKind.EXPIRE, now)
    market = run.submits()[-1].intent
    assert market.time_in_force is TimeInForce.IOC
    quote = [e for e in events if isinstance(e, QuoteEvent) and e.ts_available <= cut][-1]
    worst = (quote.bid_price + quote.ask_price) / 2 * D("1.02")
    assert market.limit_price is not None and 0 <= worst - market.limit_price < D("0.1")
    assert market.decision_price == limits[0].intent.decision_price
    run.command(KillCommand.CANCEL_ALL, now)
    cancelled = {e.client_order_id for e in run.effects if isinstance(e, CancelEffect)}
    assert cancelled == {limits[1].intent.client_order_id, market.client_order_id}
    count = len(run.submits())
    for client_order_id in sorted(cancelled):
        run.report(client_order_id, OrderEventKind.CANCEL_ACK, now)
    run.give(TimerInput, now + NS_PER_SECOND, clock_drift_ns=0)
    assert len(run.submits()) == count
    assert run.kernel.kill_switch.state is KillState.PAUSED


def test_unexplained_report_halts() -> None:
    run = Runner(smoke(BTC), T0)
    run.report(str(uuid.UUID(int=9)), OrderEventKind.ACK, T0)
    assert run.kernel.kill_switch.state is KillState.HALTED
    with pytest.raises(RuntimeError):
        run.kernel.handle(TimerInput(seq=run.seq + 2, ts=T0, clock_drift_ns=0))


def test_a_lookback_that_can_never_trade_is_refused() -> None:
    config = load_config([ROOT / "config/base.toml", ROOT / "none"])
    for minutes, bars, ok in (
        (60, 523, False),
        (60, 524, True),
        (1440, 19, False),
        (1440, 28, True),
    ):
        strategy = replace(
            config.strategy,
            bar_interval_minutes=minutes,
            decision_interval_minutes=minutes,
            lookback_bars=bars,
        )
        with contextlib.nullcontext() if ok else pytest.raises(ValueError, match="too short"):
            Runner(replace(config, strategy=strategy), T0)
