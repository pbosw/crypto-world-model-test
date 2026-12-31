"""A shell with fixture data, a logical clock and an adapter that checks the database."""

import asyncio
import sqlite3
import uuid
from collections.abc import AsyncIterator, Callable, Sequence
from decimal import Decimal
from pathlib import Path

import pytest
from msgspec.structs import replace

from bot.kernel.data_gate import DataGate
from bot.kernel.kernel import TradingKernel
from bot.kernel.risk_engine import StandardRiskEngine
from bot.kernel.sim_venue import SimVenue
from bot.kernel.strategies import make_strategy
from bot.live.shell import CoreShell, SimExecutionAdapter
from bot.storage.journal import Journal
from bot.storage.recovery import recover, restore_venue
from bot.storage.store import CoreStore, RunInfo
from bot.types.base import NS_PER_HOUR, NS_PER_MINUTE, NS_PER_SECOND, decode, encode
from bot.types.config import AppConfig, load_config
from bot.types.determinism import LogicalClock, SeededRngFactory
from bot.types.instruments import InstrumentSpec
from bot.types.interfaces import StrategyContext
from bot.types.kernel import (
    AnyKernelInput,
    CancelEffect,
    CommandInput,
    IncidentEffect,
    MarketInput,
    ReportInput,
    SubmitEffect,
    TimerInput,
)
from bot.types.market import (
    AnyMarketEvent,
    BarEvent,
    BarStatus,
    DataOrigin,
    FundingEvent,
    QuoteEvent,
)
from bot.types.orders import OrderIntent
from bot.types.portfolio import LedgerTxn, TargetWeight
from bot.types.risk import KillCommand

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/fixtures"
BASE = load_config([ROOT / "config/base.toml", ROOT / "config/smoke.toml", ROOT / "none"])
CONFIG = replace(BASE, strategy=replace(BASE.strategy, instruments=("BTC-USD.SPOT.KRAKEN",)))
SPECS = [
    decode(line, InstrumentSpec)
    for line in (FIXTURES / "instruments.jsonl").read_text().splitlines()[:1]
]
T0 = 1_798_761_600 * NS_PER_SECOND


class Source:
    """Fixture events. In run() it never ends; the tests also call the shell directly."""

    async def connect(self, instruments: Sequence[InstrumentSpec]) -> None: ...

    async def events(self) -> AsyncIterator[AnyMarketEvent]:
        await asyncio.Event().wait()
        yield load()[0]

    async def backfill(
        self, instrument: InstrumentSpec, start_ns: int, end_ns: int
    ) -> Sequence[BarEvent]:
        return ()

    def min_latency_ns(self) -> int | None:
        return None

    async def close(self) -> None: ...


class WatchedAdapter(SimExecutionAdapter):
    """Reads the database at the moment the shell sends an order."""

    def __init__(self, database: Path, venue: SimVenue, clock: LogicalClock) -> None:
        super().__init__(venue, clock)
        self.database = database
        self.stored: list[str] = []
        self.sent: list[str] = []

    async def submit(self, intent: OrderIntent) -> None:
        with sqlite3.connect(self.database) as reader:
            row = reader.execute(
                "SELECT state FROM orders WHERE client_order_id = ?", (intent.client_order_id,)
            ).fetchone()
        self.stored.append(row[0] if row else "absent")
        self.sent.append(intent.client_order_id)
        await super().submit(intent)


def load() -> list[AnyMarketEvent]:
    lines = (FIXTURES / "normal.jsonl").read_text().splitlines()
    events: list[AnyMarketEvent] = [decode(line, AnyMarketEvent) for line in lines]  # type: ignore[arg-type]
    return [e for e in events if e.instrument_id == SPECS[0].instrument_id]


def make_kernel(config: AppConfig, specs: Sequence[InstrumentSpec], start: int) -> TradingKernel:
    return TradingKernel(
        config, specs, make_strategy(config.strategy), StandardRiskEngine(config.risk), start
    )


def build(
    folder: Path, start: int = T0, venue: SimVenue | None = None
) -> tuple[CoreShell, CoreStore, WatchedAdapter, LogicalClock, list[str]]:
    """A new run on the files in the folder. Pass a venue that kept working during the stop."""
    clock = LogicalClock(start)
    store = CoreStore(folder / "core.sqlite", ROOT / "sql")
    journal = Journal(folder / "journal")
    recovered = recover(store, journal, "test", make_kernel)
    kernel = recovered[0] if recovered else make_kernel(CONFIG, SPECS, start)
    if venue is None:
        venue = SimVenue(CONFIG.simulator, SPECS, SeededRngFactory(1))
        restore_venue(venue, kernel, store)
    run = RunInfo(
        run_id=f"r{start}",
        mode=CONFIG.mode,
        account_id="paper-smoke",
        code_commit="test",
        config_json=encode(CONFIG),
        root_seed=1,
        started_ns=start,
        first_seq=(journal.last_seq() or 0) + 1,
    )
    store.begin_run(run, SPECS)
    adapter = WatchedAdapter(folder / "core.sqlite", venue, clock)
    logs: list[str] = []
    shell = CoreShell(
        kernel=kernel,
        source=Source(),
        adapter=adapter,
        gate=DataGate(SPECS),
        store=store,
        journal=journal,
        clock=clock,
        log=logs.append,
    )
    return shell, store, adapter, clock, logs


Built = tuple[CoreShell, CoreStore, WatchedAdapter, LogicalClock, list[str]]


@pytest.fixture(name="build")
def build_fixture() -> Callable[..., Built]:
    return build


@pytest.fixture(name="events")
def events_fixture() -> list[AnyMarketEvent]:
    return load()


PERP = decode((FIXTURES / "instruments.jsonl").read_bytes().splitlines()[2], InstrumentSpec)
ETH_PERP = replace(
    PERP, instrument_id="ETH-USD.PERP.COINBASE", base_asset="ETH", venue_symbol="ETH/USD"
)


class PerpRun:
    """A perp account with a simulated venue, chosen weights and one step per second."""

    decision_interval_ns = NS_PER_MINUTE

    def __init__(self, *specs: InstrumentSpec) -> None:
        self.specs = specs or (PERP,)
        strategy = replace(
            BASE.strategy,
            instruments=tuple(s.instrument_id for s in self.specs),
            max_weight_per_instrument=Decimal(1),
        )
        limits = replace(
            BASE.risk, max_perp_gross_leverage=Decimal(1), max_order_notional_usd=Decimal(20_000)
        )
        simulator = replace(
            BASE.simulator,
            reject_probability=0.0,
            disconnect_probability_per_hour=0.0,
            slippage_bps=Decimal(0),
        )
        self.config = replace(BASE, strategy=strategy, risk=limits, simulator=simulator)
        self.strategy_id = strategy.strategy_id
        self.weights = {s.instrument_id: Decimal(0) for s in self.specs}
        self.prices = {s.instrument_id: Decimal(100_000) for s in self.specs}
        self.size = Decimal(1000)
        self.quiet: set[str] = set()  # instruments without new quotes
        self.rate: Decimal | None = Decimal(0)
        self.now, self.seq = T0, 0
        self.kernel = self.fresh()
        self.venue = SimVenue(simulator, self.specs, SeededRngFactory(1))
        self.intents: list[OrderIntent] = []
        self.incidents: list[str] = []
        self.txns: list[LedgerTxn] = []
        self.crossed_zero = False
        self.store: CoreStore | None = None

    def decide(self, context: StrategyContext) -> tuple[TargetWeight, ...]:
        return tuple(
            TargetWeight(
                strategy_id=self.strategy_id, instrument_id=i, weight=w, ts_decision=context.now_ns
            )
            for i, w in self.weights.items()
        )

    def fresh(self) -> TradingKernel:
        engine = StandardRiskEngine(self.config.risk)
        return TradingKernel(self.config, self.specs, self, engine, T0)

    def use_store(self, path: Path) -> CoreStore:
        self.store = CoreStore(path, ROOT / "sql")
        run = RunInfo(
            run_id="r",
            mode=self.config.mode,
            account_id=self.config.account.account_id,
            code_commit="test",
            config_json=encode(self.config),
            root_seed=1,
            started_ns=T0,
            first_seq=1,
        )
        self.store.begin_run(run, self.specs)
        return self.store

    def restart(self) -> None:
        state = self.kernel.export_state()
        self.kernel = self.fresh()
        self.kernel.import_state(state)

    def held(self, instrument_id: str = PERP.instrument_id) -> Decimal:
        found = [p for p in self.kernel.snapshot().positions if p.instrument_id == instrument_id]
        return found[0].quantity if found else Decimal(0)

    def give(self, make: type[AnyKernelInput], **fields: object) -> None:
        before = {s.instrument_id: self.held(s.instrument_id) for s in self.specs}
        self.seq += 1
        item = make(seq=self.seq, ts=self.now, **fields)  # type: ignore[arg-type]
        effects = self.kernel.handle(item)
        for effect in effects:
            if isinstance(effect, SubmitEffect):
                self.intents.append(effect.intent)
                self.venue.submit(effect.intent, self.now)
            elif isinstance(effect, CancelEffect):
                self.venue.cancel(effect.client_order_id, self.now)
            elif isinstance(effect, IncidentEffect):
                self.incidents.append(effect.detail)
        changes = self.kernel.take_changes()
        self.txns += changes.ledger_txns
        if self.store is not None and (effects or not changes.is_empty()):
            self.store.commit(item, changes)
        self.crossed_zero |= any(self.held(i) * q < 0 for i, q in before.items())

    def market(self, event: AnyMarketEvent) -> None:
        self.venue.on_market(event)
        self.give(MarketInput, event=event)

    def command(self, command: KillCommand) -> None:
        number = str(uuid.UUID(int=self.seq))
        self.give(CommandInput, command_id=number, command=command, operator="t", reason="t")

    def step(self, seconds: int = 1) -> None:
        for _ in range(seconds):
            self.now += NS_PER_SECOND
            common = {"ts_available": self.now, "origin": DataOrigin.LIVE}
            for spec in self.specs:
                name, price = spec.instrument_id, self.prices[spec.instrument_id]
                if self.now % NS_PER_MINUTE == 0:
                    bar = BarEvent(
                        instrument_id=name,
                        ts_event=self.now,
                        interval_ns=NS_PER_MINUTE,
                        status=BarStatus.TRADED,
                        open=price,
                        high=price + 2,
                        low=price - 2,
                        close=price,
                        volume=self.size * 20,
                        trade_count=1,
                        **common,  # type: ignore[arg-type]
                    )
                    self.market(bar)
                if self.now % NS_PER_HOUR == 0 and self.rate is not None:
                    self.market(self.funding(self.rate, self.now, name))
                quote = QuoteEvent(
                    instrument_id=name,
                    ts_event=self.now,
                    bid_price=price - 1,
                    bid_quantity=self.size,
                    ask_price=price + 1,
                    ask_quantity=self.size,
                    **common,  # type: ignore[arg-type]
                )
                if name not in self.quiet:
                    self.market(quote)
            for report in self.venue.due_reports(self.now):
                self.give(ReportInput, report=report)
            self.give(TimerInput, clock_drift_ns=0)

    def funding(self, rate: Decimal, ts: int, name: str = PERP.instrument_id) -> FundingEvent:
        return FundingEvent(
            instrument_id=name,
            ts_event=ts,
            ts_available=max(self.now, ts),
            origin=DataOrigin.LIVE,
            rate=rate,
            mark_price=self.prices[name],
        )


@pytest.fixture
def perps() -> Callable[..., PerpRun]:
    return PerpRun


@pytest.fixture
def two_perps() -> PerpRun:
    return PerpRun(PERP, ETH_PERP)
