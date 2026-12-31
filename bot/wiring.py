"""Builds one running paper-trading process from configuration."""

from __future__ import annotations

import asyncio
import fcntl
import sqlite3
import subprocess
import uuid
from collections.abc import Mapping
from pathlib import Path

from msgspec.structs import replace

from bot.daily import GLOBAL, US, coin_of
from bot.kernel.data_gate import DataGate
from bot.kernel.sim_venue import SimVenue
from bot.kernel.strategies import MODEL_STRATEGY
from bot.live.control_server import ControlServer
from bot.live.feed_recovery import HistoryLoader
from bot.live.shell import CoreShell, SimExecutionAdapter
from bot.live.system_clock import SystemClock, monotonic_ns
from bot.live.watchdog import SystemdNotifier
from bot.storage.daily_store import DailyStore
from bot.storage.journal import Journal
from bot.storage.market_store import MarketStore
from bot.storage.recovery import (
    RecoveryRefused,
    record_refusal,
    recover,
    restore_venue,
    standard_kernel,
)
from bot.storage.store import CoreStore, RunInfo
from bot.types.base import NS_PER_MINUTE, NS_PER_SECOND, decode, encode
from bot.types.config import AppConfig
from bot.types.determinism import SeededRngFactory
from bot.types.instruments import InstrumentSpec
from bot.types.mode import ExecutionMode, check_boot
from bot.venues.binance_us_market import BinanceUsMarketData, fetch_rules, tradable
from bot.venues.coinbase_instruments import fetch_coinbase_instruments
from bot.venues.coinbase_market import CoinbaseMarketData
from bot.venues.feed import LiveFeed
from bot.venues.kraken_instruments import fetch_kraken_instruments
from bot.venues.kraken_market import KrakenMarketData
from bot.wishes import LabWisher

ROOT = Path(__file__).resolve().parents[1]
MAX_CLOCK_BEHIND_NS = 5 * NS_PER_SECOND
_RUN_NAMESPACE = uuid.UUID("3f1e8a52-5a0d-5a6f-8c55-7a5d1d0f3b90")


class StartRefused(RuntimeError):
    """Exit with status 78: starting again without a change cannot help."""


def code_commit() -> str:
    """Recovery compares it, so an unknown version is refused. Git does not trust a folder of
    another user, as on a server. A folder without Git needs a file COMMIT."""
    command = ["git", "-c", f"safe.directory={ROOT}", "rev-parse", "HEAD"]
    try:
        found = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
        commit = found.stdout.strip()
    except OSError:  # Git is not installed
        commit = ""
    stamp = ROOT / "COMMIT"
    if not commit and stamp.exists():
        commit = stamp.read_text(encoding="utf-8").strip()
    if not commit:
        raise StartRefused(f"the version of the code is unknown: no Git and no {stamp}")
    return commit


async def load_coins(
    config: AppConfig, last: RunInfo | None, now_ns: int
) -> tuple[AppConfig, tuple[InstrumentSpec, ...]]:
    """For a model of the lab: every coin that Binance.US trades now and that the model can know,
    and those of the last run, because the account can hold them."""
    fees = config.fees.get("BINANCEUS.SPOT")
    if fees is None:
        raise StartRefused("fees for BINANCEUS.SPOT are not configured")
    try:
        rules = await fetch_rules(fees, now_ns)
    except (OSError, ValueError) as error:
        raise StartRefused(f"Binance.US did not send its trading rules: {error}") from error
    names = frozenset(f"{c}USDT" for c in rules)
    seen = {n.removesuffix(GLOBAL) for n in DailyStore(ROOT / "var" / "market").instruments()}
    chosen = {
        s.instrument_id
        for s in tradable(rules.values())
        if s.base_asset in seen and coin_of(f"{s.base_asset}USDT", names) is not None
    }
    if last is not None:
        chosen |= set(decode(last.config_json, AppConfig).strategy.instruments)
    gone = sorted(i for i in chosen if i.removesuffix(US) not in rules)
    if gone or not chosen:
        raise StartRefused(f"Binance.US has no rules for {', '.join(gone) or 'any coin'}")
    ids = tuple(sorted(chosen))
    specs = tuple(rules[i.removesuffix(US)] for i in ids)
    return replace(config, strategy=replace(config.strategy, instruments=ids)), specs


async def load_instruments(config: AppConfig, now_ns: int) -> tuple[InstrumentSpec, ...]:
    ids = config.strategy.instruments
    kinds = {i.split(".", 1)[1] for i in ids}
    if kinds not in ({"SPOT.KRAKEN"}, {"PERP.COINBASE"}):
        raise StartRefused("an account trades either Kraken spot or Coinbase perps")
    (kind,) = kinds
    fees = config.fees.get(f"{kind.split('.')[1]}.{kind.split('.')[0]}")
    if fees is None:
        raise StartRefused(f"fees for {kind} are not configured")
    if kind == "SPOT.KRAKEN":
        symbols = [i.split(".")[0].replace("-", "/") for i in ids]
        return await fetch_kraken_instruments(symbols, fees, now_ns)
    try:
        return await fetch_coinbase_instruments(ids, fees, now_ns)
    except ValueError as error:
        raise StartRefused(str(error)) from error


def check_last_run(config: AppConfig, last: RunInfo | None) -> None:
    if last is None:
        return
    old = decode(last.config_json, AppConfig)
    if config.strategy.strategy_id == MODEL_STRATEGY == old.strategy.strategy_id:
        # New coins may be added, and load_coins keeps the old ones.
        same = (old.mode, old.account.account_id, old.strategy.model)
        if same != (config.mode, config.account.account_id, config.strategy.model):
            raise StartRefused(f"{config.paths.state_dir} holds the account of another model")
        return
    before = (last.mode, last.account_id, sorted(old.strategy.instruments))
    if before != (config.mode, config.account.account_id, sorted(config.strategy.instruments)):
        raise StartRefused(
            f"{config.paths.state_dir} holds a run with another mode, account or instrument list."
            " Use another state_dir"
        )


def start_clock(journal: Journal) -> SystemClock:
    floor = journal.last_ts() or 0
    if SystemClock().now_ns() < floor - MAX_CLOCK_BEHIND_NS:
        raise RecoveryRefused("the computer's clock is more than 5 seconds behind the journal")
    return SystemClock(floor)


async def run_app(config: AppConfig, environ: Mapping[str, str], stop: asyncio.Event) -> None:
    check_boot(config.mode, environ)
    if config.mode is not ExecutionMode.PAPER_SIM:
        raise StartRefused(f"{config.mode.value} is not available yet")
    state_dir = Path(config.paths.state_dir)
    state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (state_dir / "core.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise StartRefused(f"another core already uses {state_dir}") from None
        await run_locked(config, state_dir, stop, SystemdNotifier(environ))


async def run_locked(
    config: AppConfig, state_dir: Path, stop: asyncio.Event, notifier: SystemdNotifier
) -> None:
    store: CoreStore | None = None
    journal: Journal | None = None
    try:
        try:
            store = CoreStore(state_dir / "core.sqlite", ROOT / "sql")
            journal = Journal(state_dir / "journal")
        except (RuntimeError, sqlite3.DatabaseError) as error:
            raise RecoveryRefused(str(error)) from error
        await run_core(config, store, journal, stop, notifier)
    except RecoveryRefused as refused:
        seq = (journal.last_seq() if journal is not None else None) or 0
        record_refusal(store, state_dir, refused, seq, SystemClock().now_ns())
        raise StartRefused("\n".join(refused.differences)) from refused
    finally:
        if journal is not None:
            journal.close()
        if store is not None:
            store.close()


async def run_core(
    config: AppConfig,
    store: CoreStore,
    journal: Journal,
    stop: asyncio.Event,
    notifier: SystemdNotifier,
) -> None:
    clock = start_clock(journal)
    rng = SeededRngFactory(config.simulator.root_seed)
    last = store.last_run()
    check_last_run(config, last)
    commit = code_commit()
    recovered = recover(store, journal, commit, standard_kernel)
    started = clock.now_ns()
    chosen = config.strategy.strategy_id == MODEL_STRATEGY
    if chosen:
        config, specs = await load_coins(config, last, started)
    else:
        specs = await load_instruments(config, started)
    kernel, venue = standard_kernel(config, specs, started), SimVenue(config.simulator, specs, rng)
    if recovered is not None:
        kernel.import_state(recovered[0].export_state())
        restore_venue(venue, kernel, store)
        print(encode(recovered[1]).decode(), flush=True)
    store.begin_run(
        RunInfo(
            run_id=str(uuid.uuid5(_RUN_NAMESPACE, f"{config.account.account_id}{started}")),
            mode=config.mode,
            account_id=config.account.account_id,
            code_commit=commit,
            config_json=encode(config),
            root_seed=config.simulator.root_seed,
            started_ns=started,
            first_seq=(journal.last_seq() or 0) + 1,
        ),
        specs,
    )
    source: LiveFeed
    if specs[0].perp is not None:
        source = CoinbaseMarketData(clock, rng)
    elif chosen:
        source = BinanceUsMarketData(clock, rng)
    else:
        source = KrakenMarketData(clock, rng)
    market = Path(config.paths.market_data_dir)
    market_store = MarketStore(market)
    keep = Path(config.paths.state_dir) / "trained"
    shell = CoreShell(
        kernel=kernel,
        source=source,
        adapter=SimExecutionAdapter(venue, clock),
        gate=DataGate(specs),
        store=store,
        journal=journal,
        clock=clock,
        history=HistoryLoader(
            market_store,
            source.hourly_bars,
            clock,
            config.strategy.bar_interval_minutes * NS_PER_MINUTE,
            config.strategy.lookback_bars,
        ),
        market_store=market_store,
        notifier=notifier,
        monotonic=monotonic_ns,
        wisher=LabWisher(ROOT, config.strategy.model, market.resolve(), keep.resolve())
        if chosen
        else None,
    )
    async with ControlServer(Path(config.paths.control_socket), shell, config.mode):
        await shell.run(stop)
