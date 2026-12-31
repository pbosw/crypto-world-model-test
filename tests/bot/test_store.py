import hashlib
import sqlite3
from pathlib import Path

import pytest
from msgspec.structs import replace

from bot.kernel.changes import KernelChanges
from bot.kernel.kernel import TradingKernel
from bot.kernel.risk_engine import StandardRiskEngine
from bot.kernel.sim_venue import SimVenue
from bot.kernel.strategies import make_strategy
from bot.replay import run_replay
from bot.storage.journal import Journal
from bot.storage.store import CoreStore, RunInfo
from bot.types.base import NS_PER_SECOND, decode, encode
from bot.types.config import load_config
from bot.types.determinism import SeededRngFactory
from bot.types.instruments import InstrumentSpec
from bot.types.kernel import AnyKernelInput, TimerInput
from bot.types.market import AnyMarketEvent

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/fixtures"
CONFIG = load_config([ROOT / "config/base.toml", ROOT / "config/smoke.toml", ROOT / "none"])
SPECS = [
    decode(line, InstrumentSpec)
    for line in (FIXTURES / "instruments.jsonl").read_text().splitlines()[:2]
]
T0 = 1_798_761_600 * NS_PER_SECOND
RUN = RunInfo(
    run_id="r1",
    mode=CONFIG.mode,
    account_id=CONFIG.account.account_id,
    code_commit="test",
    config_json=encode(CONFIG),
    root_seed=1,
    started_ns=T0,
    first_seq=1,
)


def new_kernel() -> TradingKernel:
    strategy = make_strategy(CONFIG.strategy)
    return TradingKernel(CONFIG, SPECS, strategy, StandardRiskEngine(CONFIG.risk), T0)


def open_store(folder: Path) -> CoreStore:
    store = CoreStore(folder / "core.sqlite", ROOT / "sql")
    if store.last_run() is None:
        store.begin_run(RUN, SPECS)
    return store


class Recorder(TradingKernel):
    """Journals every input and commits its changes, like the shell does."""

    journal: Journal
    store: CoreStore
    checkpoint_at: int

    def take_changes(self) -> KernelChanges:
        changes = super().take_changes()
        if not changes.is_empty():
            self.store.commit(self.item, changes)
        if self.last_seq == self.checkpoint_at:
            self.journal.sync()
            self.store.save_checkpoint(self.checkpoint_at, self.export_state(), self.now_ns)
        return changes

    def handle(self, item: AnyKernelInput):  # type: ignore[no-untyped-def]
        self.item = item
        self.journal.append(item)
        return super().handle(item)


def test_rebuild_from_journal_and_checkpoint(tmp_path: Path) -> None:
    events: list[AnyMarketEvent] = [
        decode(line, AnyMarketEvent)  # type: ignore[arg-type]
        for line in (FIXTURES / "normal.jsonl").read_text().splitlines()
    ]
    strategy = make_strategy(CONFIG.strategy)
    kernel = Recorder(CONFIG, SPECS, strategy, StandardRiskEngine(CONFIG.risk), T0)
    kernel.journal, kernel.store = Journal(tmp_path / "journal"), open_store(tmp_path)
    kernel.checkpoint_at = 5000
    result = run_replay(events, kernel, SimVenue(CONFIG.simulator, SPECS, SeededRngFactory(1)))
    kernel.journal.close()
    kernel.store.close()
    assert result.fill_count > 0
    names = sorted(p.name for p in (tmp_path / "journal/2027-01-01").iterdir())
    assert names[:2] == ["00.jsonl.zst", "01.jsonl.zst"]
    assert names[-1] == "03.jsonl"

    journal, store = Journal(tmp_path / "journal"), open_store(tmp_path)
    full = new_kernel()
    for item in journal.read(0):
        full.handle(item)
    assert full.state_sha256() == result.state_sha256
    saved = store.load_checkpoint()
    assert saved is not None
    resumed = new_kernel()
    resumed.import_state(saved[1])
    for item in journal.read(saved[0]):
        resumed.handle(item)
    assert resumed.state_sha256() == result.state_sha256


def test_failing_commit_changes_nothing(tmp_path: Path) -> None:
    store, kernel = open_store(tmp_path), new_kernel()
    item = TimerInput(seq=1, ts=T0, clock_drift_ns=0)
    kernel.handle(item)
    changes = kernel.take_changes()
    broken = replace(changes, ledger_txns=changes.ledger_txns * 2)
    with pytest.raises(sqlite3.IntegrityError):
        store.commit(item, broken)
    with sqlite3.connect(tmp_path / "core.sqlite") as reader:
        for table in ("ledger_txns", "ledger_lines", "day_anchors", "equity_snapshots"):
            assert reader.execute(f"SELECT count(*) FROM {table}").fetchone() == (0,)
    store.commit(item, changes)


def test_changed_checkpoint_is_refused(tmp_path: Path) -> None:
    store = open_store(tmp_path)
    store.save_checkpoint(1, new_kernel().export_state(), T0)
    with sqlite3.connect(tmp_path / "core.sqlite") as writer:
        writer.execute(
            "UPDATE kernel_checkpoint SET state_sha256 = ?", (hashlib.sha256().hexdigest(),)
        )
    with pytest.raises(RuntimeError, match="hash"):
        store.load_checkpoint()


def test_cut_and_damaged_journal_lines(tmp_path: Path) -> None:
    journal = Journal(tmp_path)
    items = [TimerInput(seq=n, ts=T0 + n, clock_drift_ns=0) for n in range(1, 6)]
    for item in items:
        journal.append(item)
    journal.close()
    path = tmp_path / "2027-01-01/00.jsonl"
    path.write_bytes(path.read_bytes()[:-5])
    journal = Journal(tmp_path)
    assert journal.last_seq() == 4
    assert list(journal.read(1)) == items[1:4]
    journal.append(items[4])
    journal.close()
    path.write_bytes(path.read_bytes().replace(b'"seq":2', b'"seq":x'))
    with pytest.raises(RuntimeError, match="damaged"):
        list(Journal(tmp_path).read(0))
