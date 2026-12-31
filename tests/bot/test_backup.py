import asyncio
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest
from msgspec.structs import replace

from bot.storage.backup import RestoreResult, check_files, make_backup, prune, restore_check
from bot.storage.journal import read_inputs
from bot.storage.market_store import MarketStore
from bot.types.base import NS_PER_DAY, NS_PER_SECOND, encode
from bot.types.market import BarEvent, DataOrigin

T0 = 1_798_761_600 * NS_PER_SECOND
DAY = "2027-01-01"


async def play(built: Any, events: list[Any], seconds: int) -> None:
    shell, _, adapter, clock, _ = built
    await shell.settle_orders()
    for _ in range(seconds):
        clock.advance_to(clock.now_ns() + NS_PER_SECOND)
        while events and events[0].ts_available <= clock.now_ns():
            await shell.on_event(events.pop(0))
        for report in adapter._venue.due_reports(clock.now_ns()):
            await shell.on_report(report)
        await shell.on_timer()
    shell._save_checkpoint()


def test_backups_restore_over_a_restart_and_damage_is_found(
    tmp_path: Path, build: Any, events: list[Any]
) -> None:
    state, work = tmp_path / "state", tmp_path / "work"
    state.mkdir()
    work.mkdir()
    built = build(state)
    asyncio.run(play(built, events, 200))
    first = make_backup(state, T0, "test", quiet_seconds=0)
    assert restore_check(state, work, "test")[0] is RestoreResult.NOT_CHECKED
    asyncio.run(play(built, events, 100))
    built[0]._journal.close()
    built = build(state, built[3].now_ns() + NS_PER_SECOND)  # the second backup spans two runs
    asyncio.run(play(built, events, 200))
    built[0]._journal.sync()
    second = make_backup(state, T0 + NS_PER_DAY, "test", quiet_seconds=0)
    assert (first.first_seq, second.first_seq) == (1, first.last_seq + 1)
    assert second.state_sha256 == built[0].kernel.state_sha256()
    assert make_backup(state, T0 + NS_PER_DAY, "test") == second  # nothing to do
    assert built[1].fills()
    result, detail = restore_check(state, work, "test")
    assert result is RestoreResult.PASSED, detail
    assert restore_check(state, work, "other")[0] is RestoreResult.NOT_CHECKED

    inputs = state / "backups/2027-01-02/journal.jsonl.zst"
    data = bytearray(inputs.read_bytes())
    data[len(data) // 2] ^= 1
    inputs.write_bytes(data)
    assert restore_check(state, work, "test")[0] is RestoreResult.FAILED


def test_retention_keeps_the_right_folders(tmp_path: Path, build: Any) -> None:
    built = build(tmp_path)
    asyncio.run(play(built, [], 5))
    make_backup(tmp_path, T0, "test", quiet_seconds=0)
    root, today = tmp_path / "backups", date(2027, 1, 1)
    for back in range(1, 500):
        (root / (today - timedelta(days=back)).isoformat()).mkdir()
    (root / "notes").mkdir()
    (root / "2020-01-01").symlink_to(root / DAY, target_is_directory=True)
    old = tmp_path / "journal/2025-01-01"
    old.mkdir()
    first = next(iter(read_inputs(tmp_path / "journal", 0)))
    (old / "00.jsonl").write_bytes(encode(first) + b"\n")
    uncopied = tmp_path / "journal/2025-01-02"
    uncopied.mkdir()
    (uncopied / "00.jsonl").write_bytes(encode(replace(first, seq=10**6)) + b"\n")

    removed = prune(tmp_path, T0)
    left = {p.name for p in root.iterdir()}
    daily = {(today - timedelta(days=n)).isoformat() for n in range(30)}
    monthly = {date(2026, m, 1).isoformat() for m in range(2, 13)} | {DAY}
    assert left == daily | monthly | {"2020-01-01", "notes"}
    assert not old.exists()
    assert uncopied.exists()
    assert (tmp_path / "journal" / DAY).exists()
    assert old in removed
    check_files(root / DAY)
    # Without a valid copy nothing is removed.
    (root / DAY / "manifest.json").write_text("{}")
    (root / "2024-01-01").mkdir()
    assert prune(tmp_path, T0) == ()


def test_export_writes_own_bars_and_quotes_once(
    tmp_path: Path, build: Any, events: list[Any]
) -> None:
    built = build(tmp_path)
    asyncio.run(play(built, events, 300))
    built[0]._journal.sync()
    inputs = list(read_inputs(tmp_path / "journal", 0))
    history = next(i for i in inputs if isinstance(getattr(i, "event", None), BarEvent))
    loaded = replace(history, event=replace(history.event, origin=DataOrigin.HISTORICAL_FILE))  # type: ignore[union-attr]
    store = MarketStore(tmp_path / "market")
    assert store.export_day([loaded], DAY) == 0
    assert store.export_day(inputs, DAY) > 5
    assert store.export_day(inputs, DAY) == 0
    assert len(list((tmp_path / "market").rglob("*.parquet"))) == 2


@pytest.fixture(autouse=True)
def plenty_of_space(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("bot.storage.backup.SPARE_BYTES", 0)
