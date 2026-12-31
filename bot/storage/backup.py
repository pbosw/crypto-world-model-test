"""Daily copies of the ledger, and the proof that they can be restored."""

from __future__ import annotations

import contextlib
import hashlib
import re
import shutil
import sqlite3
import time
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from enum import StrEnum
from pathlib import Path

import msgspec
import zstandard

from bot.storage.files import fsync
from bot.storage.journal import last_seq_of_day, read_inputs
from bot.storage.recovery import compare_tables, replay_runs
from bot.storage.store import CoreStore
from bot.types.base import NS_PER_SECOND, Frozen, decode, encode
from bot.types.kernel import AnyKernelInput

LEDGER, INPUTS, MANIFEST = "core.sqlite.zst", "journal.jsonl.zst", "manifest.json"
DAILY_COPIES, MONTHLY_COPIES, JOURNAL_DAYS = 30, 12, 400
SPARE_BYTES = 1_000_000_000
QUIET_TRIES, QUIET_SECONDS = 6, 15.0
_DATE = re.compile(r"^\d{4}-\d\d-\d\d$")


class BackupManifest(Frozen, frozen=True, kw_only=True):
    created_ns: int
    code_commit: str
    first_seq: int  # first journal input in this backup
    last_seq: int  # equals the checkpoint's last_seq
    state_sha256: str
    files: dict[str, str]  # file name to SHA-256


class RestoreResult(StrEnum):
    PASSED = "PASSED"
    FAILED = "FAILED"
    NOT_CHECKED = "NOT_CHECKED"


class BackupFailed(RuntimeError): ...


def utc_date(ts_ns: int) -> date:
    return datetime.fromtimestamp(ts_ns // NS_PER_SECOND, UTC).date()


def dated_folders(root: Path) -> list[Path]:
    """Real folders whose name is a date, oldest first. Links and everything else are ignored."""
    found = []
    for path in sorted(root.iterdir()) if root.is_dir() else ():
        if _DATE.match(path.name) and path.is_dir() and not path.is_symlink():
            with contextlib.suppress(ValueError):
                date.fromisoformat(path.name)
                found.append(path)
    return found


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def check_files(folder: Path) -> BackupManifest:
    """Raises BackupFailed unless every file matches its hash."""
    try:
        manifest = decode((folder / MANIFEST).read_bytes(), BackupManifest)
        if set(manifest.files) != {LEDGER, INPUTS}:
            raise BackupFailed(f"{folder.name}: the manifest lists other files")
        for name, expected in manifest.files.items():
            if _sha256(folder / name) != expected:
                raise BackupFailed(f"{folder.name}/{name} is damaged")
    except (OSError, msgspec.DecodeError) as error:
        raise BackupFailed(f"{folder.name}: {error}") from None
    return manifest


def newest_valid(root: Path) -> tuple[Path, BackupManifest] | None:
    for folder in reversed(dated_folders(root)):
        with contextlib.suppress(BackupFailed):
            return folder, check_files(folder)
    return None


def make_backup(
    state_dir: Path, now_ns: int, code_commit: str, *, quiet_seconds: float = QUIET_SECONDS
) -> BackupManifest:
    root = state_dir / "backups"
    target = root / utc_date(now_ns).isoformat()
    if target.exists():
        return check_files(target)
    database = state_dir / "core.sqlite"
    needed = 2 * database.stat().st_size + SPARE_BYTES
    if shutil.disk_usage(state_dir).free < needed:
        raise BackupFailed(f"less than {needed / 1e9:.1f} GB of free disk space")
    before = newest_valid(root)
    work = root / f"{target.name}.tmp"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        copy = work / "core.sqlite"
        last_seq, state_sha256 = _copy_database(database, copy, quiet_seconds)
        with copy.open("rb") as plain, (work / LEDGER).open("wb") as packed:
            zstandard.ZstdCompressor(level=6).copy_stream(plain, packed)
        copy.unlink()
        after = before[1].last_seq if before is not None else 0
        first = _copy_inputs(
            state_dir / "journal", work / INPUTS, after, last_seq, _day_before(before)
        )
        manifest = BackupManifest(
            created_ns=now_ns,
            code_commit=code_commit,
            first_seq=first,
            last_seq=last_seq,
            state_sha256=state_sha256,
            files={name: _sha256(work / name) for name in (LEDGER, INPUTS)},
        )
        (work / MANIFEST).write_bytes(encode(manifest) + b"\n")
        for name in (LEDGER, INPUTS, MANIFEST):
            fsync(work / name)
        fsync(work)
        work.rename(target)
        fsync(root)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return manifest


def _copy_database(source: Path, copy: Path, quiet_seconds: float) -> tuple[int, str]:
    """The tables can be newer than the checkpoint, which is saved once per minute. Such a copy
    restores, but it cannot be compared, so wait a little for a moment without new orders."""
    for attempt in range(QUIET_TRIES):
        copy.unlink(missing_ok=True)
        address = f"{source.absolute().as_uri()}?mode=ro"
        with (
            contextlib.closing(sqlite3.connect(address, uri=True)) as live,
            contextlib.closing(sqlite3.connect(copy)) as new,
        ):
            live.execute("PRAGMA busy_timeout = 5000")
            live.backup(new, pages=-1)
            new.execute("PRAGMA journal_mode = DELETE")
            if new.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                raise BackupFailed("the copy of the database is damaged")
            saved = new.execute("SELECT last_seq, state_sha256 FROM kernel_checkpoint").fetchone()
            if saved is None:
                raise BackupFailed("the database has no checkpoint yet")
            newest = new.execute(
                "SELECT max(coalesce((SELECT max(cause_seq) FROM order_events), 0),"
                " coalesce((SELECT max(seq) FROM kernel_inputs), 0),"
                " coalesce((SELECT max(cause_seq) FROM kill_switch_events), 0))"
            ).fetchone()[0]
        if newest <= saved[0] or attempt == QUIET_TRIES - 1:
            break
        time.sleep(quiet_seconds)
    return int(saved[0]), str(saved[1])


def _day_before(backup: tuple[Path, BackupManifest] | None) -> str:
    """No input after that backup is in an older folder of the journal."""
    if backup is None:
        return ""
    return (utc_date(backup[1].created_ns) - timedelta(days=1)).isoformat()


def _copy_inputs(
    journal: Path, target: Path, after_seq: int, last_seq: int, from_date: str = ""
) -> int:
    expected = after_seq + 1
    with (
        target.open("wb") as out,
        zstandard.ZstdCompressor(level=6).stream_writer(out, closefd=False) as packed,
    ):
        if expected <= last_seq:
            for item in read_inputs(journal, after_seq, from_date):
                if item.seq != expected:
                    raise BackupFailed(f"journal input {expected} is absent")
                packed.write(encode(item) + b"\n")
                expected += 1
                if item.seq == last_seq:
                    break
    if expected != last_seq + 1:
        raise BackupFailed(f"the journal ends before checkpoint {last_seq}")
    return after_seq + 1


def prune(state_dir: Path, now_ns: int) -> tuple[Path, ...]:
    """Deletes expired backups and journal days. Returns what was removed."""
    root = state_dir / "backups"
    newest = newest_valid(root)
    if newest is None:
        return ()
    folders = dated_folders(root)
    keep = set(folders[-DAILY_COPIES:]) | {newest[0]}
    months: dict[str, Path] = {}
    for folder in folders:
        months.setdefault(folder.name[:7], folder)
    keep |= {months[m] for m in sorted(months)[-MONTHLY_COPIES:]}
    removed = [f for f in folders if f not in keep and f < newest[0]]
    oldest_day = utc_date(now_ns) - timedelta(days=JOURNAL_DAYS)
    for day in dated_folders(state_dir / "journal"):
        if date.fromisoformat(day.name) >= oldest_day:
            break
        # Backups join without gaps, so everything up to the newest valid one was copied.
        last = last_seq_of_day(day)
        if last is not None and last <= newest[1].last_seq:
            removed.append(day)
    for folder in removed:
        shutil.rmtree(folder)
    return tuple(removed)


def restore_check(state_dir: Path, work_dir: Path, code_commit: str) -> tuple[RestoreResult, str]:
    """Replays the newer of the two newest backups on top of the older one."""
    folders = dated_folders(state_dir / "backups")[-2:]
    if len(folders) < 2:
        return RestoreResult.NOT_CHECKED, "fewer than two backups exist"
    try:
        old, new = (check_files(f) for f in folders)
        if new.first_seq != old.last_seq + 1:
            return RestoreResult.NOT_CHECKED, "the inputs do not join without a gap"
        if {old.code_commit, new.code_commit} != {code_commit}:
            return RestoreResult.NOT_CHECKED, "the backups come from another version of the code"
        migrations = Path(__file__).resolve().parents[2] / "sql"
        stores = []
        try:
            for name, folder in zip(("old", "new"), folders, strict=True):
                path = work_dir / f"{name}.sqlite"
                with (folder / LEDGER).open("rb") as packed, path.open("wb") as plain:
                    zstandard.ZstdDecompressor().copy_stream(packed, plain)
                stores.append(CoreStore(path, migrations))
            saved = stores[0].load_checkpoint()
            if saved is None or saved[0] != old.last_seq:
                return RestoreResult.FAILED, "the older checkpoint is not the one in its manifest"
            kernel = replay_runs(stores[1], saved[1], _packed_inputs(folders[1] / INPUTS))
            if (kernel.last_seq, kernel.state_sha256()) != (new.last_seq, new.state_sha256):
                return RestoreResult.FAILED, "replay gives another state"
            if stores[1].last_cause_seq() > new.last_seq:
                reason = "the state hash is right, but the tables are newer than the checkpoint"
                return RestoreResult.NOT_CHECKED, reason
            differences = compare_tables(kernel, stores[1])
        finally:
            for store in stores:
                store.close()
    except (BackupFailed, RuntimeError, ValueError, sqlite3.Error, zstandard.ZstdError) as error:
        return RestoreResult.FAILED, str(error)
    if differences:
        return RestoreResult.FAILED, "; ".join(differences)
    count = new.last_seq - old.last_seq
    return RestoreResult.PASSED, f"{count} inputs replayed, state {new.state_sha256[:12]}"


def _packed_inputs(path: Path) -> Iterator[AnyKernelInput]:
    with path.open("rb") as raw, zstandard.ZstdDecompressor().stream_reader(raw) as reader:
        rest = b""
        while chunk := reader.read(1 << 20):
            *lines, rest = (rest + chunk).split(b"\n")
            for line in lines:
                yield decode(line, AnyKernelInput)  # type: ignore[arg-type]
