"""Append-only input journal: <root>/YYYY-MM-DD/HH.jsonl, compressed when the hour ends."""

from __future__ import annotations

import io
import os
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO

import msgspec
import zstandard

from bot.storage.files import fsync, replacing
from bot.types.base import NS_PER_SECOND, decode, encode
from bot.types.kernel import AnyKernelInput

_PLAIN, _PACKED = ".jsonl", ".jsonl.zst"


def _parse(line: bytes, path: Path) -> AnyKernelInput:
    try:
        return decode(line, AnyKernelInput)  # type: ignore[arg-type]
    except (msgspec.DecodeError, ValueError) as error:
        raise RuntimeError(f"damaged line in {path}: {error}") from None


def _lines(path: Path) -> Iterator[bytes]:
    with path.open("rb") as raw:
        if path.name.endswith(_PACKED):
            try:
                with zstandard.ZstdDecompressor().stream_reader(raw) as reader:
                    yield from io.BufferedReader(reader)
            except zstandard.ZstdError as error:
                raise RuntimeError(f"damaged file {path}: {error}") from None
        else:
            yield from raw


def stored_files(root: Path) -> list[Path]:
    """Oldest first. A plain file wins over a packed copy that was not confirmed."""
    found: dict[str, Path] = {}
    for suffix in (_PACKED, _PLAIN):
        for path in root.glob(f"*/*{suffix}"):
            found[f"{path.parent.name}/{path.name[:2]}"] = path
    return [path for _, path in sorted(found.items())]


def _whole_lines(path: Path) -> Iterator[bytes]:
    """The core can pack the file or be in the middle of a line while we read."""
    if not path.exists() and path.name.endswith(_PLAIN):
        path = path.with_name(path.name + ".zst")
    for line in _lines(path):
        if line.endswith(b"\n"):
            yield line


def last_seq_of_day(folder: Path) -> int | None:
    files = [p for p in stored_files(folder.parent) if p.parent == folder]
    last = None
    for last in _whole_lines(files[-1]) if files else ():  # noqa: B007
        pass
    return None if last is None else _parse(last, files[-1]).seq


def read_inputs(root: Path, after_seq: int, from_date: str = "") -> Iterator[AnyKernelInput]:
    """Read-only, so it is safe while the core runs. from_date skips older folders."""
    files = [p for p in stored_files(root) if p.parent.name >= from_date]
    start = 0
    for index, path in enumerate(files):
        first = next(_whole_lines(path), None)
        if first is not None and _parse(first, path).seq <= after_seq + 1:
            start = index
    expected: int | None = None
    for path in files[start:]:
        for line in _whole_lines(path):
            item = _parse(line, path)
            if item.seq <= after_seq:
                continue
            if expected is not None and item.seq != expected:
                raise RuntimeError(f"journal gap: expected seq {expected}, got {item.seq}")
            expected = item.seq + 1
            yield item


class Journal:
    def __init__(self, root: Path) -> None:
        self._root = root
        root.mkdir(parents=True, exist_ok=True)
        self._file: BinaryIO | None = None
        self._path: Path | None = None
        plain = [p for p in self._files() if p.name.endswith(_PLAIN)]
        if plain:
            self._cut_incomplete_line(plain[-1])
            for path in plain[:-1]:
                self._pack(path)
        self._last_seq: int | None
        self._last_ts: int | None
        self._last_seq, self._last_ts = self._find_last()

    def append(self, item: AnyKernelInput) -> None:
        if self._last_seq is not None and item.seq != self._last_seq + 1:
            raise RuntimeError(f"journal expects seq {self._last_seq + 1}, got {item.seq}")
        hour = datetime.fromtimestamp(item.ts // NS_PER_SECOND, UTC)
        path = self._root / hour.strftime("%Y-%m-%d") / f"{hour:%H}{_PLAIN}"
        if path != self._path:
            self._open(path)
        assert self._file is not None
        self._file.write(encode(item) + b"\n")
        self._last_seq, self._last_ts = item.seq, item.ts

    def sync(self) -> None:
        if self._file is not None:
            self._file.flush()
            os.fsync(self._file.fileno())

    def read(self, after_seq: int) -> Iterator[AnyKernelInput]:
        if self._file is not None:
            self._file.flush()
        files = self._files()
        start = 0
        for index, path in enumerate(files):
            first = next(_lines(path), None)
            if first is not None and _parse(first, path).seq <= after_seq + 1:
                start = index
        expected = after_seq + 1
        for path in files[start:]:
            for line in _lines(path):
                item = _parse(line, path)
                if item.seq <= after_seq:
                    continue
                if item.seq != expected:
                    raise RuntimeError(f"journal gap: expected seq {expected}, got {item.seq}")
                expected += 1
                yield item

    def last_seq(self) -> int | None:
        return self._last_seq

    def last_ts(self) -> int | None:
        return self._last_ts

    def close(self) -> None:
        if self._file is not None:
            self.sync()
            self._file.close()
            self._file = self._path = None

    def _open(self, path: Path) -> None:
        self.close()
        for old in self._files():
            if old.name.endswith(_PLAIN) and old != path:
                self._pack(old)
        if path.with_name(path.name + ".zst").exists():
            raise RuntimeError(f"{path} was already finished")
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file, self._path = path.open("ab"), path
        fsync(path.parent)
        fsync(self._root)

    def _files(self) -> list[Path]:
        return stored_files(self._root)

    @staticmethod
    def _pack(path: Path) -> None:
        """Compress, check the copy, and only then delete the plain file."""
        data = path.read_bytes()
        target = path.with_name(path.name + ".zst")
        if data:
            with replacing(target) as packed:
                packed.write_bytes(zstandard.ZstdCompressor(level=6).compress(data))
                if zstandard.ZstdDecompressor().decompress(packed.read_bytes()) != data:
                    raise RuntimeError(f"compressed copy of {path} is wrong")
            fsync(path.parent)
        path.unlink()
        fsync(path.parent)

    @staticmethod
    def _cut_incomplete_line(path: Path) -> None:
        data = path.read_bytes()
        keep = data.rfind(b"\n") + 1
        if keep != len(data):
            with path.open("r+b") as out:
                out.truncate(keep)
                out.flush()
                os.fsync(out.fileno())

    def _find_last(self) -> tuple[int, int] | tuple[None, None]:
        for path in reversed(self._files()):
            last = None
            for last in _lines(path):  # noqa: B007
                pass
            if last is not None:
                item = _parse(last, path)
                return item.seq, item.ts
        return None, None
