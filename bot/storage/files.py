"""Files that are complete or not there at all, also after a crash or a power cut."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


def fsync(path: Path) -> None:
    """A file: its bytes are on the disk. A folder: the names in it are."""
    handle = os.open(path, os.O_RDONLY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


@contextmanager
def replacing(target: Path) -> Iterator[Path]:
    """The path to write to. It takes the place of the target only when it is whole and saved, so
    after a mistake the old file is still there."""
    temporary = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    try:
        yield temporary
        fsync(temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
