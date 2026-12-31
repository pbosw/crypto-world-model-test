"""Files that the lab keeps: written whole or not at all, and models that need not learn again."""

from __future__ import annotations

import pickle
from collections.abc import Callable
from pathlib import Path


def write(path: Path, data: bytes) -> None:
    """Nobody ever reads half a file: the old one stays until the new one is whole."""
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def trained[M](path: Path, kind: type[M], learn: Callable[[], M]) -> M:
    """The model in this file, or else a new one, which is then kept there. The name of the file
    must hold a hash of everything that the model depends on."""
    if path.exists():
        found = pickle.loads(path.read_bytes())  # only this function writes in this folder
        if isinstance(found, kind):
            return found
    model = learn()
    path.parent.mkdir(parents=True, exist_ok=True)
    write(path, pickle.dumps(model))
    return model
