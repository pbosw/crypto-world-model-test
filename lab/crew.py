"""Trains several models at the same time, each in a process of its own.

A replay trains a new model every few months, and none of them needs another. A process gets the
name of the model and the prices until its day, and gives the trained model back."""

from __future__ import annotations

import os
import re
from concurrent.futures import Future, ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from types import TracebackType

from .plug import MODELS, Model, load
from .view import Lesson, Teach

_MEMORY = 700  # megabytes for each process
_CARD_MEMORY = 1100  # megabytes, not of the card, for each process that uses the card
_ON_CARD = 4  # with more at once, the card gets no more done
_REST = 1000  # megabytes for the replay itself


def _free() -> int | None:
    """Megabytes, or None if this computer does not tell."""
    try:
        found = re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())
    except OSError:
        return None
    return int(found[1]) // 1024 if found else None


def room() -> int:
    """Half of the processors, so that the computer stays usable, and what fits in the memory."""
    many, free = (os.cpu_count() or 2) // 2, _free()
    if free is not None:
        many = min(many, free // _MEMORY)
    return max(many, 1)


def _room_on_card() -> int:
    free = _free()
    return _ON_CARD if free is None else min(_ON_CARD, (free - _REST) // _CARD_MEMORY)


def _on_card(kind: type[Model]) -> bool:
    if not kind._card:
        return False
    from .positions import device  # it loads PyTorch, which most models do not need

    return device().type == "cuda"


def _source(text: str) -> bytes:
    return (MODELS / f"{text.partition(':')[0]}.py").read_bytes()


def _train(text: str, source: bytes, lesson: Lesson) -> Model:
    if _source(text) != source:
        raise ValueError(f"the file of {text} changed during the test: run it again")
    kind, settings = load(text)
    model = kind(**settings)
    model.train(lesson.past())
    return model


class Crew:
    """Use it in a with block: that ends the processes, also after a mistake."""

    def __init__(self, at_once: int) -> None:
        if at_once < 1:
            raise ValueError("train at least one model at a time")
        self._at_once = at_once
        self._pools: dict[int, ProcessPoolExecutor] = {}  # for each number of threads
        self.workers: dict[str, int] = {}  # how many train each model at the same time

    def __enter__(self) -> Crew:
        return self

    def __exit__(
        self, kind: type[BaseException] | None, _: BaseException | None, __: TracebackType | None
    ) -> None:
        for pool in self._pools.values():
            pool.shutdown(cancel_futures=True)

    def teacher(self, text: str) -> Teach | None:
        """None if this model does not learn, or if there is room for only one: then the replay
        trains it itself."""
        kind, _ = load(text)
        many = self._at_once // kind._threads
        if kind.train is not Model.train and _on_card(kind):
            many = min(many, _room_on_card())
        if kind.train is Model.train or many < 2:
            return None
        if many not in self._pools:
            # Not a copy of this process: threads that already run here would hang there.
            self._pools[many] = ProcessPoolExecutor(many, get_context("spawn"))
        self.workers[text] = many
        return partial(self._send, self._pools[many], text, _source(text))

    @staticmethod
    def _send(pool: ProcessPoolExecutor, text: str, source: bytes, lesson: Lesson) -> Future[Model]:
        return pool.submit(_train, text, source, lesson)
