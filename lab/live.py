"""Saves how far a test is, so that the phone app can show its results while it runs.

It only looks: the test gives it copies, and a mistake here never stops a test."""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Mapping
from concurrent.futures import Future
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import TracebackType
from typing import Any

import numpy as np

from . import report, stats
from .account import Rules, Run, Tested
from .data import Prices
from .engine import Watch
from .keep import write
from .view import Lesson, Teach, Trained


def born(pid: int) -> str | None:
    """When a process started. A later process can get the same number, but not the same time."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()
    except OSError:
        return None
    return None if fields[0] == "Z" else fields[19]


_AT_ONCE = 1.0  # seconds: a training that is faster was skipped
_CHECK = 180.0  # seconds that the check for the future takes, about


class Pace:
    """When the next training is done. Each takes about as long as the others, and starts when one
    of the workers is free. So the end of one tells when a later one ends."""

    def __init__(self, workers: int, begun: float) -> None:
        self._workers, self._begun = workers, begun
        self._ends: dict[int, float] = {}  # by the number of the training
        self._took: list[float] = []

    def _start(self, number: int, ends: list[float]) -> float:
        return self._begun if number < self._workers else ends[number - self._workers]

    def done(self, number: int, now: float) -> None:
        ends = sorted(self._ends.values())
        if number - self._workers < len(ends):
            self._took.append(now - self._start(number, ends))
        self._ends[number] = now

    def is_done(self, number: int) -> bool:
        return number in self._ends

    def _each(self) -> float | None:
        # A training without enough coins ends at once, and says nothing about the others.
        real = [t for t in self._took if t > max(self._took) / 5]
        last = real[-self._workers :]
        return sum(last) / len(last) if last and max(last) > _AT_ONCE else None

    def expected(self, number: int, now: float) -> float | None:
        """When this training ends. None if no real one has ended yet."""
        each, ends = self._each(), sorted(self._ends.values())
        if each is None:
            return None
        for n in range(len(ends), number + 1):
            ends.append(max(self._start(n, ends) + each, now))
        return ends[number]


def _until(run: Run, days: int) -> Run:
    d = run.diary
    diary = replace(
        d,
        gains=d.gains[:days],
        costs=d.costs[:days],
        shares=d.shares[:days],
        trades=tuple(t for t in d.trades if t.row < days),
    )
    return replace(run, equity=run.equity[:days], diary=diary)


class Live:
    """Use it in a with block: the file is gone when the test ends."""

    def __init__(self, folder: Path, about: Mapping[str, Any], year: int) -> None:
        pid = os.getpid()
        self._path, self._year, self._lock = folder / f"{pid}.json", year, threading.Lock()
        self._holding: Run | None = None
        self._pace: Pace | None = None
        self._sets: list[dict[str, Any]] = []
        self._now: dict[str, Any] = {
            "about": dict(about),
            "pid": pid,
            "born": born(pid),
            "model": None,
        }
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("*.json"):  # of a test that was cut off
            if not old.stem.isdigit() or born(int(old.stem)) is None:
                old.unlink(missing_ok=True)

    def __enter__(self) -> Live:
        return self

    def __exit__(
        self, kind: type[BaseException] | None, _: BaseException | None, __: TracebackType | None
    ) -> None:
        with self._lock:
            self._path.unlink(missing_ok=True)
            self._now = {}  # a training that ends later must not write it again

    def _save(self, **changes: Any) -> None:
        with self._lock:
            if not self._now:
                return
            self._now |= changes | {"updated": time.time()}
            try:
                write(self._path, json.dumps(self._now, allow_nan=False).encode())
            except (OSError, ValueError) as error:
                print(f"The live results could not be saved: {error}")

    def test(self, model: str, prices: Prices, rules: Rules) -> Watch:
        """Call it before a model is tested. The first model is holding."""
        train = rules.train_days
        whole = len(prices.close) - train
        self._pace, self._sets = None, []
        self._save(model=model, step="test", begun=time.time(), done=0, total=0, data=None)
        self._save(whole=whole, finish=None, sets=[])

        def watch(tested: Tested) -> None:
            count = len(tested.normal.equity)
            if self._holding is None or count < 3:
                return
            try:
                sizes = stats.by_trading(tested.normal, prices.dollars, train)
                close = prices.ours[train : train + count]
                holding = _until(self._holding, count)
                same = Tested(holding, holding, holding)
                results = [
                    report.Result("hold", same, 0.0, False, None),
                    report.Result(model, tested, 0.0, False, None, sizes, close),
                ]
                days = [prices.day(train + n) for n in range(count)]
                data = report.numbers(results, days, self._year, {})
            except Exception as error:  # the test matters more than a look at it
                print(f"The live results could not be made: {error!r}")
                return
            each = [0] * count
            for trade in tested.normal.diary.trades:
                each[max(trade.row, 0)] += 1
            data["models"][1]["traded"] = np.cumsum(each).tolist()
            for one in data["models"]:
                one["trades"] = []  # there can be many thousands
            self._save(data=data, **self._set(count, count == whole, rules, data["models"][1]))

        return watch

    def _set(self, count: int, ended: bool, rules: Rules, model: Any) -> dict[str, Any]:
        """The results come in sets, because several trainings end together. A set is complete
        when the next training is not done yet: then the page has until that one to show it."""
        pace, now = self._pace, time.time()
        if pace is None:
            return {}
        with self._lock:
            number, total = count // rules.retrain_days, self._now.get("total", 0)
            if not ended and pace.is_done(number):
                return {}
            until = now + _CHECK if ended else pace.expected(number, now)
            finish = now if ended else pace.expected(total - 1, now)
        self._sets.append({"at": now, "days": count, "until": until, "coins": model["coins"]})
        return {"sets": self._sets, "finish": finish}

    def holding(self, tested: Tested) -> None:
        self._holding = tested.normal

    def _done(self, number: int, _: Any) -> None:
        with self._lock:
            if self._pace:
                self._pace.done(number, time.time())
        self._save(done=self._now.get("done", 0) + 1)

    def check(self) -> None:
        self._save(step="check")

    def count(self, teach: Teach | None, workers: int) -> Teach | None:
        """The same trainings, but it keeps when each of them was done."""
        if teach is None:
            return None

        def counted(lesson: Lesson) -> Trained:
            found = teach(lesson)
            if isinstance(found, Future):
                number = self._now.get("total", 0)
                if self._pace is None:
                    self._pace = Pace(workers, time.time())
                self._save(total=number + 1)
                found.add_done_callback(partial(self._done, number))
            return found

        return counted
