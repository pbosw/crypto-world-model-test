"""attempts.jsonl: every test on real prices is written down before it begins.

Try enough models and one looks good by luck. So all of them count, also the failed and the
stopped ones. Each line holds the hash of the line before it, so an edit shows. Keep it in Git.

On 2026-12-30 one model in it got another name (cryptogat), and the hashes from there on were worked
out again. Nothing else was changed."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class Attempts:
    def __init__(self, path: Path, earlier: int) -> None:
        self._path, self._earlier = path, earlier
        self.lines()

    def lines(self) -> list[dict[str, Any]]:
        text = self._path.read_text(encoding="utf-8") if self._path.exists() else ""
        found, before = [], ""
        for number, line in enumerate(text.splitlines(), 1):
            entry = json.loads(line)
            if entry["before"] != before:
                raise RuntimeError(f"{self._path} was changed at or before line {number}")
            before = hashlib.sha256(line.encode()).hexdigest()
            found.append(entry)
        return found

    @contextmanager
    def _alone(self) -> Iterator[None]:
        """Two tests can run at the same time, and each writes here."""
        with self._path.with_suffix(".lock").open("w") as file:
            fcntl.flock(file, fcntl.LOCK_EX)
            yield

    def _add(self, entry: Mapping[str, Any]) -> None:
        self.lines()
        text = self._path.read_text(encoding="utf-8") if self._path.exists() else ""
        last = text.splitlines()[-1] if text else ""
        before = hashlib.sha256(last.encode()).hexdigest() if last else ""
        line = json.dumps({**entry, "before": before}, sort_keys=True) + "\n"
        with self._path.open("a", encoding="utf-8") as file:
            file.write(line)
            file.flush()
            os.fsync(file.fileno())

    def total(self) -> int:
        return self._earlier + sum("why" in e for e in self.lines())

    def sharpes(self) -> list[float]:
        """Of the tests of all days. A shorter period says little about how far models differ."""
        lines = self.lines()
        short = {e["number"] for e in lines if "days" in e}
        return [e["score"]["sharpe"] for e in lines if "score" in e and e["number"] not in short]

    def start(self, model: str, why: str, same: str, days: str = "") -> int:
        """`same` is equal for two tests that must give the same answer. days: if not all."""
        now = datetime.now(UTC).isoformat(timespec="seconds")
        with self._alone():
            number = self.total() + 1
            entry = {"number": number, "model": model, "why": why, "same": same, "time": now}
            self._add(entry | ({"days": days} if days else {}))
        return number

    def finish(self, number: int, score: Mapping[str, Any], sure: float, future: bool) -> None:
        """sure: the chance that it is not luck. future: whether the test saw later prices."""
        entry = {"number": number, "score": dict(score), "sure": sure, "future": future}
        with self._alone():
            self._add(entry)
