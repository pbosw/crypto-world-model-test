"""The backtests of the lab, for every model: those that are done, and one that still runs.

Each report has all its numbers inside. A running test saves the same numbers up to its last day."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from lab.live import born

_DATA = re.compile(r'<script id="data" type="application/json">(.*?)</script>', re.DOTALL)
_KEPT = 200  # the newest reports
_POINTS = 48
_SHORT = ("became", "growth", "fall", "sharpe", "trades")
_FULL = (*_SHORT, "sharpe_low", "sharpe_high", "costs_year", "swings", "beta", "time_in", "years")


def _read(path: Path) -> dict[str, Any] | None:
    try:
        found = _DATA.search(path.read_text(encoding="utf-8"))
        data = json.loads(found[1]) if found else None
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _some(figures: dict[str, Any], names: tuple[str, ...]) -> dict[str, Any]:
    return {k: figures.get(k) for k in names}


def _small(equity: list[float]) -> list[float]:
    """A few points of the line, for a list of models. The last day is one of them."""
    step = max(-(-len(equity) // _POINTS), 1)
    return [float(f"{v:.3g}") for v in reversed(equity[::-1][::step])]


def _lines(path: Path) -> list[dict[str, Any]]:
    data = _read(path)
    if data is None:
        return []
    try:
        about, days = data["about"], data["days"]
        every = {
            "test": path.stem,
            "made": about["made"],
            "real": about["real"],
            "venue": about.get("venue"),
            "first": days[0],
            "last": days[-1],
        }
        return [
            every
            | {"model": m["name"], "base": m["name"].partition(":")[0]}
            | _some(m["figures"][0], _SHORT)
            | {"line": _small(m["equity"][0])}
            for m in data["models"]
        ]
    except (KeyError, IndexError, TypeError):
        return []  # not a report that this app understands


def _coins(m: dict[str, Any]) -> list[list[Any]]:
    """Every coin with its gain and its trades. An older report has the gain of the 12 largest
    only, and the others together; then those follow with an unknown gain."""
    if "coins" in m:
        return list(m["coins"])
    count = Counter(t[1] for t in m["trades"])
    known = [[n, gain, count[n]] for n, gain in m["by_name"] if not n.endswith(" others")]
    names = {x[0] for x in known}
    return known + [[n, None, count[n]] for n in count if n not in names]


def _last(m: dict[str, Any]) -> list[list[Any]] | None:
    """What an older report held at the end: name, part, price, change. It did not save this, and
    its trades are rounded, so only one coin or none can be known for sure."""
    units: dict[str, float] = {}
    most: dict[str, float] = {}
    for _, name, some, *_rest in m["trades"]:
        units[name] = units.get(name, 0.0) + some
        most[name] = max(most.get(name, 0.0), abs(some))
    held = [n for n, u in units.items() if n not in m["lost"] and abs(u) > 1e-3 * most[n]]
    if len(held) > 1:
        return None
    return [[n, m["net"][-1], None, None] for n in held]  # below zero is short


def _view(line: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
    """All that the page shows of one model. The first model of a test is holding Bitcoin."""
    holding = data["models"][0]
    m = next(x for x in data["models"] if x["name"] == line["model"])
    held: list[list[list[Any]] | None]
    if m.get("held"):
        some = m["held"] if line.get("live") else m["held"][-1:]  # a running test shows each day
        held = [[[m["names"][n], *rest] for n, *rest in day] for day in some]
    else:
        held = [_last(m)]
    return line | {
        "days": data["days"],
        "account": data["about"].get("rules", {}).get("account"),
        "figures": [_some(f, _FULL) for f in m["figures"]],  # normal, double costs, day late
        "equity": m["equity"][0],
        "late": m["equity"][2],
        "falls": m["falls"],
        "holding": {
            "figures": _some(holding["figures"][0], _FULL),
            "equity": holding["equity"][0],
            "falls": holding["falls"],
        },
        "coins": _coins(m),
        "held": held,
        "gains": data.get("gains"),  # after each set, while the test runs
        "traded": m.get("traded"),
        "costs": m["costs"],
        "ahead": m.get("ahead"),
        "sure": m["sure"] if m.get("counted") else None,
    }


class Backtests:
    def __init__(self, folder: Path, live: Path) -> None:
        self._folder, self._live = folder, live
        self._known: dict[Path, tuple[int, list[dict[str, Any]]]] = {}

    def _paths(self) -> Iterator[tuple[Path, int]]:
        for path in sorted(self._folder.glob("*.html"), reverse=True)[:_KEPT]:
            try:
                yield path, path.stat().st_mtime_ns
            except OSError:
                continue

    def _running(self) -> Iterator[tuple[dict[str, Any], dict[str, Any] | None]]:
        for path in sorted(self._live.glob("*.json")):
            try:
                now = json.loads(path.read_text(encoding="utf-8"))
                if not now["model"] or born(now["pid"]) != now["born"]:
                    continue  # it has not begun, or it was cut off
                data = now["data"]
                line = {k: now[k] for k in ("model", "step", "begun", "done", "total", "updated")}
                line |= {k: now[k] for k in ("whole", "finish")}
                line["sets"] = [{k: s[k] for k in ("at", "days", "until")} for s in now["sets"]]
                gains = [{"coins": s["coins"]} for s in now["sets"]]
                data = data and data | {"gains": gains}
                line |= {"base": now["model"].partition(":")[0], "live": True}
                line |= {"test": f"live-{path.stem}", "real": now["about"]["real"]}
                line |= {"made": None, "venue": now["about"].get("venue")}
                line |= {"first": data["days"][0], "last": data["days"][-1]} if data else {}
            except (OSError, ValueError, KeyError, TypeError):
                continue
            yield line, data

    def every(self) -> list[dict[str, Any]]:
        """First what runs now. Then one line for each model of each test, the newest test first.
        It reads a report once."""
        now = {}
        for path, changed in self._paths():
            old = self._known.get(path)
            now[path] = old if old and old[0] == changed else (changed, _lines(path))
        self._known = now
        done = [line for _, lines in now.values() for line in lines]
        return [line for line, _ in self._running()] + done

    def one(self, test: str, model: str) -> dict[str, Any] | None:
        for now, data in self._running():
            if (now["test"], now["model"]) == (test, model):
                return _view(now, data) if data else None
        line = next((x for x in self.every() if (x["test"], x["model"]) == (test, model)), None)
        # The name comes from the list above, so nobody can ask for another file.
        found = _read(self._folder / f"{line['test']}.html") if line else None
        return _view(line, found) if line and found else None
