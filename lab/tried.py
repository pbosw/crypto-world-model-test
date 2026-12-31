"""tried.toml: what was measured before, so that nobody tries it again without knowing. It is read a
question at a time:  lab tried coins  shows only what has that word."""

from __future__ import annotations

import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

type Scores = list[list[float]]  # for each period, the Sharpe ratio of each random start


@dataclass(frozen=True)
class Idea:
    name: str
    scores: Scores
    note: str = ""

    def helps(self, base: Scores) -> bool:
        """In each period its worst start must beat the best one without the idea."""
        return all(min(new) > max(old) for new, old in zip(self.scores, base, strict=True))


@dataclass(frozen=True)
class Bench:
    """Ideas that were tested in the same way, against the same model."""

    title: str
    date: date
    periods: list[str]
    base: str  # the model without the idea
    base_scores: Scores
    ideas: list[Idea]
    source: str = ""


@dataclass(frozen=True)
class Study:
    question: str
    date: date
    answer: str
    facts: list[str]
    source: str = ""


def read(path: Path) -> tuple[list[Bench], list[Study]]:
    found = tomllib.loads(path.read_text(encoding="utf-8"))
    benches = [Bench(**b | {"ideas": [Idea(**i) for i in b["ideas"]]}) for b in found["bench"]]
    return benches, [Study(**s) for s in found["study"]]


def _numbers(scores: Scores, periods: Sequence[str]) -> str:
    each = zip(periods, scores, strict=True)
    return "; ".join(f"{p}: {', '.join(f'{x:.2f}' for x in s)}" for p, s in each)


def shown(path: Path, words: Sequence[str] = ()) -> str:
    def fits(*texts: str) -> bool:
        return all(w.lower() in " ".join(texts).lower() for w in words)

    lines: list[str] = []
    benches, studies = read(path)
    for b in benches:
        about = (b.title, b.base)
        ideas = [i for i in b.ideas if fits(*about, i.name, i.note)]
        if ideas:
            lines += [f"{b.title} ({b.date}). Sharpe ratio after costs, one for each random start"]
            lines += [f"  without: {b.base}: {_numbers(b.base_scores, b.periods)}"]
        for i in ideas:
            result = "HELPED" if i.helps(b.base_scores) else "did not help"
            lines += [f"  {result}: {i.name}: {_numbers(i.scores, b.periods)}"]
            lines += [f"    {i.note}"] if i.note else []
        lines += [f"  from {b.source}", ""] if ideas and b.source else [""] if ideas else []
    for s in studies:
        if fits(s.question, s.answer, *s.facts):
            lines += [f"{s.question} ({s.date})", f"  {s.answer}", *(f"  - {f}" for f in s.facts)]
            lines += [f"  from {s.source}", ""] if s.source else [""]
    return "\n".join(lines).strip() or "nothing was tried with these words: use fewer"
