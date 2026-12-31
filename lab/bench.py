"""Tests models, on random prices or on real ones, and writes a report. Each attempt on real prices
is counted, because a rule that is the best of many can be the best by luck."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
from datetime import date, datetime
from functools import partial
from typing import Any

import numpy as np

from . import data, report, stats
from .account import Rules, Tested
from .attempts import Attempts
from .crew import Crew
from .engine import replay
from .future import Keeper, looks_ahead
from .live import Live
from .lock import refuse
from .plug import MODELS, load
from .score import Score, not_luck, score, table

ROOT = MODELS.parent
YEAR = 365  # days of trading
_CHECKS = 20  # random markets
_LEAST = 28  # days of a test
_ODD = 3.5  # standard errors: by chance about once in 2,000 checks


@dataclass(frozen=True)
class Market:
    """Where the prices come from, and the rules of a test there."""

    rules: Rules
    compare: list[str]  # the first one is holding
    venue: str  # for the reader of a report
    random: Callable[..., data.Prices]
    fingerprint: Callable[[], str]
    read: Callable[[], data.Prices]


def config() -> dict[str, Any]:
    return tomllib.loads((ROOT / "lab.toml").read_text(encoding="utf-8"))


def market(config: Mapping[str, Any]) -> Market:
    rules = Rules(**{f.name: config[f.name] for f in fields(Rules)})
    folder, venue, better = ROOT / config["data"], config["venue"], config["learn_from"]

    def fingerprint() -> str:
        both = [data.fingerprint(folder, v) for v in (venue, better) if v]
        return both[0] if len(both) == 1 else hashlib.sha256("".join(both).encode()).hexdigest()

    def read() -> data.Prices:
        ours = data.read_prices(folder, venue, config["renamed"])
        if not better:
            return ours
        return data.learn_from(data.read_prices(folder, better), ours, rules.train_days)

    return Market(
        rules=rules,
        compare=["hold", *(m for m in config["compare_with"] if m != "hold")],
        venue=f"{venue}, learned from {better}" if better else venue,
        random=data.random_exchanges if better else data.random_prices,
        fingerprint=fingerprint,
        read=read,
    )


def attempts_of(config: Mapping[str, Any]) -> Attempts:
    return Attempts(ROOT / "attempts.jsonl", config["earlier_attempts"])


def label(text: str) -> str:
    kind, settings = load(text)
    changed = {k: v for k, v in settings.items() if v != kind.defaults()[k]}
    name = text.partition(":")[0]
    return name + (":" + ",".join(f"{k}={v}" for k, v in changed.items()) if changed else "")


def between(
    prices: data.Prices, rules: Rules, first: date | None, last: date | None
) -> tuple[data.Prices, Rules]:
    """Trades from the first to the last of these days. The models learn from all days before it, as
    they would have on that day, and nothing knows the days after it."""
    start, end = prices.day(rules.train_days), prices.day(-1)
    first, last = first or start, last or end
    if first < start or last > end:
        raise ValueError(f"choose days from {start} to {end}")
    if (last - first).days + 1 < _LEAST:
        raise ValueError(f"choose at least {_LEAST} days")
    count = (last - prices.first).days + 1
    return data.first_days(prices, count), replace(rules, train_days=(first - prices.first).days)


def mark_of(text: str, prices: str) -> str:
    """The code of the model and of the lab, the settings and the prices."""
    name = text.partition(":")[0]
    total = hashlib.sha256(json.dumps([label(text), prices]).encode())
    for path in (MODELS / f"{name}.py", ROOT / "lab.toml", *sorted((ROOT / "lab").glob("*.py"))):
        total.update(path.read_bytes())
    return total.hexdigest()


# ---- One test ----


@dataclass(frozen=True)
class _Compared:
    """The tests of all models on the same prices."""

    asked: list[str]
    found: dict[str, tuple[Score, Tested]]
    ahead: dict[str, list[str]]  # where the asked models saw the future


def _looks_ahead(
    text: str, prices: data.Prices, rules: Rules, keeper: Keeper, crew: Crew
) -> list[str]:
    kind, settings = load(text)
    few = {k: v for k, v in kind._quick.items() if v < settings[k]}
    name = text.partition(":")[0]
    short = f"{name}:" + ",".join(f"{k}={v}" for k, v in (settings | few).items())
    new, teach = partial(kind, **(settings | few)), crew.teacher(short)
    found = looks_ahead(prices, keeper.new_model, rules, keeper.models, new, teach)
    print(
        f"  {label(text)} saw the future: {'YES, in ' + ' and in '.join(found) if found else 'no'}"
    )
    return found


def _compare(
    asked: list[str], market: Market, prices: data.Prices, crew: Crew, live: Live, title: str = ""
) -> _Compared:
    """Holding is tested first, then what the settings compare with, then the asked models."""
    rules, holding = market.rules, market.compare[0]
    beside = [m for m in market.compare if m not in asked]
    keepers, found = {}, {}
    for text in asked:
        kind, settings = load(text)
        teach = live.count(crew.teacher(text), crew.workers.get(text, 1))
        keepers[text] = Keeper(partial(kind, **settings), teach)
    for text in dict.fromkeys((holding, *beside, *asked)):
        kind, settings = load(text)
        teach, name = keepers.get(text) or crew.teacher(text), label(text)
        watch = live.test(name, prices, rules)
        tested = replay(prices, partial(kind, **settings), rules, teach, watch=watch)
        if text == holding:
            live.holding(tested)
        watch(tested)
        found[text] = score(name, tested, YEAR), tested
    print(title + table([s for s, _ in found.values()]))
    live.check()
    ahead = {m: _looks_ahead(m, prices, rules, keepers[m], crew) for m in asked}
    return _Compared(asked, found, ahead)


# ---- The report ----


def _changed() -> bool:
    command = ["git", "status", "--porcelain", "--", "lab", "models", "lab.toml"]
    return bool(subprocess.run(command, cwd=ROOT, capture_output=True, text=True).stdout)


def _report(
    market: Market,
    prices: data.Prices,
    done: _Compared,
    counted: Mapping[str, float],  # how sure it is not luck, for the tests that count
    about: dict[str, Any],
) -> None:
    results, train = [], market.rules.train_days
    for name, (_, tested) in done.found.items():
        sure = counted.get(name, not_luck(tested.normal.returns, 1, []))
        sizes = stats.by_trading(tested.normal, prices.dollars, train)
        seen, close = done.ahead.get(name), prices.ours[train:]
        results.append(report.Result(name, tested, sure, name in counted, seen, sizes, close))
    count = len(results[0].tested.normal.equity)
    days = [prices.day(train + n) for n in range(count)]
    git = ["git", "rev-parse", "--short", "HEAD"]
    commit = subprocess.run(git, cwd=ROOT, capture_output=True, text=True, check=False).stdout
    now = datetime.now().astimezone()
    about |= {
        "made": f"{now:%Y-%m-%d %H:%M}",
        "code": commit.strip() + (" with changes" if _changed() else ""),
        "rules": asdict(market.rules),
        "two": prices.fill is not None,
        "venue": market.venue,
        "chosen": done.asked[-1],
    }
    name = "".join(c if c.isalnum() or c in "-=." else "_" for c in "-".join(done.asked))[:80]
    path = ROOT / "var" / "reports" / f"{now:%Y-%m-%d-%H%M%S}-{name}.html"
    report.write(path, results, days, YEAR, about)
    print(f"\nReport: {path}")


# ---- lab run ----


def on_random_prices(models: Sequence[str], seed: int, at_once: int) -> None:
    here, asked = market(config()), list(dict.fromkeys(label(m) for m in models))
    prices, about = here.random(seed), {"real": False, "venue": here.venue}
    with Crew(at_once) as crew, Live(ROOT / "var" / "live", about, YEAR) as live:
        done = _compare(asked, here, prices, crew, live)
        print("\nRandom prices: these numbers mean nothing. They only show that it runs.")
        about = {"real": False, "prices": f"random, seed {seed}", "attempts": None}
        _report(here, prices, done, {}, about)


def on_real_prices(
    models: Sequence[str], why: str, first: date | None, last: date | None, at_once: int
) -> None:
    settings, days = config(), ""
    here, asked = market(settings), list(dict.fromkeys(label(m) for m in models))
    attempts, files, prices = attempts_of(settings), here.fingerprint(), here.read()
    about: dict[str, Any] = {"real": True, "venue": here.venue}
    if first is not None or last is not None:
        prices, rules = between(prices, here.rules, first, last)
        here = replace(here, rules=rules)
        days = f"{prices.day(rules.train_days)} to {prices.day(-1)}"
    refuse(ROOT, settings.get("locked_after"), prices.day(-1))  # before anything is counted
    with Crew(at_once) as crew, Live(ROOT / "var" / "live", about, YEAR) as live:
        # Only holding is free. Another rule counts when you ask for it, also one to compare with.
        numbers = {
            m: attempts.start(m, why, mark_of(m, files + days), days)
            for m in asked
            if m != here.compare[0]
        }
        title = f"{prices.day(here.rules.train_days)} to {prices.day(-1)}\n\n"
        done = _compare(asked, here, prices, crew, live, title)
        total, earlier = attempts.total(), attempts.sharpes()
        sures = {}
        for model, number in numbers.items():
            result, tested = done.found[model]
            sures[model] = sure = not_luck(tested.normal.returns, total, earlier)
            attempts.finish(number, asdict(result), sure, bool(done.ahead[model]))
            print(f"\n{model}, attempt {number} of {total}")
            print(f"  Chance that it is not luck, after all attempts: {sure:.1%}")
            _explain(result, tested, prices, here.rules)
        about = {"real": True, "prices": files, "attempts": total, "why": why}
        _report(here, prices, done, sures, about)


def _explain(result: Score, tested: Tested, prices: data.Prices, rules: Rules) -> None:
    if result.lost:
        print(f"  Held when their prices ended: {', '.join(result.lost)}")
    if tested.normal.unsure:
        print(f"  Without a price on the last day: {', '.join(tested.normal.unsure)}")
    if result.refused:
        print(f"  {result.refused} orders were refused: no price that day")
    if result.reduced:
        print(f"  {result.reduced} orders were larger than a normal day of trading, so cut")
    for name, gain in stats.by_trading(tested.normal, prices.dollars, rules.train_days):
        print(f"  Gain from coins that trade {name} a day: ${1000 * gain:,.0f}")


# ---- lab check ----


def problems_of(text: str, crew: Crew) -> list[str]:
    """A model that wins on fair coin flips has a mistake or sees the future."""
    (kind, settings), here = load(text), market(config())
    free = replace(here.rules, train_days=365, cost=0.0)

    def test(seed: int) -> tuple[Score, Tested]:
        prices = here.random(seed, 800)
        tested = replay(prices, partial(kind, **settings), free, crew.teacher(text))
        return score(label(text), tested, YEAR), tested

    first, again = test(0)[0], test(0)[0]
    ratios = []
    for seed in range(1, _CHECKS + 1):
        returns = test(seed)[1].normal.returns
        ratios.append(float(returns.mean() * len(returns)))
    spread = float(np.std(ratios, ddof=1)) / math.sqrt(_CHECKS)
    odd = float(np.mean(ratios)) / spread if spread else 0.0
    problems = []
    if first != again:
        problems.append("two equal runs differ: give its random numbers a fixed seed")
    if odd > _ODD:
        problems.append("it wins on random prices: look for a mistake or a view of the future")
    if not first.trades:
        problems.append("it never trades here, so this check says little")
    return problems
