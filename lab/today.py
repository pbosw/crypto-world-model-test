"""What one model wants to hold now, for the paper bot. The rules are those of a backtest: the same
prices, the same days on which it learns, and the same coins. It never writes to the attempts."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np

from .account import Rules
from .data import Prices
from .keep import trained
from .plug import MODELS, Model, load
from .view import checked_answer, lesson_of, silent_coins, without_mistakes


def _code() -> bytes:
    """The code that makes a model: a changed one has to learn again."""
    total = hashlib.sha256()
    for path in (*sorted(MODELS.glob("*.py")), *sorted(Path(__file__).parent.glob("*.py"))):
        total.update(path.read_bytes())
    return total.digest()


def _taught(text: str, prices: Prices, rules: Rules, keep: Path | None) -> Model:
    """The model as it learned on the last of its days for that, from a file if it is the same."""
    kind, settings = load(text)
    last = len(prices.close) - 1
    row = last - (last - rules.train_days) % rules.retrain_days
    lesson = lesson_of(prices, row, rules)
    same = hashlib.sha256(_code())
    same.update(repr((text, settings, lesson.names, prices.first, lesson.day)).encode())
    for x in (lesson.close, lesson.usd):
        same.update(x.tobytes())
    path = keep / f"{text.partition(':')[0]}-{same.hexdigest()[:24]}.pickle" if keep else None

    def learn() -> Model:
        model = kind(**settings)
        model.train(lesson.past())
        return model

    return trained(path, Model, learn) if path else learn()


def today(
    text: str,
    prices: Prices,
    rules: Rules,
    held: Mapping[str, float],
    day: date,
    keep: Path | None = None,
) -> dict[str, float | None]:
    """The share of the account for each coin. None leaves it as it is; one not named is sold."""
    last = len(prices.close) - 1
    if last <= rules.train_days:
        raise ValueError(f"{last + 1} days of prices are too few")
    if prices.day(last) != day:
        raise ValueError(f"the prices end on {prices.day(last)}, not on {day}")
    prices = without_mistakes(prices)
    model = _taught(text, prices, rules, keep)
    known = {coin: share for coin, share in held.items() if coin in prices.names}
    past = replace(
        lesson_of(prices, last, rules).past(), held=known, push=rules.push, worth=rules.account
    )
    wanted = np.where(
        silent_coins(prices, last), 0.0, checked_answer(model.decide(past), prices.names)
    )
    return {
        name: None if math.isnan(share) else float(share)
        for name, share in zip(prices.names, wanted, strict=True)
        if share != 0
    }
