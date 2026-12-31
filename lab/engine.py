"""Replays history one day at a time: train, trade the next months, train again, and so on.

Every model is tested three times at once: normally, with double costs, and one day late. A good
idea survives all three. It only buys and sells: no borrowing, and no shorts. It sees one price a
day, so not what happens within a day.

SHORTS: SWITCHED OFF FOR NOW. The account in lab/account.py can hold short positions, but
checked_answer in lab/view.py refuses them. To switch them on, uncomment every line with SHORTS in
the lab, the models, lab.toml and the tests."""

from __future__ import annotations

import copy
from collections.abc import Callable

import numpy as np

from .account import Account, Rules, Tested
from .data import Prices
from .plug import Floats, Model
from .view import (
    Teach,
    Window,
    checked_answer,
    lesson_of,
    lessons_of,
    price_gaps,
    silent_coins,
    usual_dollars,
    without_mistakes,
)

type Watch = Callable[[Tested], None]


def replay(
    prices: Prices,
    new_model: Callable[[], Model],
    rules: Rules,
    teach: Teach | None = None,
    stop: int | None = None,
    watch: Watch | None = None,
) -> Tested:
    """With teach, all trainings start at once in other processes (lab/crew.py). No training needs
    another one, so the result is the same. With stop, the test ends after this row; the later
    prices are there all the same, for the check in lab/future.py. watch is shown a copy of the
    results so far, before each training that the test has to wait for."""
    days, coins = prices.close.shape
    if days <= rules.train_days + 1:
        raise ValueError(f"{days} days of prices are too few: training alone takes that long")
    prices = without_mistakes(prices)
    window = Window(prices, rules)
    trained = {r: teach(x) for r, x in lessons_of(prices, rules).items()} if teach else {}
    # SHORTS: add rules.borrow * n
    accounts = [Account(prices, rules.cost * n, rules.push * n) for n in (1, 2, 1)]
    models: list[Model] = []
    waiting: Floats | None = None
    for row in range(rules.train_days, days if stop is None else stop + 1):
        window.open(row)
        usual = usual_dollars(prices, row) / rules.account
        ours, worse, silent = prices.ours[row], price_gaps(prices, row), silent_coins(prices, row)
        if (row - rules.train_days) % rules.retrain_days == 0:
            if watch and row > rules.train_days:
                watch(Tested(*(a.run() for a in accounts)))
            if trained:
                fresh = trained.pop(row).result()
            else:
                fresh = new_model()
                fresh.train(lesson_of(prices, row, rules).past())
            models = [fresh, copy.deepcopy(fresh), copy.deepcopy(fresh)]
        for number, (account, model) in enumerate(zip(accounts, models, strict=True)):
            account.new_day(ours, row)
            if row == days - 1:
                continue
            if account.must_close():  # the exchange does not wait for the model
                account.trade(np.zeros(coins), ours, usual, worse)
                waiting = None if number == 2 else waiting
                continue
            if number == 2 and waiting is not None:  # first, so that the model sees what it holds
                account.trade(waiting, ours, usual, worse)
            # Nobody tells a model that its costs doubled, so it decides as it always does.
            answer = model.decide(window.past(account.held(), account.worth() * rules.account))
            wanted = np.where(silent, 0.0, checked_answer(answer, prices.names))
            if number == 2:
                waiting = wanted
            else:
                account.trade(wanted, ours, usual, worse)
        for account in accounts:
            account.end_day()
    return Tested(*(a.run() for a in accounts))
