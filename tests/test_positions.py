"""The GRU that learns how much to hold."""

from __future__ import annotations

from dataclasses import replace
from datetime import date

import numpy as np
import pytest
import torch

from lab import KEEP, positions
from lab.account import Rules
from lab.data import Prices, random_exchanges
from lab.plug import Past, load
from lab.view import lesson_of


def past(day: int = 600) -> Past:
    return lesson_of(random_exchanges(3, days=700), day, Rules(train_days=400)).past()


def test_the_inputs_of_a_day_do_not_change_when_later_days_come() -> None:
    p = past()
    btc = p.names.index("BTC")
    every = positions.inputs(p.close, p.usd, btc)
    np.testing.assert_array_equal(positions.inputs(p.close[:500], p.usd[:500], btc), every[:500])
    assert every.shape[2] == 17 and np.isfinite(every).all()


def test_the_inputs_hardly_depend_on_where_the_prices_begin() -> None:
    """decide() reads fewer days than train(), and must see the same."""
    p = past()
    btc = p.names.index("BTC")
    late = positions.inputs(p.close[80:], p.usd[80:], btc)[-positions._LOOK :]
    np.testing.assert_allclose(
        late, positions.inputs(p.close, p.usd, btc)[-positions._LOOK :], atol=0.01
    )


def test_the_lesson_is_the_sharpe_ratio_of_the_whole_account_after_costs() -> None:
    share = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    gain = torch.tensor([[0.02, -0.01, 0.5], [0.04, 0.01, 0.02]])
    ones, one_account = torch.ones(2, 3), torch.tensor([0, 0])
    # Two full positions in room for one: half of the account each, and then all of it in one.
    # On the last day one half is sold and the other doubled, so all of the account is traded.
    daily = torch.tensor([0.03, 0.0, 0.02 - 0.01])
    wanted = -(daily.mean() / (daily.std() + 1e-6)) * 365**0.5
    found = positions.return_for_risk(share, gain, ones, ones, one_account, 1, 0.01)
    torch.testing.assert_close(found, wanted)


def test_older_prices_are_only_added_if_bitcoin_has_the_same_price_there(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = past()
    before, days = 300, 300 + 200
    first = date.fromordinal(p.day.toordinal() - len(p.close) + 1 - before)
    walk = np.cumprod(1 + np.random.default_rng(1).normal(0, 0.01, before))[::-1]
    b = p.names.index("BTC")
    line = np.concatenate([walk / walk[-1] * p.close[0, b], p.close[: days - before, b]])
    old = Prices(("BTC",), first, line[:, None], np.full((days, 1), 1e6), True)
    monkeypatch.setattr(positions, "_older", lambda *_: old)
    close, _, added = positions.with_older(p, "KRAKEN")
    assert added == before
    np.testing.assert_allclose(close[:before, b], line[:before], rtol=0.05)
    np.testing.assert_array_equal(close[before:], p.close)  # nothing that we knew has changed
    other = replace(old, close=old.close * 2)
    monkeypatch.setattr(positions, "_older", lambda *_: other)
    assert positions.with_older(p, "KRAKEN")[2] == 0
    monkeypatch.setattr(positions, "_older", lambda *_: None)
    assert positions.with_older(p, "KRAKEN")[2] == 0


def test_it_never_borrows_leaves_small_changes_alone_and_is_in_cash_when_bitcoin_falls() -> None:
    p = past()
    model = load("gru")[0](network=False, known_days=20, trend=0.0)
    model.train(p)
    btc, close = p.names.index("BTC"), np.array(p.close)
    close[-250:, btc] = np.linspace(100, 200, 250)
    rising = replace(p, close=close)
    wanted = dict(model.decide(rising))
    assert wanted and sum(wanted.values()) <= 1 + 1e-9
    coin, share = next(iter(wanted.items()))
    assert model.decide(replace(rising, held={coin: share * 0.9}))[coin] is KEEP
    assert model.decide(replace(rising, held={coin: share * 0.5}))[coin] == share
    fresh = type(model)(network=False, known_days=20, trend=0.0)
    fresh.train(p)
    close = close.copy()
    close[-250:, btc] = np.linspace(200, 100, 250)
    assert fresh.decide(replace(p, close=close)) == {}


def test_the_bitcoin_half_is_smaller_when_bitcoin_swings_more_than_it_may() -> None:
    p = past()
    btc, close = p.names.index("BTC"), np.array(p.close)
    close[-250:, btc] = np.linspace(100, 200, 250) * np.tile([1.0, 1.06], 125)
    close[-1, btc] = 230
    today, found = replace(p, close=close), {}
    for most in (0.0, 0.5, 100.0):
        model = load("gru")[0](network=False, known_days=20, trend_calm=most, gate="600")
        model.train(p)
        found[most] = model._wanted(today)
    swing = positions.swings(close)[-1, btc]
    assert swing > 1
    np.testing.assert_allclose(found[100.0], found[0.0])
    np.testing.assert_allclose(found[0.0][btc] - found[0.5][btc], 0.5 * (1 - 0.5 / swing))


def test_the_calm_gru_differs_from_gru_only_in_its_bitcoin_half() -> None:
    gru, calm = (load(n)[0]().settings() for n in ("gru", "gru_calm"))
    assert {k: v for k, v in calm.items() if v != gru[k]} == {"trend_calm": 0.5}


def test_half_of_the_account_is_bitcoin_while_it_rises_and_cash_while_it_falls() -> None:
    p = past()
    btc = p.names.index("BTC")
    for ends, part in ((200, 0.5), (50, 0.0)):
        close = np.array(p.close)
        close[-250:, btc] = np.linspace(100, ends, 250)
        kind = load("gru")[0]
        with_half, without = (kind(network=False, known_days=20, trend=t) for t in (0.5, 0.0))
        for model in (with_half, without):
            model.train(p)
        today = replace(p, close=close)
        both, network = with_half._wanted(today), without._wanted(today)
        bitcoin = np.zeros(len(both))
        bitcoin[btc] = part
        np.testing.assert_allclose(both, network / 2 + bitcoin)
        assert both.sum() <= 1 + 1e-9
