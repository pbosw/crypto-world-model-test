"""The book of forecasts for perps: what it wants, what it costs, and that nothing changes later."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from lab import perp_book, perps
from lab.account import Rules
from lab.data import random_exchanges
from lab.perp_book import Forecast, Perp
from lab.plug import Floats

NAMES = ("BTC", "ETH", "UP", "DOWN")
NOON = datetime(2026, 12, 30, 12, tzinfo=UTC)


def closes(*steps: float) -> Floats:
    """300 days that go up or down by a step a day, with some swing."""
    swing = 0.02 * np.where(np.arange(300) % 2, 1, -1)[:, None]
    return np.asarray(100 * np.exp(np.cumsum(np.array(steps) + swing, axis=0)))


def test_longs_follow_the_network_and_shorts_the_rule() -> None:
    close, every = closes(0.01, 0.01, 0.01, -0.01), np.ones(4, dtype=bool)
    out = perps.wanted(close, NAMES, [np.array([0.5, 0.0, 1.0, 0.0])] * 3, [every] * 3)
    btc, eth, up, down = out["gru"]
    assert btc > 0 and up == pytest.approx(2 * btc, rel=0.05) and eth == 0 and down < 0
    assert out["rule"][0] > 0 and (out["rule"][2:] == 0).all()
    np.testing.assert_allclose(out["mix"], 0.75 * out["gru"] + 0.25 * out["rule"])
    np.testing.assert_allclose(out["half"], (out["gru"] + out["rule"]) / 2)


def test_no_longs_of_the_network_while_bitcoin_is_below_its_averages() -> None:
    close, every = closes(-0.01, 0.01, 0.01, -0.01), np.ones(4, dtype=bool)
    gru = perps.wanted(close, NAMES, [np.ones(4)] * 3, [every] * 3)["gru"]
    assert (gru <= 0).all() and gru[0] < 0 and gru[3] < 0


def test_a_coin_that_it_may_not_trade_or_hardly_knows_gets_nothing() -> None:
    close, may = closes(0.01, 0.01, 0.01, -0.01), np.array([True, True, False, True])
    close[:200, 3] = np.nan
    assert (perps.wanted(close, NAMES, [np.ones(4)] * 3, [may] * 3)["gru"][2:] == 0).all()


@pytest.mark.parametrize("wild", [0.02, 0.3])
def test_it_is_never_larger_than_the_account(wild: float) -> None:
    rng = np.random.default_rng(1)
    close = 100 * np.exp(np.cumsum(0.01 + rng.normal(size=(300, 12)) * wild, axis=0))
    names, every = ("BTC", "ETH", *(f"C{n}" for n in range(10))), np.ones(12, dtype=bool)
    for share in perps.wanted(close, names, [np.ones(12)] * 3, [every] * 3).values():
        assert np.abs(share).sum() <= 1 + 1e-9


def book(*prices: float, want: float, funding: float = 0.0, cost: float = 0.0) -> list[Forecast]:
    made = [NOON + timedelta(days=n) for n in range(len(prices))]
    wanted = {a: {"BTC": want} for a in perp_book.ACCOUNTS}
    return [
        Forecast(m.date() - timedelta(days=1), m, wanted, {"BTC": Perp(p, funding, cost)})
        for m, p in zip(made, prices, strict=True)
    ]


def test_a_long_gains_when_the_price_rises_and_a_short_loses() -> None:
    assert perp_book.outcome(book(100, 110, want=0.5), "mix") == pytest.approx([0.05])
    assert perp_book.outcome(book(100, 110, want=-0.5), "mix") == pytest.approx([-0.05])


def test_a_long_pays_funding_and_a_short_gets_it() -> None:
    assert perp_book.outcome(book(100, 100, want=0.5, funding=0.0001), "mix") == pytest.approx(
        [-0.0012]
    )
    assert perp_book.outcome(book(100, 100, want=-0.5, funding=0.0001), "mix") == pytest.approx(
        [0.0012]
    )


def test_a_trade_costs_once_and_a_small_change_is_not_made() -> None:
    gains = perp_book.outcome(book(100, 100, 110, want=0.5, cost=0.001), "mix")
    assert gains == pytest.approx([-0.0005, 0.05], abs=1e-4)


def test_a_coin_without_a_price_is_held_and_not_traded() -> None:
    days = book(100, 100, 120, want=0.5)
    days[1] = Forecast(days[1].day, days[1].made, {a: {} for a in perp_book.ACCOUNTS}, {})
    assert perp_book.outcome(days, "mix") == pytest.approx([0.0, 0.0])


def test_a_forecast_is_never_made_again(tmp_path: Path) -> None:
    path, days = tmp_path / "book.jsonl", book(100, 110, want=0.5)
    for one in days:
        perp_book.write(path, one)
    assert perp_book.read(path) == days
    for old in days:
        with pytest.raises(ValueError, match="already has"):
            perp_book.write(path, old)
    assert "+5.00%" in perp_book.shown(perp_book.read(path))


def product(name: str = "BTC Perp", size: str = "0.01", interval: str = "3600s") -> dict[str, Any]:
    """As Coinbase answered on 2026-12-30: no bid or ask in it, and every future is EXPIRING."""
    about = {"contract_size": size, "contract_root_unit": "BTC", "non_crypto": False}
    about |= {"funding_interval": interval, "funding_rate": "0.00001"}
    about |= {"contract_expiry_type": "EXPIRING", "perpetual_details": {"funding_rate": ""}}
    row = {"product_id": "BIP-20DEC30-CDE", "display_name": name, "best_bid_price": ""}
    return row | {"trading_disabled": False, "future_product_details": about}


BOOK = {"bids": [{"price": "49990", "size": "5"}], "asks": [{"price": "50010", "size": "5"}]}


def test_a_perp_costs_its_fee_and_half_of_the_spread() -> None:
    found = perps._perp(product(), BOOK)
    assert found is not None
    name, perp = found
    assert (name, perp.price, perp.funding) == ("BTC", 50000, 0.00001)
    assert perp.cost == pytest.approx(0.0005 + 0.0002)
    small = perps._perp(product(size="0.001"), BOOK)
    assert small is not None and small[1].cost == pytest.approx(0.15 / 50 + 0.0002)
    assert perps._perp(product(), BOOK | {"bids": []}) is None


def test_a_future_that_ends_is_not_a_perp() -> None:
    assert perp_book.is_perp(product())
    assert not perp_book.is_perp(product("BTC 30 JAN 27"))
    assert not perp_book.is_perp(product(interval=""))


def test_it_looks_at_yesterday_and_keeps_what_the_networks_learned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prices, rules = random_exchanges(4, days=900), Rules(train_days=400)
    monkeypatch.setattr(perps.Networks, "epochs", 1)
    monkeypatch.setattr(perps.Networks, "members", 1)
    every = {n: Perp(1.0, 0.0, 0.001) for n in prices.names}
    now = datetime.combine(prices.day(899) + timedelta(days=1), NOON.timetz())
    first = perps.forecast(prices, rules, every, tmp_path, now)
    assert first.day == prices.day(899) and set(first.wanted) == set(perp_book.ACCOUNTS)
    assert perps.forecast(prices, rules, every, tmp_path, now) == first
    assert len(list(tmp_path.glob("*.pickle"))) == 1
    with pytest.raises(ValueError, match="yesterday was needed"):
        perps.forecast(prices, rules, every, tmp_path, now + timedelta(days=1))
    with pytest.raises(ValueError, match="no price"):
        perps.forecast(prices, rules, {}, tmp_path, now)
