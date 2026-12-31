"""The 44-coin world model must add up money correctly and never see later prices. On small, made-up
markets: no graphics card and no candles are needed.

That it gives the same numbers as the research code it was made from was checked by hand, with the
real candles; see worldmodel/score.py for its scores."""

from __future__ import annotations

import importlib.util
import linecache
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
from torch import Tensor

from worldmodel import candles, encoder, forecaster, head, market, views
from worldmodel.market import DEVICE, WINDOWS, Market, Table
from worldmodel.saved import fingerprint

DAYS, COINS = 40, 24


def small_table(days: int = DAYS) -> Table:
    names = np.array([[f"C{n:02d}" for n in range(COINS - 1)] + ["BTC"]] * days)
    names[days // 2 :, 0] = "NEW"  # one place gets another coin halfway
    return Table(names, traded=COINS)


def small_market(gain: Tensor | None = None, paid: float = 0.0) -> Market:
    """gain: day x place x window, what the price does after each decision."""
    coins, luck = small_table(), torch.Generator().manual_seed(0)
    shape = (DAYS, COINS, WINDOWS)
    if gain is None:
        gain = torch.randn(shape, generator=luck, dtype=torch.float64) * 0.004
    line = gain.transpose(0, 1).flatten(1).cumsum(-1).roll(1, -1)
    line[:, 0] = 0
    price = line.view(COINS, DAYS, WINDOWS).transpose(0, 1)
    swing = torch.rand(shape, generator=luck) * 0.001 + 0.004
    begin = datetime(2019, 1, 1, tzinfo=UTC).timestamp()
    payments = {c: [(begin + 28800 * n, paid) for n in range(3 * DAYS)] for c in coins.coins}
    return Market(coins, price, swing, payments, {"C01": 1e-4})


def test_what_positions_earn_as_added_up_by_hand() -> None:
    here = small_market(paid=1e-4)
    luck = torch.Generator(DEVICE).manual_seed(1)
    here.paid = torch.randn(here.paid.shape, generator=luck, device=DEVICE).double() * 1e-4
    wanted = torch.randn(here.gain.shape, generator=luck, device=DEVICE)
    a, b, btc, fee = 30 * WINDOWS, 31 * WINDOWS, here.coins.btc, 2e-4
    before, total = torch.zeros(len(wanted), device=DEVICE, dtype=torch.float64), 0.0
    for t in range(a, b + 1):
        now = (wanted * here.on * here.traded)[:, t].double() if t < b else before * 0
        change, hedge = (now - before).abs(), (now.sum() - before.sum()).abs()
        total -= float((change * (here.half_spread + fee)).sum())
        total -= float(hedge * (here.half_spread[btc] + fee))
        if t < b:
            total += float((now * (here.gain[:, t] - here.paid[:, t] + here.paid[btc, t])).sum())
        before = now
    found = market.earned(wanted, here, 30, 31)["fee2"]
    assert float(found[0]) == pytest.approx(total, abs=1e-6)


def test_funding_falls_between_the_trades_around_it() -> None:
    coins = small_table()
    begin = datetime(2019, 1, 1, tzinfo=UTC)
    day, late = begin + timedelta(days=5), market.late_start(1, begin.date() + timedelta(days=5))
    second = late + market.ENTRY + 7 * market.WINDOW + 1  # just after the trade of window 7
    paid, _ = market.funding(coins, {"C03": [(day.timestamp() + second, 0.01)]}, 0, DAYS)
    assert paid[coins.number["C03"], 5 * WINDOWS + 7] == 0.01
    assert paid.sum() == 0.01
    early = [(day.timestamp(), 0.01)]  # at midnight the last window of the day before still runs
    paid, _ = market.funding(coins, {"C03": early}, 0, DAYS)
    assert paid[coins.number["C03"], 5 * WINDOWS - 1] == 0.01


def month_of_candles(folder: Path, days: int = 2) -> pl.DataFrame:
    luck = np.random.default_rng(0)
    second = np.sort(luck.choice(np.arange(1, days * 86400), days * 86400 - 400, replace=False))
    second[0] = 0
    close = 0.3 * np.exp(np.cumsum(luck.normal(0, 1e-5, len(second))))
    volume = np.where(luck.random(len(second)) < 0.7, luck.exponential(100, len(second)), 0)
    rows = pl.DataFrame(
        {
            "k": second.astype(np.int32), "o": close, "h": close * 1.0001, "l": close * 0.9999,
            "c": close, "v": volume, "q": volume * close,
            "n": (volume > 0).astype(np.int32), "b": volume * luck.random(len(second)),
        }
    )  # fmt: skip
    path = folder / "candles" / "ADA" / "2021-03.parquet"
    path.parent.mkdir(parents=True)
    rows.write_parquet(path)
    return rows


def test_no_view_or_price_changes_with_what_comes_later(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(market, "DATA", tmp_path)
    month_of_candles(tmp_path)
    rows, whole, scale = candles.month("ADA", "2021-03")
    rows, whole, scale = rows[:1], whole[:1], scale[:1]
    torch.manual_seed(0)
    net = encoder.Encoder().to(DEVICE).eval()
    seen, price, swing = views.encode_month(net, rows, whole, scale, "2021-03", 0)
    day = candles.date_of("2021-03", 0)
    end = market.late_start(1, day) + 41 * market.WINDOW  # when window 40 has ended
    later = rows.copy()
    later[:, :, end:] *= 1.5
    seen2, price2, swing2 = views.encode_month(net, later, whole, scale, "2021-03", 0)
    assert torch.equal(seen[:, :41], seen2[:, :41]) and not torch.equal(seen[:, 41], seen2[:, 41])
    assert torch.equal(price[:, :41], price2[:, :41])
    assert torch.equal(swing[:, :42].nan_to_num(), swing2[:, :42].nan_to_num())


def small_days(days: int = 8) -> forecaster.Sequences:
    luck = torch.Generator().manual_seed(0)
    seen = torch.randn(1, days, COINS, WINDOWS, 4, generator=luck).half()
    there = torch.zeros(days, COINS, dtype=torch.bool)
    there[:, :2] = True  # two coins are enough, and fast
    return forecaster.Sequences(seen, there, small_table(days))


def test_a_forecast_does_not_change_with_later_views() -> None:
    days = small_days()
    torch.manual_seed(0)
    world = forecaster.World(4).to(DEVICE)
    a, b = (torch.empty(1, COINS, WINDOWS, 4, dtype=torch.half) for _ in range(2))
    forecaster.tell(world, days, 0, [3], a)
    days.seen[0, 3, :, 50:] += 1
    forecaster.tell(world, days, 0, [3], b)
    a, b = a[:, :2], b[:, :2]
    assert a[:, :, 0].isnan().all()
    torch.testing.assert_close(a[:, :, 1:51], b[:, :, 1:51], atol=2e-2, rtol=0)
    assert not torch.allclose(a[:, :, 51:], b[:, :, 51:], atol=2e-2)


def test_a_saved_file_is_not_used_after_its_code_changed(tmp_path: Path) -> None:
    def made(code: str) -> str:
        (tmp_path / "part.py").write_text(code)
        spec = importlib.util.spec_from_file_location("part", tmp_path / "part.py")
        assert spec and spec.loader
        linecache.clearcache()
        return fingerprint(importlib.util.module_from_spec(spec))

    first = made("def f(x):\n    return x + 1\n")
    assert made('def f(x):\n    "Says more."\n    return x + 1  # and more\n') == first
    assert made("def f(x):\n    return x + 2\n") != first


def test_no_position_changes_with_what_comes_later() -> None:
    luck, at = torch.Generator().manual_seed(1), 35
    x = torch.randn(DAYS, COINS, WINDOWS, 4, generator=luck)
    gain = 0.002 * torch.randn(DAYS, COINS, WINDOWS, generator=luck, dtype=torch.float64)

    def known(x: Tensor, gain: Tensor) -> head.Known:
        here = small_market(gain)
        return head.Known(head.Inputs(x, here, 0, 30), here, 0, 30)

    before = known(x, gain)
    line = head.ridge(before.x, before.market.coins.by_place(before.market.ahead(16)), 0, 29)
    net = head.learn([before], line, 0, 30, seed=0, steps=3)
    other, moved = x.clone(), gain.clone()
    other[at:] *= -1
    moved[at:] *= -3
    held, found = head.positions(net, before), head.positions(net, known(other, moved))
    close = 1e-4 * float(held.abs().max())
    a, b = at * WINDOWS, (at + 1) * WINDOWS
    torch.testing.assert_close(held[:, :a], found[:, :a], atol=close, rtol=0)
    assert not torch.allclose(held[:, b:], found[:, b:], atol=10 * close)
