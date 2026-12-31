"""The report shows what happened, and its figures match other ways to calculate them."""

import json
from dataclasses import replace
from functools import partial

import numpy as np
import pytest

from lab import report, stats
from lab.account import Diary, Rules, Run
from lab.data import random_prices
from lab.engine import replay
from lab.plug import load


def coins(name="trend", **rules):
    prices = random_prices(3, days=900)
    kind, settings = load(name)
    found = replay(prices, partial(kind, **settings), Rules(train_days=300, **rules))
    return prices, found


@pytest.mark.parametrize("make", [lambda: coins()[1], lambda: coins("ridge")[1]])
def test_the_diary_explains_every_dollar(make) -> None:
    tested = make()
    for run in (tested.normal, tested.double_cost, tested.day_late):
        assert run.trades and stats.books_error(run) < 1e-9
        assert len(run.diary.trades) == run.trades
        assert sum(t.cost for t in run.diary.trades) == pytest.approx(run.fees)
        assert (
            run.diary.gains.shape
            == run.diary.shares.shape
            == (len(run.equity), len(run.diary.names))
        )
        for t in run.diary.trades:
            assert t.amount * t.units > 0
    wrong = replace(run, equity=run.equity + np.linspace(0, 0.01, len(run.equity)))
    assert stats.books_error(wrong) > 1e-6


def test_figures() -> None:
    hold, trend = coins("hold")[1].normal, coins()[1].normal
    r, h = trend.returns, hold.returns
    f = stats.figures(trend, hold, 365)
    line = np.polyfit(h, r, 1)
    assert f["beta"] == pytest.approx(line[0])
    assert f["alpha"] == pytest.approx(line[1] * 365)
    assert f["sharpe"] == pytest.approx(r.mean() / r.std(ddof=1) * 365**0.5)
    assert f["growth"] == pytest.approx(np.prod(1 + r) ** (365 / len(r)) - 1)
    assert f["fall"] == pytest.approx(
        min(e / trend.equity[: n + 1].max() - 1 for n, e in enumerate(trend.equity))
    )
    assert f["sharpe_low"] < f["sharpe"] < f["sharpe_high"]
    # Days that do not depend on each other: the plain formulas must come close.
    x = np.random.default_rng(1).normal(0.001, 0.01, 4000)
    assert stats._long_run_error(x) == pytest.approx(x.std() / 4000**0.5, rel=0.15)
    low, high = stats.sharpe_range(x, 365)
    assert (high - low) / 3.92 == pytest.approx((365 / 4000) ** 0.5, rel=0.15)
    year = stats.rolling_sharpe(x, 365)
    assert np.isnan(year[363]) and year[-1] == pytest.approx(
        x[-365:].mean() / x[-365:].std(ddof=1) * 365**0.5
    )
    assert stats.under_water(np.array([1, 0.9, 0.95, 1, 0.9, 1.1])) == 2


def test_break_even_counts_the_costs_already_paid() -> None:
    def ends(value: float) -> Run:
        nothing = Diary((), np.zeros((2, 0)), np.zeros(2), np.zeros((2, 0)), ())
        return Run(np.array([1.0, value]), 1, 0.0, (), 0, nothing)

    # Every time the costs take 2%, and without costs it made 6%.
    assert stats.break_even(ends(np.exp(0.04)), ends(np.exp(0.02))) == pytest.approx(3)
    assert stats.break_even(ends(0.9), ends(0.8)) is None


def test_a_page_is_complete(tmp_path) -> None:
    prices, tested = coins()
    gone = random_prices(3, days=400)  # the only coin it holds ends, so everything is lost
    gone.close[320:, 0] = np.nan
    kind, _ = load("hold")
    lost = replay(gone, kind, Rules(train_days=300))
    days = [prices.day(300 + n) for n in range(600)]
    path = tmp_path / "a" / "page.html"
    about = {"real": False, "prices": "</script><b>", "rules": {}, "chosen": "trend"}
    report.write(
        path, [report.Result("trend", tested, 0.5, False, [], [("small", 0.1)])], days, 365, about
    )
    text = path.read_text()
    assert "__DATA__" not in text and "http" not in text.replace("http://www.w3.org/2000/svg", "")
    found = json.loads(text.split('type="application/json">')[1].split("</script>")[0])
    assert found["about"]["prices"] == "</script><b>"
    model = found["models"][0]
    assert model["equity"][0] == pytest.approx(tested.normal.equity, rel=1e-5)
    assert np.prod([1 + v for v in model["months"].values()]) == pytest.approx(
        tested.normal.equity[-1]
    )
    assert sum(model["shape"]["count"]) == 599
    assert lost.normal.lost and lost.normal.equity[-1] < 1e-6
    report.write(path, [report.Result("hold", lost, 0.0, False, None)], days[:100], 365, about)
