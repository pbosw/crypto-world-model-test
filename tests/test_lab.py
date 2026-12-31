"""Money adds up, nothing sees the future, and every attempt counts."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date, timedelta
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from lab import KEEP, Forecast, Model, bench, cli
from lab.account import Rules
from lab.attempts import Attempts
from lab.data import (
    Prices,
    _split,
    learn_from,
    random_exchanges,
    random_prices,
    read_prices,
)
from lab.engine import replay
from lab.features import NAMES, WINDOW, FeatureTable, one_day, places
from lab.plug import Past, available, load
from lab.score import best_by_luck, confidence, moments, not_luck, score
from lab.stats import books_error
from lab.view import offered_coins, usual_dollars

FREE = Rules(train_days=30, cost=0.0)
NAN = float("nan")
OHL = {"open": 0.1, "high": 0.5, "low": -0.5}


def made(*coins: list[float]) -> Prices:
    """30 flat days, then these prices."""
    close = np.array([[1.0] * 30 + c for c in coins]).T
    names = ("BTC", "ETH", "SOL")[: len(coins)]
    return Prices(names, date(2020, 1, 1), close, np.full(close.shape, 2e6), False)


def wants(**shares: float) -> type[Model]:
    class Fixed(Model):
        def decide(self, today):
            return {c: KEEP if c in today.held else s for c, s in shares.items()}

    return Fixed


def test_costs_and_cash() -> None:
    rules = Rules(train_days=30, cost=0.01)
    found = replay(made([1, 2, 2]), wants(BTC=0.5), rules)
    assert found.normal.equity == pytest.approx([1.0, 0.495 + 1.0, 0.495 + 1.0])
    assert (found.normal.trades, found.normal.fees) == (1, pytest.approx(0.005))
    assert found.double_cost.equity[-1] == pytest.approx(0.49 + 1.0)
    assert found.day_late.equity == pytest.approx([1.0, 1.0, 0.995])  # it missed the rise
    # Fees come out of the cash, and are never borrowed.
    assert replay(made([1, 1]), wants(BTC=1.0), rules).normal.equity[-1] == pytest.approx(1 / 1.01)


def test_a_gap_is_no_loss_but_the_end_of_a_coin_is() -> None:
    """Nothing tells the two apart before 28 days. A test that ends sooner names the coin."""
    gap = [1.0] + [NAN] * 27 + [1.0] * 3
    end = [1.0] + [NAN] * 30
    back = replay(made([1.0] * 31, gap), wants(BTC=0.1, ETH=0.1), FREE).normal
    gone = replay(made([1.0] * 31, end), wants(BTC=0.1, ETH=0.1), FREE).normal
    assert (back.lost, gone.lost) == ((), ("ETH",))
    assert back.equity == pytest.approx([1.0] * 31)
    assert gone.equity == pytest.approx([1.0] * 28 + [0.9] * 3)
    short = replay(made([1, 1, 1], [1, 1, NAN]), wants(ETH=0.1), FREE).normal
    assert (short.lost, short.unsure, short.equity[-1]) == ((), ("ETH",), pytest.approx(1.0))


def test_a_coin_with_a_new_name_is_sold_and_not_lost() -> None:
    prices = replace(made([1.0] * 31, [1, 2] + [NAN] * 29), renamed=frozenset({"ETH"}))
    run = replay(prices, wants(ETH=0.5), replace(FREE, cost=0.01)).normal
    assert (run.lost, run.unsure, run.trades) == ((), (), 2)
    assert run.equity[1:] == pytest.approx([1.495] + [1.485] * 29)
    assert books_error(run) < 1e-12


def test_double_costs_do_not_change_what_a_model_sees() -> None:
    seen = []

    class Spy(Model):
        def decide(self, today):
            seen.append(today.cost)
            return {}

    replay(made([1, 1, 1]), Spy, replace(FREE, cost=0.01))
    assert set(seen) == {0.01}


def test_what_the_cash_cannot_pay_is_not_bought() -> None:
    class Late(Model):
        def decide(self, today):
            return {"BTC": 1.0} if len(today.close) == 31 else {"BTC": KEEP, "ETH": 0.5}

    run = replay(made([1.0] * 4, [1.0] * 4), Late, replace(FREE, cost=0.006)).normal
    assert run.trades == 1 and not run.diary.shares[:, 1].any()


def test_a_forecast_keeps_a_coin_through_a_short_gap_only() -> None:
    class Rises(Forecast):
        def fit(self, x, y): ...
        def predict(self, x):
            return np.full(len(x), 0.05)

    prices = random_prices(2, days=460, coins=8)
    first = replay(prices, Rises, Rules(train_days=400)).normal
    coin = int(np.flatnonzero(first.diary.shares[5])[-1])
    prices.usd[406, coin] = 0.0  # its features stay unknown for 29 days
    shares = replay(prices, Rises, Rules(train_days=400)).normal.diary.shares[:, coin]
    assert shares[6] > 0 and shares[11] > 0 and shares[14] == 0


def test_a_day_late_keeps_what_it_bought() -> None:
    class Switch(Model):
        def decide(self, today):
            day = len(today.close) - 31
            return [{"BTC": 1.0}, {"ETH": 1.0}][day] if day < 2 else dict.fromkeys(today.held, KEEP)

    found = replay(made([1.0] * 6, [1, 1, 1, 1, 2, 2]), Switch, FREE)
    assert (found.normal.trades, found.day_late.trades) == (3, 3)
    assert found.day_late.equity[-1] == pytest.approx(2.0)


def test_a_price_of_zero_is_unknown() -> None:
    prices = made([1, 1, 1, 1], [1, 0, 1, 1])
    assert replay(prices, wants(BTC=0.5), FREE).normal.equity == pytest.approx([1.0] * 4)
    assert replay(prices, wants(ETH=0.5), FREE).normal.equity == pytest.approx([1.0] * 4)


@pytest.mark.parametrize("shares", [{"BTC": 1.1}, {"BTC": -0.1}, {"DOGE": 0.1}])
def test_no_borrowing_shorts_or_unknown_coins(shares: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="the model wants"):
        replay(made([1, 1, 1]), wants(**shares), FREE)


def test_no_model_can_reach_a_later_day() -> None:
    """Also not through the array behind the view, or the features."""

    class Spy(Model):
        def decide(self, today):
            now = len(today.close)
            assert today.day == date(2020, 1, now)
            assert np.isnan(today.close.base[now:]).all() and np.isnan(today.usd.base[now:]).all()
            with pytest.raises(ValueError, match="read-only"):
                today.close[0, 0] = 5
            return {}

    prices = random_prices(1, days=31)
    replay(prices, Spy, Rules(train_days=20))


@pytest.mark.parametrize("name", available())
def test_the_future_changes_nothing_before_it(name: str) -> None:
    kind, settings = load(name)
    if "epochs" in settings:
        # A small network that learned for one round can see the future as well as a large one.
        settings |= {"epochs": 1, "hidden": 8}
    prices = random_prices(5, days=500)
    other = random_prices(5, days=500)
    other.close[400:] *= np.exp(np.random.default_rng(1).normal(0, 1, other.close[400:].shape))
    rules = Rules(train_days=200, cost=0.0001)
    one, two = (replay(p, partial(kind, **settings), rules).normal for p in (prices, other))
    assert one.equity[:200].tobytes() == two.equity[:200].tobytes()
    assert one.equity[-1] != two.equity[-1]


@pytest.mark.parametrize("days", [5, 10, 20, 50, 100])
def test_the_trend_rule_matches_the_formula_of_the_study(days: int) -> None:
    prices, fee, start = random_prices(7, days=400), 0.002, 100
    level = prices.close[:, 0]
    kind, settings = load(f"trend:days={days}")
    rules = Rules(train_days=start, cost=fee)
    value, inside, equity = 1.0, False, [1.0]
    for day in range(start, 399):
        up = bool(level[day] > sum(level[day - days + 1 : day + 1]) / days)
        value *= 1 / (1 + fee) if up and not inside else 1 - fee if inside and not up else 1.0
        inside = up
        value *= level[day + 1] / level[day] if inside else 1.0
        equity.append(value)
    assert replay(prices, partial(kind, **settings), rules).normal.equity == pytest.approx(equity)


def test_a_model_that_learns_finds_a_real_pattern_and_nothing_in_noise() -> None:
    """Coins that rose go on rising: ridge must find it. Its answers come from fit and predict."""
    rng = np.random.default_rng(3)
    moves = rng.normal(0, 0.02, (900, 12))
    for day in range(1, 900):
        moves[day] += 0.5 * moves[day - 1]
    noise = random_prices(3, days=900)
    close = 100 * np.exp(moves.cumsum(axis=0))
    pattern = Prices(noise.names, noise.first, close, np.full(close.shape, 5e6), False)
    kind, _ = load("ridge")
    assert issubclass(kind, Forecast)
    new, rules = partial(kind, horizon=1), Rules(train_days=400, cost=0.0)
    found, nothing = replay(pattern, new, rules).normal, replay(noise, new, rules).normal
    assert moments(found.returns)[0] > 0.2 > abs(moments(nothing.returns)[0])


def bars(folder: Path, coin: str, days: int, late: int = 0) -> None:
    day = 86_400 * 10**9
    ends = [(18_000 + n) * day for n in range(1, days + 1)]
    path = folder / f"instrument_id={coin}-USD.SPOT.KRAKEN" / "bars.parquet"
    path.parent.mkdir(parents=True)
    frame = {
        "interval_ns": [day] * days + [60 * 10**9],
        "ts_event": [*ends, ends[0]],
        "ts_available": [e + 2 * 10**9 for e in ends[:-1]] + [ends[-1] + late, ends[0]],
        "close": [float(n) for n in range(1, days + 1)] + [999.0],
        **{k: [n + x for n in range(1, days + 1)] + [999.0] for k, x in OHL.items()},
        "volume": [10.0] * (days + 1),
    }
    pl.DataFrame(frame).write_parquet(path)


def test_files_of_daily_prices(tmp_path: Path) -> None:
    bars(tmp_path, "BTC", 5)
    bars(tmp_path, "ETH", 4, late=60 * 10**9)  # its last price came too late to act on
    found = read_prices(tmp_path, "KRAKEN")
    assert (found.names, found.first) == (("BTC", "ETH"), date(2019, 4, 14))
    np.testing.assert_equal(found.close[:, 1], [1, 2, 3, NAN, NAN])
    assert found.usd[4, 0] == 50
    assert found.ohl is not None
    np.testing.assert_allclose(found.ohl[2, 0], [3.1, 3.5, 2.5])
    assert np.isnan(found.ohl[3, 1]).all()


def test_a_new_coin_under_an_old_name_is_another_coin() -> None:
    frame = pl.DataFrame({"day": [0, 1, 5, 6, 7], "close": [2.0, 2.0, 2000.0, 100.0, 90.0]})
    (old, before), (new, after) = _split("X", frame)
    assert (old, new) == ("X until 1970-01-02", "X")  # a fall without days of silence is real
    assert (before["close"].to_list(), after.height) == ([2.0, 2.0], 3)


@pytest.mark.parametrize("shift", [-86_400, -1, 43_200])
def test_a_bar_that_is_double_or_unfinished_is_refused(tmp_path: Path, shift: int) -> None:
    bars(tmp_path, "BTC", 5)
    path = tmp_path / "instrument_id=BTC-USD.SPOT.KRAKEN" / "bars.parquet"
    frame = pl.read_parquet(path)
    moved = pl.when(pl.int_range(pl.len()) == 3).then(shift * 10**9).otherwise(0)
    frame.with_columns(pl.col("ts_event") + moved).write_parquet(path)
    with pytest.raises(ValueError, match="two prices for one day"):
        read_prices(tmp_path, "KRAKEN")
    early = frame.with_columns(ts_available=pl.col("ts_event") - 1)
    early.write_parquet(path)
    with pytest.raises(ValueError, match="before its day had ended"):
        read_prices(tmp_path, "KRAKEN")


def test_every_attempt_counts_and_no_line_can_change(tmp_path: Path) -> None:
    path = tmp_path / "attempts.jsonl"
    log = Attempts(path, earlier=5)
    assert log.start("ridge", "why", "a") == 6
    assert log.start("ridge", "it stopped, so again", "a") == 7
    log.finish(7, {"sharpe": 0.05}, 0.5, False)
    assert (log.total(), log.sharpes()) == (7, [0.05])
    lines = path.read_text().splitlines()
    first = json.loads(lines[0]) | {"why": "another reason"}
    path.write_text("\n".join([json.dumps(first), *lines[1:]]) + "\n")
    with pytest.raises(RuntimeError, match="changed"):
        Attempts(path, earlier=5)
    path.write_text("\n".join(lines[1:]) + "\n")
    with pytest.raises(RuntimeError, match="changed"):
        Attempts(path, earlier=5)


def test_luck_grows_with_the_number_of_attempts() -> None:
    year = 365**0.5
    assert round(best_by_luck(50, 1 / 1459) * year, 2) == 1.14  # values of the study
    best = best_by_luck(50, 1 / 1459)
    assert confidence(1.5 / year, best, 1460, -0.5, 6) == pytest.approx(0.759992, abs=5e-7)
    returns = np.random.default_rng(1).normal(0.001, 0.01, 1460)
    assert not_luck(returns, 1, []) > not_luck(returns, 50, []) > not_luck(returns, 5000, [])
    assert not_luck(returns[:1], 5, []) == 0.0  # one day proves nothing


def test_a_model_is_one_file_with_checked_settings(tmp_path: Path) -> None:
    (tmp_path / "mine.py").write_text(
        "from lab import Model\nclass Mine(Model):\n    days = 5\n    def decide(self, today):\n"
        "        return {}\n"
    )
    kind, settings = load("mine:days=9", tmp_path)
    assert (kind.__name__, settings) == ("Mine", {"days": 9})
    for wrong in ("mine:weeks=9", "mine:days", "other"):
        with pytest.raises(ValueError):
            load(wrong, tmp_path)


def test_each_feature_is_what_its_name_says() -> None:
    np.testing.assert_allclose(
        places(np.array([3.0, 1, 2, 2, 9])), [0.25, -0.5, -0.125, -0.125, 0.5]
    )
    rng = np.random.default_rng(8)
    close = 100 * np.exp(rng.normal(0, 0.04, (29, 7)).cumsum(axis=0))
    usd = np.exp(rng.normal(15, 0.5, (29, 7)))
    moves, market = np.log(close[1:] / close[:-1]), np.log(close[1:, 2] / close[:-1, 2])
    beta = [np.cov(m, market)[0, 1] / np.var(market, ddof=1) for m in moves.T]
    volume, swings = usd / close, [np.std(m, ddof=1) * 365**0.5 for m in moves.T]
    values = {
        "ret_1": close[28] / close[27],
        "ret_7": close[28] / close[21],
        "ret_14": close[28] / close[14],
        "ret_28": close[28] / close[0],
        "vol_28": swings,
        "from_high_28": close[28] / close[1:].max(axis=0),
        "from_average_20": close[28] / close[9:].mean(axis=0),
        "dollars_28": np.median(usd[1:], axis=0),
        "volume_ratio": volume[28] / volume[1:].mean(axis=0),
        "illiquidity_28": (abs(moves) / usd[1:]).mean(axis=0),
        "beta_28": beta,
        "alpha_28": moves.sum(axis=0) - np.array(beta) * market.sum(),
    }
    found = dict(zip(NAMES, one_day(close, usd, btc=2).T, strict=True))
    for name, value in values.items():
        place = np.argsort(np.argsort(value)) / 6 - 0.5
        np.testing.assert_allclose(found[f"rank_{name}"], place, err_msg=name)
    np.testing.assert_allclose(found["vol_28"], swings)
    np.testing.assert_allclose(found["btc_vol_28"], swings[2])
    np.testing.assert_allclose(found["btc_ret_28"], market.sum())
    np.testing.assert_allclose(found["rising_share"], np.mean(close[28] > close[0]))


def test_the_scores_are_worked_out_by_hand() -> None:
    sharpe, skew, kurtosis = moments(np.array([0.01, 0.01, 0.01, -0.01]))
    assert sharpe == pytest.approx(0.005 / 0.01)
    assert (skew, kurtosis) == (pytest.approx(-2 / 3**0.5), pytest.approx(7 / 3))
    run = replay(made([1, 2, 1, 4]), wants(BTC=1.0), Rules(train_days=30, cost=0.01))
    found = score("x", run, year=3)
    assert found.became == pytest.approx(4000 / 1.01)  # after 3 days, so after one year
    assert found.yearly == pytest.approx(4 / 1.01 - 1)
    assert score("x", run, year=6).yearly == pytest.approx((4 / 1.01) ** 2 - 1)  # half a year
    assert found.double_cost == pytest.approx(4000 / 1.02)
    assert found.day_late == pytest.approx(2000 / 1.01)
    assert (found.fall, found.trades) == (pytest.approx(0.5), 1)
    assert found.fees == pytest.approx(10 / 1.01)


def test_a_model_sees_today_and_its_share_of_the_account() -> None:
    seen = []

    class Spy(Model):
        def decide(self, today):
            seen.append((today.held.get("BTC"), today.close[-1, 0], today.usd[-1, 0]))
            return {"BTC": KEEP if today.held else 0.5}

    prices = made([1, 2, 2])
    prices.usd[31] = 3e6
    replay(prices, Spy, FREE)
    assert seen[0] == (None, 1.0, 2e6)
    # Three accounts are asked each day, and the first has normal costs.
    assert seen[3] == pytest.approx((1 / 1.5, 2.0, 3e6))


def test_a_wish_for_a_coin_without_a_price_is_refused() -> None:
    run = replay(made([1, 1, 1], [NAN, 1, 1]), wants(ETH=0.5), FREE).normal
    assert (run.trades, run.refused) == (1, 1)  # no price today, but one tomorrow


class Says(Forecast):
    """Expects this gain for every coin."""

    gain = 0.0
    hold = 4

    def forecast(self, today, coins):
        return np.full(len(coins), self.gain)


def on_a_day(held: dict[str, float], cost: float = 0.0) -> Past:
    p = random_prices(4, days=60, coins=8)
    table = FeatureTable(p.close, p.usd, p.names)
    return Past(p.day(59), p.names, p.close, p.usd, p.names[1:3], held, cost, table)


def test_a_forecast_trims_a_coin_only_when_it_is_far_too_large() -> None:
    names = random_prices(4, days=60, coins=8).names
    found = Says(gain=0.1).decide(on_a_day({names[0]: 0.6, names[3]: 0.4}))
    assert found[names[0]] == 0.25 and np.isnan(found[names[3]])
    assert found[names[1]] == found[names[2]] == 0.25


def test_a_forecast_of_nothing_is_no_reason_to_hold_or_buy() -> None:
    names = random_prices(4, days=60, coins=8).names
    assert Says(gain=0.0).decide(on_a_day({names[0]: 0.3})) == {}
    assert Says(gain=0.02).decide(on_a_day({}, cost=0.01)) == {}  # it must beat two costs
    assert len(Says(gain=0.021).decide(on_a_day({}, cost=0.01))) == 2


@pytest.mark.parametrize("relative", [False, True])
def test_a_relative_model_learns_the_gain_without_that_of_the_market(relative: bool) -> None:
    learned = []

    class Spy(Says):
        def learn(self, past, y, rows):
            learned.append((y, rows))

    model, past = Spy(relative=relative), on_a_day({})
    model.train(past)
    ((y, rows),) = learned
    real = np.log(past.close[7:] / past.close[:-7])
    market = np.array([r[k].mean() if k.any() else 0.0 for r, k in zip(real, rows, strict=True)])
    np.testing.assert_allclose(y[rows], (real - relative * market[:, None])[rows])
    assert model._level == pytest.approx(real[rows].mean() if relative else 0.0)


def test_the_table_of_features_uses_the_29_days_that_end_that_day() -> None:
    p = random_prices(4, days=40, coins=8)
    found = FeatureTable(p.close, p.usd, p.names).until(40)
    assert np.isnan(found[: WINDOW - 1]).all()
    for row in (WINDOW - 1, 35):
        days = slice(row + 1 - WINDOW, row + 1)
        np.testing.assert_array_equal(found[row], one_day(p.close[days], p.usd[days], 0))


@pytest.mark.parametrize(
    ("silent", "price", "coins"),
    [(3, 20.0, 2), (3, 0.2, 2), (2, 20.0, 1), (3, 19.0, 1), (3, 0.3, 1)],
)
def test_only_silence_and_a_tenfold_price_make_another_coin(
    silent: int, price: float, coins: int
) -> None:
    frame = pl.DataFrame({"day": [0, 1, 1 + silent], "close": [2.0, 2.0, price]})
    assert len(_split("X", frame)) == coins


@pytest.mark.parametrize(("venue", "coins"), [("BINANCE", 2), ("KRAKEN", 1)])
def test_only_binance_gives_an_old_name_to_a_new_coin(
    tmp_path: Path, venue: str, coins: int
) -> None:
    bars(tmp_path, "BTC", 9)
    old = tmp_path / "instrument_id=BTC-USD.SPOT.KRAKEN"
    folder = old.rename(tmp_path / f"instrument_id=BTC-USD.SPOT.{venue}")
    frame = pl.read_parquet(folder / "bars.parquet", hive_partitioning=False)
    late = pl.when(pl.col("close") > 5).then(1000).otherwise(1)
    kept = frame.filter(~pl.col("close").is_between(3, 5)).with_columns(pl.col("close") * late)
    kept.write_parquet(folder / "bars.parquet")
    assert len(read_prices(tmp_path, venue).names) == coins


def test_a_real_test_records_and_shows_results_without_a_verdict(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    prices = random_prices(3, days=500)
    rules = Rules(train_days=300)
    market = bench.Market(
        rules, ["hold"], "nowhere", random_prices, lambda: "files", lambda: prices
    )
    (tmp_path / "lab.toml").write_text("")
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    monkeypatch.setattr(bench, "config", lambda: {"earlier_attempts": 5})
    monkeypatch.setattr(bench, "market", lambda *_: market)
    assert cli.main(["run", "trend", "--at-once=1", "--real"]) == 0
    assert cli.main(["run", "trend", "--at-once=1", "--real"]) == 0  # as often as you like
    shown = capsys.readouterr().out
    log = Attempts(tmp_path / "attempts.jsonl", 5)
    end = log.lines()[-1]
    assert end["score"]["model"] == "trend" and 0 <= end["sure"] <= 1 and not end["future"]
    assert log.total() == 7
    assert f"not luck, after all attempts: {end['sure']:.1%}" in shown
    old = {"became": 900.0, "fall": 0.64, "sharpe": 0.0, "year": 365}
    log._add({"number": log.start("ridge", "why", "b"), "score": old, "drop": ["it lost money"]})
    assert cli.main(["log"]) == 0
    shown += capsys.readouterr().out
    assert "worst fall 64%" in shown  # a line from when the lab still gave a verdict
    page = next((tmp_path / "var" / "reports").glob("*.html"))
    for text in (shown, page.read_text()):
        assert not any(word in text for word in ("KEEP", "DROP", "Keep this", "Drop this"))


def test_a_period_gives_what_the_models_would_have_done_then(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    prices, rules = random_prices(3, days=500), Rules(train_days=300, retrain_days=1000)
    first, last = prices.day(350), prices.day(419)
    some, own = bench.between(prices, rules, first, last)
    short, whole = replay(some, wants(BTC=1.0), own).normal, replay(prices, wants(BTC=1.0), rules)
    assert (some.day(own.train_days), some.day(-1), len(short.equity)) == (first, last, 70)
    # Holding one coin earns the same each day, whenever it began. Only the purchase is new.
    assert short.returns[1:] == pytest.approx(whole.normal.returns[51:119], abs=1e-9)
    assert bench.between(prices, rules, None, None)[1] == rules
    for a, b in ((299, 419), (350, 376), (419, 350)):
        with pytest.raises(ValueError, match="choose"):
            bench.between(prices, rules, prices.day(a), prices.day(b))
    with pytest.raises(ValueError, match="choose days from"):
        bench.between(prices, rules, None, prices.day(-1) + timedelta(days=1))

    market = bench.Market(
        rules, ["hold"], "nowhere", random_prices, lambda: "files", lambda: prices
    )
    (tmp_path / "lab.toml").write_text("")
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    monkeypatch.setattr(bench, "config", lambda: {"earlier_attempts": 5})
    monkeypatch.setattr(bench, "market", lambda *_: market)
    run, log = ["run", "trend", "--at-once=1"], Attempts(tmp_path / "attempts.jsonl", 5)
    assert cli.main([*run, f"--from={first}", f"--to={last}"]) == 1  # only for real prices
    assert cli.main([*run, "--to=2099-01-01", "--real"]) == 1
    assert log.total() == 5  # nothing was tested
    assert cli.main([*run, f"--from={first}", f"--to={last}", "--real"]) == 0
    assert f"{first} to {last}" in capsys.readouterr().out
    assert log.lines()[0]["days"] == f"{first} to {last}"
    assert log.total() == 6 and log.sharpes() == []  # it counts, but not for the spread
    assert cli.main(["log"]) == 0 and f"{first} to {last}" in capsys.readouterr().out


def test_every_coin_with_a_price_is_offered_the_most_traded_first() -> None:
    prices = made([1, 1], [1, 1], [NAN, 1])
    prices.usd[:, 0], prices.usd[:, 1] = 5.0, 9.0  # dollars: no coin is too small
    assert list(offered_coins(prices, 30).items()) == [("ETH", 9.0), ("BTC", 5.0)]
    assert next(iter(offered_coins(prices, 31))) == "SOL"
    new = made([1.0] * 5, [1.0] * 5)
    new.close[:32, 1] = new.usd[:32, 1] = NAN
    new.usd[33, 1] = 0.0
    # Two days, of which one without trading: the days before it began do not count.
    assert usual_dollars(new, 33)[1] == 1e6 and usual_dollars(new, 31)[1] == 0.0


def test_a_large_order_in_a_small_coin_costs_more_and_is_never_larger_than_a_normal_day() -> None:
    rules = replace(FREE, cost=0.01, push=0.02, account=1000.0)
    prices = made([1, 1], [1, 1])
    prices.usd[:, 1] = 1600.0
    large = replay(prices, wants(ETH=0.4), rules)  # $400 is a quarter of a day: half of 2% more
    assert large.normal.fees == pytest.approx(0.4 * 0.02)
    assert large.double_cost.fees == pytest.approx(0.4 * 0.04)
    assert replay(prices, wants(BTC=0.4), rules).normal.fees == pytest.approx(0.4 * 0.01, rel=0.03)
    prices.usd[:, 1] = 100.0
    run = replay(prices, wants(ETH=0.4), rules).normal
    assert (run.reduced, run.diary.trades[0].amount) == (1, pytest.approx(0.1))
    assert books_error(run) < 1e-12
    # Ten times the account, so ten times the order.
    rich = replay(prices, wants(ETH=0.05), replace(rules, account=10_000.0)).normal
    assert rich.diary.trades[0].amount == pytest.approx(0.01)


def test_a_purchase_that_is_too_large_for_one_day_goes_on_the_next_day() -> None:
    rules = replace(FREE, account=1000.0)
    prices = made([1, 1, 1, 1, 1, 1])
    prices.usd[:] = 150.0
    run = replay(prices, wants(BTC=0.4), rules).normal
    assert run.diary.shares[:5, 0] == pytest.approx([0.15, 0.3, 0.4, 0.4, 0.4])
    assert (run.trades, run.reduced) == (3, 2)
    assert books_error(run) < 1e-12

    class Leaves(Model):  # it changes its mind, so the rest is not bought
        def decide(self, today):
            return {"BTC": 0.4} if len(today.close) == 31 else {}

    assert replay(prices, Leaves, rules).normal.diary.shares[1, 0] == 0.0


def test_an_unknown_price_stops_no_other_purchase() -> None:
    class Both(Model):
        def decide(self, today):
            wish = {"ETH": KEEP if today.held else 0.1}
            return wish if len(today.close) == 31 else wish | {"BTC": 0.5}

    run = replay(made([1, 1, 1], [1, NAN, 1]), Both, FREE).normal
    assert run.diary.shares[1] == pytest.approx([0.5, 0.1])


def test_two_tests_can_write_down_their_attempts_at_once(tmp_path: Path) -> None:
    path = tmp_path / "attempts.jsonl"

    def many(name: str) -> None:
        for _ in range(20):
            Attempts(path, 0).start(name, "", name)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(many, "abcd"))
    assert [e["number"] for e in Attempts(path, 0).lines()] == list(range(1, 81))


def test_two_exchanges_are_put_side_by_side() -> None:
    days = np.arange(1.0, 11.0)[:, None]
    better = Prices(("ETH", "BTC", "X"), date(2020, 1, 1), days * [1, 100, 5], days * 0 + 9e6, True)
    better = replace(better, usd=np.full((10, 3), 9e6))
    trade = Prices(
        ("BTC", "Y", "ETH"), date(2020, 1, 6), days[5:9] * [101, 1, 2], np.full((4, 3), 7.0), True,
        frozenset({"ETH", "Y"}),
    )  # fmt: skip
    found = learn_from(better, trade, before=3)
    assert (found.names, found.first) == (("BTC", "ETH"), date(2020, 1, 3))
    assert found.renamed == {"ETH"} and found.fill is not None and found.traded is not None
    assert found.close.tolist() == [[100.0 * n, n] for n in range(3, 10)]
    assert np.isnan(found.fill[:3]).all() and np.isnan(found.traded[:3]).all()
    assert found.fill[3:].tolist() == [[101.0 * n, 2 * n] for n in range(6, 10)]
    with pytest.raises(ValueError, match="in common"):
        learn_from(better, replace(trade, names=("A", "B", "C")), 3)


def two(close: list[float], fill: list[float]) -> Prices:
    known = made(close)
    ours = made(fill)
    return replace(known, fill=ours.close, traded=np.full(ours.close.shape, 1e12))


def test_an_old_close_is_never_a_bargain() -> None:
    """The other exchange shows 2 while our close is still 1: nobody sells at 1 any more."""

    class Once(Model):
        def decide(self, today):
            return {"BTC": 1.0} if len(today.close) == 31 else {}

    run = replay(two([2, 2, 2], [1, 2, 2]), Once, FREE).normal
    assert run.equity == pytest.approx([1.0, 1.0, 1.0])  # it paid 2, so it gained nothing
    assert books_error(run) < 1e-12
    # A sale while our close is still 2, and the real price is 1, brings in 1.
    assert replay(two([2, 1, 1], [2, 2, 1]), Once, FREE).normal.equity[-1] == pytest.approx(0.5)
    # Our price is the better one for a buyer who sees 1: it still pays our price.
    assert replay(two([1, 2, 2], [2, 2, 2]), Once, FREE).normal.equity == pytest.approx([1.0] * 3)


def test_a_coin_that_only_we_still_trade_is_sold() -> None:
    """The model sees no price any more and would keep it for ever."""
    prices = two([1.0] * 3 + [NAN] * 9, [1.0] * 12)
    run = replay(prices, wants(BTC=0.5), FREE).normal
    assert run.diary.shares[8, 0] == pytest.approx(0.5)  # six days: it can still come back
    assert run.diary.shares[9, 0] == 0.0
    assert [t.amount for t in run.diary.trades] == pytest.approx([0.5, -0.5])


def test_the_history_of_a_coin_is_hidden_until_it_can_be_traded() -> None:
    prices = random_prices(3, days=130, coins=8)
    fill = prices.close.copy()
    fill[:110, 1] = np.nan
    prices = replace(prices, fill=fill, traded=prices.usd.copy())
    seen = []

    class Spy(Model):
        def train(self, past):
            seen.append(("train", len(past.close), np.isfinite(past.close[:, 1]).sum()))
            assert np.isfinite(past.features()[-1, 1]).all() == (len(past.close) > 110)

        def decide(self, today):
            count = len(today.close)
            seen.append(("ETH" in today.coins, count, np.isfinite(today.close[:, 1]).sum()))
            fresh = FeatureTable(today.close, today.usd, today.names).until(count)
            np.testing.assert_array_equal(today.features()[-40:], fresh[-40:])
            return {}

    replay(prices, Spy, Rules(train_days=100, retrain_days=15))
    for what, count, known in seen:
        assert known == (count if count > 110 else 0)
        assert what == "train" or what == (count > 110)


def test_nobody_wins_on_two_random_exchanges() -> None:
    kind, settings = load("ridge")
    prices, rules = random_exchanges(2, days=700), Rules(train_days=400, push=0.02)
    run = replay(prices, partial(kind, **(settings | {"edge": -9.0})), rules).normal
    assert run.trades > 10 and books_error(run) < 1e-9 and run.equity[-1] < 1.2


# SHORTS: SWITCHED OFF FOR NOW. See lab/engine.py.

# def test_a_short_gains_when_the_price_falls() -> None:
#     down = replay(made([1.0, 0.5, 0.5]), wants(BTC=-0.5), FREE).normal
#     up = replay(made([1.0, 1.5, 1.5]), wants(BTC=-0.5), FREE).normal
#     assert down.equity == pytest.approx([1.0, 1.25, 1.25])
#     assert up.equity == pytest.approx([1.0, 0.75, 0.75])
#     assert down.diary.shares[0, 0] == pytest.approx(-0.5)
#
#
# def test_a_short_pays_for_its_trades_and_for_what_it_borrows() -> None:
#     class Once(Model):
#         def decide(self, today):
#             return {"BTC": -0.5} if len(today.close) == 31 else {}
#
#     run = replay(made([1.0] * 3), Once, replace(FREE, cost=0.01, borrow=0.002)).normal
#     assert run.equity == pytest.approx([1.0, 1 - 0.005 - 0.001, 1 - 0.005 - 0.001 - 0.005])
#     assert (run.trades, run.fees) == (2, pytest.approx(0.011))
#     assert books_error(run) < 1e-12
#
#
# def test_long_and_short_together_stay_within_the_account() -> None:
#     with pytest.raises(ValueError, match="1 is everything"):
#         replay(made([1.0] * 3, [1.0] * 3), wants(BTC=0.6, ETH=-0.6), FREE)
#     run = replay(made([1.0] * 3, [1.0] * 3), wants(BTC=0.5, ETH=-0.5), replace(FREE, cost=0.01))
#     assert np.abs(run.normal.diary.shares).sum(axis=1).max() <= 1 + 1e-9
#     assert run.normal.diary.shares[0] == pytest.approx([0.5, -0.5], abs=1e-3)
#
#
# def test_a_short_that_loses_too_much_is_closed_by_force() -> None:
#     called = replay(made([1.0, 1.95, 3.0]), wants(BTC=-1.0), FREE).normal
#     assert (called.forced, called.trades) == (1, 2)
#     assert called.equity == pytest.approx([1.0, 0.05, 0.05])
#     ruined = replay(made([1.0, 5.0, 1.0]), wants(BTC=-1.0), FREE)
#     assert ruined.normal.equity.tolist() == [1.0, 0.0, 0.0]  # never below zero
#     assert ruined.normal.forced == 1 and books_error(ruined.normal) < 1e-12
#
#
# def test_a_short_gains_nothing_when_a_coin_disappears() -> None:
#     gone = replay(made([1.0] * 31, [1.0] + [NAN] * 30), wants(ETH=-0.5), FREE).normal
#     assert gone.lost == () and gone.trades == 2
#     assert gone.equity == pytest.approx([1.0] * 31)
#
#
# def test_from_long_to_short_in_one_order() -> None:
#     class Turns(Model):
#         def decide(self, today):
#             return {"BTC": 0.5 if len(today.close) == 31 else -0.5}
#
#     run = replay(made([1.0, 1.0, 0.5]), Turns, FREE).normal
#     assert (run.trades, run.equity[-1]) == (2, pytest.approx(1.25))
#
#
# def test_random_longs_and_shorts_keep_the_books_right() -> None:
#     class Wild(Model):
#         def __init__(self) -> None:
#             self.random = np.random.default_rng(3)
#
#         def decide(self, today):
#             some = self.random.permutation(today.coins)[:4]
#             size = self.random.uniform(-0.25, 0.25, len(some))
#             return dict(zip(map(str, some), size, strict=True))
#
#     rules = Rules(train_days=200, push=0.02, borrow=0.0012)
#     tested = replay(random_exchanges(5, days=500, coins=10), Wild, rules)
#     for run in (tested.normal, tested.double_cost, tested.day_late):
#         assert books_error(run) < 1e-9 and (run.diary.shares < 0).any()
#         assert (run.equity >= 0).all()
#
#
# @pytest.mark.parametrize("name", ["ridge"])
# def test_a_model_can_sell_the_worst_coins_short(name: str) -> None:
#     prices, rules = random_prices(4, days=460, coins=20), Rules(train_days=400)
#     kind = load(name)[0]
#     shares = replay(prices, partial(kind, hold=2, short=2), rules).normal.diary.shares
#     assert ((shares > 0).sum(axis=1) <= 2).all() and ((shares < 0).sum(axis=1) <= 2).all()
#     assert (shares < 0).any()
#     assert (replay(prices, kind, rules).normal.diary.shares >= 0).all()  # not unless asked
#
#
# def test_trend_can_be_short_below_its_average() -> None:
#     prices = made([1.0, 2.0, 0.5, 0.4])
#     kind = partial(load("trend")[0], days=20, short=0.5)
#     shares = replay(prices, kind, FREE).normal.diary.shares
#     assert shares[1, 0] > 0 and shares[2, 0] == pytest.approx(-0.5)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="without the end of its last line, the log of attempts is unreadable after the next one",
)
def test_known_defect_a_cut_line_end_does_not_break_the_log_of_attempts(tmp_path: Path) -> None:
    path = tmp_path / "attempts.jsonl"
    Attempts(path, 0).start("ridge", "", "a")
    path.write_text(path.read_text().rstrip("\n"))
    Attempts(path, 0).start("ridge", "", "b")
    try:
        many = len(Attempts(path, 0).lines())
    except ValueError:
        many = 0
    assert many == 2


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="a new version of a library, such as torch, still counts as exactly the same test",
)
def test_known_defect_the_mark_of_a_test_knows_the_versions_of_the_libraries(
    tmp_path: Path, monkeypatch
) -> None:
    for name in ("lab.toml", "uv.lock"):
        (tmp_path / name).write_text("")
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    before = bench.mark_of("trend", "files")
    (tmp_path / "uv.lock").write_text("torch 3")
    assert bench.mark_of("trend", "files") != before
