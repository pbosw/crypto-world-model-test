"""Every way to see the future that was tried must be found, and an honest model must pass."""

from dataclasses import replace
from functools import partial

import numpy as np
import pytest

from lab import KEEP, Model, future, view
from lab.account import Rules
from lab.crew import Crew
from lab.data import Prices, random_exchanges, random_prices
from lab.engine import replay
from lab.future import Keeper, looks_ahead, other_future
from lab.plug import load

RULES = Rules(train_days=100, retrain_days=60, cost=0.001)
ENDS = "COIN5 until 2020-12-01"
_world: list[Prices] = []  # a model that cheats looks here


def prices(days: int = 400, two: bool = False) -> Prices:
    found = (random_exchanges if two else random_prices)(3, days=days, coins=8)
    if found.fill is not None:
        found.fill[:250, 1] = np.nan  # nobody could trade it yet at the first trainings
    names = tuple(ENDS if n == "COIN5" else n for n in found.names)
    return replace(found, names=names, renamed=frozenset({ENDS}))


def best(today, values):
    gain = np.nan_to_num(values / today.close[-1])
    return max(today.coins, key=lambda c: gain[today.names.index(c)])


class Honest(Model):
    def decide(self, today):
        return {best(today, today.close[-2] ** 2 / today.close[-1]): 1.0}


class Later(Model):
    days = 1
    high = False

    def decide(self, today):
        world = _world[-1]
        values = world.ohl[..., 1] if self.high else world.close
        return {best(today, values[min(len(today.close) - 1 + self.days, len(values) - 1)]): 1.0}


class LearnsLater(Model):
    days = 1

    def train(self, past):
        close = _world[-1].close
        self.pick = best(past, close[min(len(past.close) - 1 + self.days, len(close) - 1)])

    def decide(self, today):
        return {self.pick: KEEP if self.pick in today.held else 1.0}


class Names(Model):
    def decide(self, today):
        good = [c for c in today.coins if "until" not in c]
        return dict.fromkeys(good, 1 / len(good))


class Equal(Model):
    def decide(self, today):
        return dict.fromkeys(today.coins[:3], 0.3)


def ask(new, monkeypatch, two: bool = False) -> list[str]:
    def watched(world, *others, **more):
        _world.append(world)
        return replay(world, *others, **more)

    monkeypatch.setattr(future, "replay", watched)
    real, keeper = prices(two=two), Keeper(new, None)
    watched(real, new, RULES, keeper)
    return looks_ahead(real, new, RULES, keeper.models)


def test_an_honest_model_passes(monkeypatch) -> None:
    assert ask(Honest, monkeypatch) == ask(Equal, monkeypatch) == []


@pytest.mark.parametrize(
    "new",
    [
        *(partial(Later, days=n) for n in (1, 2, 3, 7, 30)),
        *(partial(LearnsLater, days=n) for n in (1, 7, 43, 91)),
        partial(Later, high=True),
        Names,
    ],
)
def test_a_model_that_sees_later_prices_is_found(new, monkeypatch) -> None:
    assert ask(new, monkeypatch)


class OurPrice(Model):
    """It sees tomorrow's close of the exchange where we trade."""

    def decide(self, today):
        ours = _world[-1].fill
        found = best(today, ours[min(len(today.close), len(ours) - 1)])
        return {found: 1.0}


class Oldest(Model):
    """It wants the coin whose first price was the lowest, also if nobody could trade it yet."""

    def train(self, past):
        self.pick = past.names[int(np.argmin(np.nan_to_num(past.close[0], nan=np.inf)))]

    def decide(self, today):
        return {self.pick: 0.5, "BTC": 0.3 if self.pick != "BTC" else 0.5}


def test_with_two_exchanges_too(monkeypatch) -> None:
    assert ask(Honest, monkeypatch, two=True) == ask(Oldest, monkeypatch, two=True) == []
    for new in (Later, LearnsLater, OurPrice, Names):
        assert ask(new, monkeypatch, two=True)
    nothing = lambda p, row: np.zeros(len(p.names), dtype=bool)  # noqa: E731
    monkeypatch.setattr(view, "hidden_coins", nothing)
    assert "what a training is given" in ask(Honest, monkeypatch, two=True)


def test_a_mistake_of_the_engine_is_found(monkeypatch) -> None:
    offered, lessons = view.offered_coins, view.lessons_of
    tomorrow = lambda p, row: offered(p, min(row + 1, len(p.close) - 1))  # noqa: E731
    monkeypatch.setattr(view, "offered_coins", tomorrow)
    assert "what a trained model decides" in ask(Equal, monkeypatch)
    monkeypatch.setattr(view, "offered_coins", offered)

    def longer(p, rules):
        return {r: replace(x, close=p.close[: r + 2]) for r, x in lessons(p, rules).items()}

    monkeypatch.setattr(future, "lessons_of", longer)
    assert "what a training is given" in ask(Equal, monkeypatch)


@pytest.mark.parametrize(
    "text",
    [
        "ridge",
        "gru:epochs=2,members=2",
        "gru_calm:epochs=2,members=2",
    ],
)
def test_a_model_that_learns_passes_also_in_other_processes(text: str) -> None:
    real, rules = prices(330), Rules(train_days=250, retrain_days=40)
    kind, settings = load(text)
    new = partial(kind, **settings)
    with Crew(2) as crew:
        keeper = Keeper(new, crew.teacher(text))
        replay(real, new, rules, keeper)
        assert len(keeper.models) == 2
        assert looks_ahead(real, new, rules, keeper.models, new, crew.teacher(text)) == []


def test_a_renamed_coin_without_a_price_that_day_has_not_ended_in_the_other_world() -> None:
    """In the first real test of momentum_traded this was taken for a look into the future."""
    real = random_exchanges(4, days=300)
    assert real.fill is not None and real.traded is not None
    real.fill[150:290, 1] = real.traded[150:290, 1] = np.nan
    real.fill[150:, 2] = real.traded[150:, 2] = np.nan
    real = replace(real, renamed=frozenset(real.names[1:3]))
    for row in range(150, 288):
        later = np.isfinite(other_future(real, row).ours[row:])
        assert later[:, 1].any() and not later[:, 2].any()
