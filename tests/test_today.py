"""The paper bot gets the same answer as a backtest would give on that day."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from lab import KEEP, bench, cli
from lab.account import Rules
from lab.data import random_exchanges
from lab.engine import replay
from lab.plug import load
from lab.today import today

RULES = Rules(train_days=400, retrain_days=91, push=0.02)


@pytest.mark.parametrize("name", ["ridge", "trend", "hold"])
def test_it_answers_as_the_backtest_does(name: str, tmp_path: Path) -> None:
    prices = random_exchanges(4, days=560)
    kind, settings = load(name)
    asked = []

    class Spy(kind):  # type: ignore[misc, valid-type]
        def decide(self, now):
            answer = dict(super().decide(now))
            asked.append((len(now.close), dict(now.held), answer))
            return answer

    replay(replace(prices, close=np.vstack([prices.close, prices.close[-1:]]),
                   usd=np.vstack([prices.usd, prices.usd[-1:]]),
                   ohl=np.vstack([prices.ohl, prices.ohl[-1:]]),
                   fill=np.vstack([prices.fill, prices.fill[-1:]]),
                   traded=np.vstack([prices.traded, prices.traded[-1:]])),
           lambda: Spy(**settings), RULES)  # fmt: skip
    _, held, right = next(x for x in reversed(asked) if x[0] == 560)
    for _ in range(2):  # the second time from the file
        found = today(name, prices, RULES, held, prices.day(-1), tmp_path)
        want = {c: None if s is KEEP or s != s else s for c, s in right.items() if s != 0}
        assert found == pytest.approx(want)
    assert len(list(tmp_path.glob("*.pickle"))) == 1


def test_old_prices_give_no_answer() -> None:
    prices = random_exchanges(4, days=500)
    with pytest.raises(ValueError, match="the prices end on"):
        today("trend", prices, RULES, {}, prices.day(-2))


def test_the_command_reads_what_is_held_and_answers_on_one_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    prices = random_exchanges(4, days=900)
    day = prices.day(-1).isoformat()
    real = bench.market
    monkeypatch.setattr(bench, "market", lambda c: replace(real(c), read=lambda: prices))
    monkeypatch.setattr("sys.stdin.read", lambda: json.dumps({"day": day, "held": {"GONE": 0.1}}))
    assert cli.main(["decide", "hold", "--data", str(tmp_path), "--keep", str(tmp_path)]) == 0
    answer = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert answer == {"day": day, "wanted": {"BTC": 1.0}}
