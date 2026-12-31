"""Training at the same time must give the very same result as training in turn."""

import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from functools import partial

import numpy as np
import pytest

from lab import crew, view
from lab.account import Rules
from lab.crew import Crew
from lab.data import random_prices
from lab.engine import replay
from lab.live import born
from lab.plug import MODELS, load

RULES = Rules(train_days=400, retrain_days=50)
TEXTS = ("ridge", "gru:epochs=2,members=2")


@pytest.mark.parametrize("text", TEXTS)
def test_the_result_is_the_same_to_the_last_bit(text: str) -> None:
    prices = random_prices(1, days=480, coins=12)
    kind, settings = load(text)
    new = partial(kind, **settings)
    with Crew(2 * kind._threads) as many:
        teach = many.teacher(text)
        assert teach is not None
        found = replay(prices, new, RULES, teach)
    alone = replay(prices, new, RULES)
    assert alone.normal.trades > 0
    for one, other in zip(vars(found).values(), vars(alone).values(), strict=True):
        assert one.equity.tobytes() == other.equity.tobytes()
        assert one.diary.trades == other.diary.trades


def test_a_training_is_given_no_later_day() -> None:
    prices = random_prices(1, days=480, coins=12)
    lessons = view.lessons_of(prices, RULES)
    assert list(lessons) == [400, 450]
    for row, lesson in lessons.items():
        past = lesson.past()
        assert past.day == prices.day(row) and past.ohl is not None
        assert len(past.close) == len(past.usd) == len(past.ohl) == row + 1
        assert not (past.close.flags.writeable or past.usd.flags.writeable)
        np.testing.assert_array_equal(past.close[-1], prices.close[row])


def test_a_mistake_in_a_training_is_told() -> None:
    prices = random_prices(1, days=480, coins=12)
    prices.usd[:] = 0.0  # nothing was traded, so nothing to learn from
    kind, _ = load("ridge")
    with Crew(2) as two, pytest.raises(ValueError, match="no coin has enough history"):
        replay(prices, kind, RULES, two.teacher("ridge"))
    lesson = view.lessons_of(prices, RULES)[400]
    with pytest.raises(ValueError, match="changed during the test"):
        crew._train("ridge", b"older", lesson)


def test_the_card_gets_no_more_than_it_and_the_memory_can_take(monkeypatch) -> None:
    kind, _ = load("gru")
    for card, free, many in ((True, 99_000, 4), (True, 3_300, 2), (False, 99_000, 8)):
        monkeypatch.setattr(crew, "_on_card", lambda kind, card=card: card and kind._card)
        monkeypatch.setattr(crew, "_free", lambda free=free: free)
        with Crew(8) as eight:
            assert eight.teacher("gru") and eight.teacher("ridge")
            assert set(eight._pools) == {many, 8}
    monkeypatch.setattr(crew, "_on_card", lambda _: True)
    monkeypatch.setattr(crew, "_free", lambda: 1_500)
    with Crew(8) as eight:
        assert eight.teacher("gru") is None
    monkeypatch.undo()
    monkeypatch.setenv("LAB_CPU", "1")
    assert not crew._on_card(kind)


_KILLED = """
import os, time
from lab.crew import Crew
if __name__ == "__main__":
    crew = Crew(2)
    crew.teacher("ridge")
    pool = crew._pools[2]
    print(pool.submit(os.getpid).result(), flush=True)
    for _ in range(4):
        pool.submit(time.sleep, 20)
    time.sleep(20)
"""


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="if the lab itself is killed, its trainings go on and keep their memory",
)
def test_known_defect_a_killed_lab_ends_its_trainings(tmp_path) -> None:
    script = tmp_path / "killed.py"
    script.write_text(_KILLED)
    lab = subprocess.Popen(
        [sys.executable, str(script)],
        stdout=subprocess.PIPE,
        text=True,
        env=os.environ | {"PYTHONPATH": str(MODELS.parent)},
        start_new_session=True,
    )
    assert lab.stdout is not None
    try:
        worker = int(lab.stdout.readline())
        lab.kill()
        lab.wait()
        time.sleep(2)
        assert born(worker) is None
    finally:
        with suppress(ProcessLookupError):  # nothing is left once this is repaired
            os.killpg(lab.pid, signal.SIGKILL)
