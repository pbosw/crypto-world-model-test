"""The rules of the research, which were sentences in documents before: what is locked, what is
frozen, and when an idea counts as better."""

from datetime import date, timedelta
from pathlib import Path

import pytest

from lab import bench, cli, tried
from lab.account import Rules
from lab.data import random_prices
from lab.lock import AGENTS, KEY, refuse
from lab.plug import available, load

END = date(2023, 12, 31)
LATER = END + timedelta(days=1)
# Chosen before the model was tested on real prices, or on the days until 2023. Another value after
# a look at the result is choosing by luck: make it a new model, so that both stay in the log.
FROZEN = {
    "trend": {"coin": "BTC", "days": 50, "share": 1.0},
    "gru": {
        "older": "KRAKEN", "members": 10, "hidden": 16, "dropout": 0.3, "epochs": 60,
        "learning_rate": 0.003, "decay": 0.001, "lesson_cost": 0.003, "lesson_room": 3,
        "learn_coins": 20, "coins": 20, "known_days": 180, "room": 5, "calm": 0.5, "band": 0.35,
        "gate": "50 100 200", "trend": 0.5, "trend_days": 50, "trend_calm": 0.0,
    },
}  # fmt: skip


@pytest.mark.parametrize("name", FROZEN)
def test_a_frozen_model_keeps_its_settings(name: str) -> None:
    settings = load(name)[1]
    assert {k: settings[k] for k in FROZEN[name]} == FROZEN[name]


@pytest.mark.parametrize("agent", AGENTS)
def test_an_agent_cannot_test_on_the_locked_days(tmp_path: Path, agent: str) -> None:
    env = {agent: "1"}
    refuse(tmp_path, END, END, env)
    refuse(tmp_path, END, LATER, {})  # the owner may
    refuse(tmp_path, None, LATER, env)
    with pytest.raises(ValueError, match=f"--to {END}"):
        refuse(tmp_path, END, LATER, env)
    key = tmp_path / KEY
    key.parent.mkdir()
    key.write_text(" \n")  # empty, so without the words of the owner
    with pytest.raises(ValueError, match="locked"):
        refuse(tmp_path, END, LATER, env)
    key.write_text("2027-02-01: open them for the last test")
    refuse(tmp_path, END, LATER, env)


def test_a_refused_test_is_not_counted_and_an_earlier_period_runs(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    prices, rules = random_prices(3, days=400), Rules(train_days=300)
    market = bench.Market(
        rules, ["hold"], "nowhere", random_prices, lambda: "files", lambda: prices
    )
    end = prices.day(-10)
    (tmp_path / "lab.toml").write_text("")
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    monkeypatch.setattr(bench, "config", lambda: {"earlier_attempts": 0, "locked_after": end})
    monkeypatch.setattr(bench, "market", lambda *_: market)
    monkeypatch.setenv(AGENTS[0], "1")
    run = ["run", "trend", "--at-once=1", "--real"]
    assert cli.main(run) == 1 and "locked for agents" in capsys.readouterr().err
    assert not (tmp_path / "attempts.jsonl").exists()
    assert cli.main([*run, f"--to={end}"]) == 0
    for agent in AGENTS:
        monkeypatch.delenv(agent, raising=False)
    assert cli.main(run) == 0  # the owner


def test_the_real_settings_lock_the_newest_years() -> None:
    assert bench.config()["locked_after"] == END


def test_an_idea_helps_only_if_its_worst_start_beats_the_best_without_it() -> None:
    base = [[1.0, 1.1], [2.0, 2.1]]
    assert tried.Idea("", [[1.2, 1.3], [2.2, 2.3]]).helps(base)
    assert not tried.Idea("", [[1.1, 1.3], [2.2, 2.3]]).helps(base)
    assert not tried.Idea("", [[1.2, 1.3], [2.0, 2.9]]).helps(base)


def test_what_was_tried_is_whole_and_can_be_found() -> None:
    path = bench.ROOT / "tried.toml"
    groups, studies = tried.read(path)
    for group in groups:
        assert group.base in available()
        for idea in group.ideas:
            assert len(idea.scores) == len(group.periods) == len(group.base_scores), idea.name
    helped = [i.name for b in groups for i in b.ideas if i.helps(b.base_scores)]
    assert len(helped) == 1 and "trend_calm" in helped[0]
    assert "1.52, 1.48" in tried.shown(path, ["60", "COINS"])
    assert "1.52, 1.48" not in tried.shown(path, ["lstm"])
    assert len(studies) > 3 and "fewer" in tried.shown(path, ["nothing-like-this"])
