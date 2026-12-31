from decimal import Decimal
from pathlib import Path

import pytest
from msgspec.structs import replace

from bot.alerts import AlertState, check, sender
from bot.types.base import NS_PER_HOUR, NS_PER_MINUTE, encode
from bot.types.messages import StatusReply
from bot.types.mode import ExecutionMode
from bot.types.portfolio import AccountSnapshot
from bot.types.risk import KillState

T0 = 1_798_761_600 * 10**9


def reply(state: KillState, ts: int) -> StatusReply:
    money = Decimal("12345.67")
    account = AccountSnapshot(
        ts=ts, cash_usd=money, equity_usd=money, gross_exposure_usd=Decimal(0),
        day_start_equity_usd=money, peak_equity_usd=money, fees_paid_usd=Decimal(0),
        funding_paid_usd=Decimal(0), positions=(),
    )  # fmt: skip
    return StatusReply(
        request_id="00000000-0000-0000-0000-000000000001", accepted=True, detail="",
        kill_state=state, mode=ExecutionMode.PAPER_SIM, account=account, open_order_count=0,
        unknown_order_count=0, last_input_seq=1,
    )  # fmt: skip


def test_a_stop_and_a_halt_are_told_once_and_again_after_a_failure(tmp_path: Path) -> None:
    path, sent = tmp_path / "alert.json", list[str]()
    broken = False

    def send(text: str) -> None:
        if broken:
            raise ConnectionError
        sent.append(text.partition(": ")[2])

    def minute(n: int, state: KillState | None, age_ns: int = 0) -> None:
        now = T0 + n * NS_PER_MINUTE
        check(path, "paper", reply(state, now - age_ns) if state else None, now, send)

    minute(0, KillState.RUNNING)
    for n in range(1, 4):
        minute(n, None)
    assert sent == []  # a normal restart
    broken = True
    with pytest.raises(ConnectionError):
        minute(4, None)
    broken = False
    for n in range(5, 10):
        minute(n, None)
    assert sent == ["the core does not answer"]
    minute(10, KillState.HALTED)
    minute(11, KillState.HALTED)
    assert sent[1:] == ["trading is HALTED"]
    minute(10 + 6 * 60, KillState.HALTED)
    assert sent[2:] == ["trading is HALTED"]
    minute(400, KillState.RUNNING)
    minute(401, KillState.RUNNING)
    minute(402, KillState.RUNNING, 5 * NS_PER_MINUTE)
    assert sent[3:] == [
        "works again, trading is RUNNING",
        "the core answers, but it handles no input",
    ]
    assert not any("12" in text for text in sent)  # no amounts


def test_a_damaged_state_or_a_changed_clock_never_hides_a_problem(tmp_path: Path) -> None:
    path, sent = tmp_path / "alert.json", list[str]()
    path.write_text("{")
    check(path, "p", reply(KillState.HALTED, T0), T0, sent.append)
    ahead = AlertState(told="trading is HALTED", told_ns=T0 + NS_PER_HOUR)
    path.write_bytes(encode(ahead))
    check(path, "p", reply(KillState.HALTED, T0), T0, sent.append)
    assert len(sent) == 2


def test_only_https() -> None:
    with pytest.raises(ValueError, match="https") as error:
        sender("http://example.org/secret-name")
    assert "secret-name" not in str(error.value)


def test_trouble_is_told_only_when_it_lasts(tmp_path: Path) -> None:
    path, sent = tmp_path / "alert.json", list[str]()

    def minute(n: int, **fields: object) -> None:
        now = T0 + n * NS_PER_MINUTE
        found = replace(reply(KillState.RUNNING, now), **fields)
        check(path, "p", found, now, lambda text: sent.append(text.partition(": ")[2]))

    for n in range(5):
        minute(n, feeds_lost=True)
    minute(5)
    for n in range(6, 16):
        minute(n, feeds_lost=True)
    assert sent == []
    minute(16, feeds_lost=True)
    minute(17, unknown_order_count=1)
    minute(18, decision_is_late=True)
    minute(19, paused_by_daily_loss=True)
    assert sent == [
        "there are no current prices",
        "the state of an order is unknown",
        "the daily decision waits for absent prices",
        "trading is paused until 00:00 UTC by the daily loss",
    ]
