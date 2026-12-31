import asyncio
import sqlite3
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from msgspec.structs import replace

from bot.storage.recovery import RecoveryRefused, reconcile
from bot.types.base import NS_PER_DAY, NS_PER_SECOND
from bot.types.kernel import CommandInput, IncidentKind, MarketInput
from bot.types.market import AnyMarketEvent, QuoteEvent
from bot.types.orders import ExecutionReport, OrderEventKind, OrderState
from bot.types.risk import KillCommand, KillState

T0 = 1_798_761_600 * NS_PER_SECOND
END = 480


class Stop(BaseException):
    pass


async def play(shell: Any, adapter: Any, clock: Any, events: list[AnyMarketEvent]) -> None:
    while clock.now_ns() < T0 + END * NS_PER_SECOND:
        clock.advance_to(clock.now_ns() + NS_PER_SECOND)
        while events and events[0].ts_available <= clock.now_ns():
            await shell.on_event(events.pop(0))
        for report in adapter._venue.due_reports(clock.now_ns()):
            await shell.on_report(report)
        await shell.on_timer()


def test_lost_fill_is_applied_once(
    tmp_path: Path, build: Any, events: list[AnyMarketEvent]
) -> None:
    shell, _, adapter, clock, _ = build(tmp_path)

    async def until_fill() -> None:
        real = shell.on_report

        async def lose(report: Any) -> None:
            if report.fill is not None:
                raise Stop
            await real(report)

        shell.on_report = lose
        await play(shell, adapter, clock, events)

    with pytest.raises(Stop):
        asyncio.run(until_fill())
    shell._journal.close()
    venue = adapter._venue
    for number in (1, 2):
        shell, store, _, _, _ = build(tmp_path, clock.now_ns() + number * NS_PER_SECOND, venue)
        asyncio.run(shell.settle_orders())
        assert store.fills()
        assert {f.fill_id: f for f in store.fills()} == {f.fill_id: f for f in venue.fills()}
        held = sum((f.side.sign * f.quantity for f in venue.fills()), Decimal(0))
        assert shell.kernel.snapshot().positions[0].quantity == held
        shell._journal.close()


def test_kill_state_survives_and_unanswered_order_stays_unknown(
    tmp_path: Path, build: Any, events: list[AnyMarketEvent]
) -> None:
    shell, _, adapter, clock, _ = build(tmp_path)

    async def halt() -> None:
        real = adapter.submit

        async def stop(intent: Any) -> None:
            await real(intent)
            raise Stop

        adapter.submit = stop
        with pytest.raises(Stop):
            await play(shell, adapter, clock, events)
        await shell._give(
            CommandInput(
                seq=shell._next_seq(),
                ts=clock.now_ns(),
                command_id="00000000-0000-0000-0000-000000000001",
                command=KillCommand.CANCEL_ALL,
                operator="test",
                reason="test",
            )
        )

    asyncio.run(halt())
    shell._journal.sync()
    shell, _, adapter, clock, _ = build(tmp_path, clock.now_ns() + NS_PER_SECOND)
    assert shell.kernel.kill_switch.state is KillState.PAUSED
    assert shell.kernel.open_orders()[0].state is OrderState.CANCEL_PENDING

    async def fail(client_order_id: str) -> Any:
        raise OSError("no answer")

    adapter.lookup = fail

    async def settle() -> None:
        await shell._settle(
            await reconcile(shell.kernel, adapter, clock.now_ns(), 0, retry_seconds=())
        )

    asyncio.run(settle())
    assert shell.kernel.open_orders()[0].state is OrderState.UNKNOWN
    with sqlite3.connect(tmp_path / "core.sqlite") as db:
        kinds = [r[0] for r in db.execute("SELECT kind FROM incidents")]
    assert IncidentKind.ORDER_UNKNOWN.value in kinds
    del adapter.lookup
    asyncio.run(shell.on_timer())  # the next try gets an answer
    assert shell.kernel.open_orders() == ()
    assert shell.kernel.kill_switch.state is KillState.PAUSED


@pytest.mark.parametrize("why", ["daily loss", "operator", "both", "halted"])
def test_restart_over_midnight_releases_only_a_daily_loss(
    tmp_path: Path, build: Any, events: list[AnyMarketEvent], why: str
) -> None:
    shell, store, adapter, clock, _ = build(tmp_path)

    async def stop_trading() -> None:
        await play(shell, adapter, clock, events)
        now = clock.now_ns()
        account = shell.kernel.snapshot()
        if why in ("operator", "both"):
            await shell._give(
                CommandInput(
                    seq=shell._next_seq(),
                    ts=now,
                    command_id="00000000-0000-0000-0000-000000000001",
                    command=KillCommand.PAUSE_SIGNALS,
                    operator="test",
                    reason="test",
                )
            )
        if why in ("daily loss", "both"):  # a price drop that costs 5% of the account
            left = 1 - Decimal("0.05") * account.equity_usd / account.gross_exposure_usd
            quote = next(e for e in reversed(load_quotes) if isinstance(e, QuoteEvent))
            quote = replace(
                quote,
                ts_event=now,
                ts_available=now,
                bid_price=(quote.bid_price * left).quantize(Decimal("0.1")),
                ask_price=(quote.ask_price * left).quantize(Decimal("0.1")),
            )
            await shell._give(MarketInput(seq=shell._next_seq(), ts=now, event=quote))
        if why == "halted":
            await shell.on_report(
                ExecutionReport(
                    report_id="r",
                    client_order_id="00000000-0000-0000-0000-000000000009",
                    kind=OrderEventKind.ACK,
                    venue_order_id="v",
                    fill=None,
                    reason="",
                    ts_event=now,
                    ts_available=now,
                )
            )
        await shell.on_timer()

    load_quotes = list(events)
    asyncio.run(stop_trading())
    before = KillState.HALTED if why == "halted" else KillState.PAUSED
    assert shell.kernel.kill_switch.state is before
    assert shell.kernel.kill_switch.paused_by_daily_loss is (why in ("daily loss", "both"))
    shell._journal.sync()
    shell._journal.close()
    after = KillState.RUNNING if why == "daily loss" else before
    for number in (0, 1):  # the second restart on the same day adds no second anchor
        shell, store, _, _, _ = build(tmp_path, T0 + NS_PER_DAY + number * 60 * NS_PER_SECOND)
        # The restart itself changes nothing. Only the new day does.
        assert shell.kernel.kill_switch.state is (before if number == 0 else after)
        asyncio.run(shell.on_timer())
        if number == 0:  # a daily loss is not released on yesterday's prices
            assert shell.kernel.kill_switch.state is before
            now = shell.kernel.now_ns
            quote = next(e for e in reversed(load_quotes) if isinstance(e, QuoteEvent))
            quote = replace(quote, ts_event=now, ts_available=now)
            asyncio.run(shell._give(MarketInput(seq=shell._next_seq(), ts=now, event=quote)))
            asyncio.run(shell.on_timer())
        assert shell.kernel.kill_switch.state is after
        assert [day for day, _ in store.day_anchors()] == ["2027-01-01", "2027-01-02"]
        shell._journal.sync()
        shell._journal.close()


@pytest.mark.parametrize("change", ["price", "missing input", "clean"])
def test_damaged_tables_refuse_to_start(
    tmp_path: Path, build: Any, events: list[AnyMarketEvent], change: str
) -> None:
    shell, store, adapter, clock, _ = build(tmp_path)
    asyncio.run(play(shell, adapter, clock, events))
    shell._journal.sync()
    assert store.fills()
    with sqlite3.connect(tmp_path / "core.sqlite") as db:
        if change == "price":
            db.execute("DROP TRIGGER fills_no_update")
            db.execute("UPDATE fills SET price = '1' WHERE rowid = 1")
        elif change == "missing input":
            db.execute("DELETE FROM kernel_checkpoint")
            db.execute("DROP TRIGGER kernel_inputs_no_delete")
            db.execute("DELETE FROM kernel_inputs WHERE seq = (SELECT min(seq) FROM kernel_inputs)")
    if change == "clean":
        again = build(tmp_path, clock.now_ns() + NS_PER_SECOND)[0]
        assert again.kernel.state_sha256() == shell.kernel.state_sha256()
        return
    with pytest.raises(RecoveryRefused):
        build(tmp_path, clock.now_ns() + NS_PER_SECOND)
