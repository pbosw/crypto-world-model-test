from collections.abc import Sequence
from decimal import Decimal as D
from pathlib import Path
from typing import Any

import pytest
from msgspec.structs import replace

from bot.kernel.costs import trade_costs
from bot.kernel.perp_accounting import FUNDING_DELAY_NS, PerpAccount
from bot.storage.recovery import compare_tables
from bot.types.base import NS_PER_HOUR, decode
from bot.types.instruments import InstrumentSpec
from bot.types.market import AnyMarketEvent, FundingEvent
from bot.types.orders import Fill, Liquidity, OrderOrigin, Side
from bot.types.portfolio import LedgerAccount, LedgerTxn
from bot.types.risk import KillCommand, KillState

FIXTURES = Path(__file__).resolve().parents[2] / "tests/fixtures"
SPEC = decode((FIXTURES / "instruments.jsonl").read_bytes().splitlines()[2], InstrumentSpec)
BTC = SPEC.instrument_id
EVENTS: list[AnyMarketEvent] = [
    decode(line, AnyMarketEvent)  # type: ignore[arg-type]
    for line in (FIXTURES / "funding.jsonl").read_bytes().splitlines()
]
RATES = [e for e in EVENTS if isinstance(e, FundingEvent)]
T0 = RATES[0].ts_event


def fill(n: int, side: Side, quantity: int, price: str, fee: str = "0", ts: int = T0 - 1) -> Fill:
    return Fill(
        fill_id=f"f{n}",
        client_order_id="00000000-0000-4000-8000-000000000001",
        instrument_id=BTC,
        side=side,
        price=D(price),
        quantity=D(quantity),
        liquidity=Liquidity.TAKER,
        fee_asset="USD",
        fee_amount=D(fee),
        ts_event=ts,
        ts_available=ts,
    )


def account() -> PerpAccount:
    found = PerpAccount(D(10_000), T0 - NS_PER_HOUR, [SPEC])
    found.settle_funding(T0 - 1)
    return found


def booked(txns: Sequence[LedgerTxn], name: LedgerAccount) -> D:
    return sum((x.amount for t in txns for x in t.lines if x.account is name), D(0))


@pytest.mark.parametrize(
    ("side", "expected"),
    [
        (Side.BUY, ["9989 9989", "9991.02 10091.02", "9991.02 9891.02", "9988.62 7988.62"]),
        (Side.SELL, ["9991 9991", "9988.98 9888.98", "9988.98 10088.98", "9991.38 11991.38"]),
    ],
)
def test_worked_examples(side: Side, expected: list[str]) -> None:
    book = account()
    txns = list(book.apply_fill(fill(1, side, 10, "100000", "10"), SPEC))
    seen = []
    for event in RATES:
        assert book.add_funding(event)
        txns += book.settle_funding(event.ts_event + FUNDING_DELAY_NS)
        assert not book.add_funding(event)  # a repeat
        txns += book.settle_funding(event.ts_event + FUNDING_DELAY_NS + 1)
        value = book.mark({BTC: event.mark_price}, event.ts_event)
        seen.append((value.cash_usd, value.equity_usd))
    assert seen == [tuple(map(D, row.split())) for row in expected]
    assert 10_000 + booked(txns, LedgerAccount.CASH) == book.cash_usd
    assert booked(txns, LedgerAccount.FUNDING) == value.funding_paid_usd
    assert book.maintenance_margin_usd({BTC: D(80_000)}) == 800


def test_crossing_zero_and_thirds_keep_every_cent() -> None:
    book = account()
    txns: list[LedgerTxn] = []
    for n, (side, quantity, price) in enumerate(
        [
            (Side.BUY, 1, "100000"),
            (Side.BUY, 2, "100001"),
            (Side.SELL, 1, "100007"),
            (Side.SELL, 5, "99000"),  # closes 2 and opens a short of 3
            (Side.BUY, 1, "98000"),
        ]
    ):
        txns += book.apply_fill(fill(n, side, quantity, price, "0.1"), SPEC)
    value = book.mark({BTC: D(98_000)}, T0)
    (position,) = value.positions
    assert (position.quantity, position.average_entry_price) == (D(-2), D(99_000))
    # Cash flows of all trades plus the value of what is held.
    flows = D("0.01") * (-100_000 - 200_002 + 100_007 + 495_000 - 98_000 - 2 * 98_000)
    assert value.equity_usd == 10_000 + flows - D("0.5")
    assert booked(txns, LedgerAccount.PERP_PNL) == -position.realized_pnl_usd
    assert 10_000 + booked(txns, LedgerAccount.CASH) == value.cash_usd


def test_late_fill_books_the_funding_it_missed_once() -> None:
    book = account()
    for event in RATES[:2]:
        book.add_funding(event)
        assert book.settle_funding(event.ts_event + FUNDING_DELAY_NS) == ()  # nothing was held
    late = book.apply_fill(fill(1, Side.BUY, 10, "100000", ts=T0), SPEC)
    assert booked(late, LedgerAccount.FUNDING) == D("1") - D("2.02")
    after = book.apply_fill(fill(2, Side.SELL, 10, "100000", ts=T0 + 1), SPEC)
    assert booked(after, LedgerAccount.FUNDING) == D("2.02")  # it was short of the second hour
    assert len({t.reference_id for t in (*late, *after) if t.kind == "FUNDING"}) == 3
    # The position counts at the hour itself, not when the rate arrives.
    book.apply_fill(fill(3, Side.BUY, 4, "99000", ts=RATES[2].ts_event + 1), SPEC)
    book.add_funding(replace(RATES[2], rate=D(1)))
    assert book.settle_funding(RATES[2].ts_event + FUNDING_DELAY_NS) == ()


def test_missing_rate_blocks_new_exposure_until_it_arrives(perps: Any) -> None:
    run = perps()
    run.weights[BTC] = D("0.25")
    run.step(3500)
    assert run.held() == 2
    run.rate = None
    run.step(420)
    hour = run.now // NS_PER_HOUR * NS_PER_HOUR
    assert sum("no funding rate" in i for i in run.incidents) == 1
    run.weights[BTC] = D("0.55")
    run.step(120)
    assert run.held() == 2
    assert "STALE_BAR" in run.incidents[-1]
    run.restart()
    run.market(run.funding(D("0.001"), hour))
    run.step(200)
    assert run.held() == 5
    assert booked(run.txns, LedgerAccount.FUNDING) == 2  # two contracts, not five
    # Closing always works. Only the operator can accept an hour that never comes.
    run.step(3600)
    run.weights[BTC] = D(0)
    run.step(200)
    assert run.held() == 0
    run.weights[BTC] = D("0.25")
    run.step(120)
    assert run.held() == 0
    run.command(KillCommand.PAUSE_SIGNALS)
    run.command(KillCommand.RESUME)
    run.step(200)
    assert run.held() == 2


def test_price_gap_flattens_halts_and_can_leave_negative_equity(perps: Any) -> None:
    hashes = set()
    for restart in (False, True):
        run = perps()
        run.weights[BTC] = D("0.95")
        run.step(400)
        assert run.held() == 9
        run.intents.clear()
        # Fees and an earlier loss leave less equity than the position can lose.
        run.kernel._account._cash -= 2_000
        run.prices[BTC] = D(1_000)
        run.step()
        if restart:
            run.restart()
        run.step(30)
        assert any("below the margin" in i for i in run.incidents)
        assert run.kernel.kill_switch.state is KillState.HALTED
        assert [i.origin for i in run.intents] == [OrderOrigin.FLATTEN]
        assert (run.held(), run.kernel.snapshot().equity_usd < 0) == (0, True)
        fees = [x.amount for x in run.txns[-1].lines if x.account is LedgerAccount.FEES]
        assert fees == [2 * 9 * D("0.01") * 999 * D("0.008")]  # the taker fee, twice
        hashes.add(run.kernel.state_sha256())
    assert len(hashes) == 1


def test_the_ledger_equals_the_account_and_costs_count_the_contract_size(
    perps: Any, tmp_path: Path
) -> None:
    run = perps()
    store = run.use_store(tmp_path / "core.sqlite")
    run.rate = D("0.0001")
    for weight in ("0.55", "-0.35", "0"):
        run.weights[BTC] = D(weight)
        run.step(1900)
        run.prices[BTC] += 150
    assert booked(run.txns, LedgerAccount.FUNDING) != 0
    assert compare_tables(run.kernel, store) == []
    assert store.lot_profit() == 0  # perps open no tax lots
    first = trade_costs(store.orders(), store.fills(), store.multipliers())[0]
    assert first.decision_notional_usd == 5 * D("0.01") * 100_000
    run.kernel._account._cash += 1
    run.kernel._perps._funding_paid += 1
    assert len(compare_tables(run.kernel, store)) == 2
    store.close()


def test_a_late_close_ends_the_wait_for_a_rate_that_is_not_due() -> None:
    book = account()
    book.apply_fill(fill(1, Side.BUY, 1, "100000"), SPEC)
    book.settle_funding(T0 + FUNDING_DELAY_NS)
    assert book.missing_funding == ((BTC, T0),)
    book.apply_fill(fill(2, Side.SELL, 1, "100000"), SPEC)  # it closed before the hour
    assert not book.missing_funding
