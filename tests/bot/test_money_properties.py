"""Random trades and orders. Money always adds up, and the risk limits always hold."""

from collections import Counter
from decimal import ROUND_FLOOR
from decimal import Decimal as D
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st
from msgspec.structs import replace

from bot.kernel.accounting import SpotAccount
from bot.kernel.risk_engine import StandardRiskEngine
from bot.kernel.tax_lots import TaxLotBook
from bot.types.base import decode
from bot.types.config import load_config
from bot.types.instruments import InstrumentSpec
from bot.types.interfaces import RiskInputs
from bot.types.market import DataOrigin, QuoteEvent
from bot.types.mode import ExecutionMode
from bot.types.orders import (
    Fill,
    Liquidity,
    OrderIntent,
    OrderOrigin,
    OrderType,
    Side,
    TimeInForce,
)
from bot.types.portfolio import AccountSnapshot
from bot.types.risk import KillSwitch

ROOT = Path(__file__).resolve().parents[2]
LIMITS = load_config([ROOT / "config/base.toml", ROOT / "none"]).risk
SPECS = [
    decode(line, InstrumentSpec)
    for line in (ROOT / "tests/fixtures/instruments.jsonl").read_text().splitlines()
][:2]
ORDER = "00000000-0000-4000-8000-000000000001"
SATOSHI, CENT = D("0.00000001"), D("0.01")
NOW = 10**18

Trade = tuple[int, bool, int, int, int]
TRADES = st.lists(
    st.tuples(
        st.integers(0, 1),  # the instrument
        st.booleans(),  # a purchase
        st.integers(1, 10**8),  # the size; for a sale, the part of the holding
        st.integers(1, 20_000_000),  # the price in cents
        st.integers(0, 10**10),  # the fee in 0.00000001 USD
    ),
    max_size=30,
)


@settings(derandomize=True, deadline=None, max_examples=300)
@given(TRADES)
def test_cash_ledger_and_lots_agree(trades: list[Trade]) -> None:
    account, book = SpotAccount(D(10_000), 0), TaxLotBook((), ())
    opening = account.opening_txn("a")
    assert opening is not None
    ledger: Counter[tuple[str, str]] = Counter()
    gains = D(0)
    closed: Counter[str] = Counter()
    prices: dict[str, D] = {}
    transactions = [opening]
    for number, (which, buying, size, cents, fee) in enumerate(trades, 1):
        spec = SPECS[which]
        name, held = spec.instrument_id, account.quantity(spec.instrument_id)
        quantity = SATOSHI * size
        if not buying:
            quantity = (held * size / 10**8).quantize(SATOSHI)
            if quantity == 0:
                continue
        prices[name] = CENT * cents
        fill = Fill(
            fill_id=f"f{number}",
            client_order_id=ORDER,
            instrument_id=name,
            side=Side.BUY if buying else Side.SELL,
            price=prices[name],
            quantity=quantity,
            liquidity=Liquidity.TAKER,
            fee_asset="USD",
            fee_amount=SATOSHI * fee,
            ts_event=number,
            ts_available=number,
        )
        transactions += account.apply_fill(fill, spec)
        _, closures = book.apply_fill(fill, "KRAKEN")
        assert sum(c.quantity for c in closures) == (0 if buying else quantity)
        for c in closures:
            gains += c.proceeds_usd - c.cost_usd
            closed[c.lot_id] += c.cost_usd  # type: ignore[assignment]
    for txn in transactions:
        sums: Counter[str] = Counter()
        for line in txn.lines:
            sums[line.asset] += line.amount  # type: ignore[assignment]
            ledger[line.account.value, line.asset] += line.amount  # type: ignore[assignment]
        assert not any(sums.values())
    snapshot = account.mark(prices, NOW)
    assert ledger["CASH", "USD"] == snapshot.cash_usd
    assert ledger["FEES", "USD"] == snapshot.fees_paid_usd
    invested = D(0)
    for spec in SPECS:
        lots = book.open_lots(spec.instrument_id)
        held = account.quantity(spec.instrument_id)
        assert (
            ledger["HOLDINGS", spec.base_asset] == held == sum(x.remaining_quantity for x in lots)
        )
        invested += sum((x.cost_usd - closed[x.lot_id] for x in lots), D(0))
    # Every dollar is still cash, or in an open lot, or was gained or lost by a sale.
    assert snapshot.cash_usd == 10_000 + gains - invested
    profit = -snapshot.fees_paid_usd
    for p in snapshot.positions:
        profit += p.realized_pnl_usd
        if p.average_entry_price is not None:
            profit += p.quantity * (prices[p.instrument_id] - p.average_entry_price)
    assert abs(snapshot.equity_usd - 10_000 - profit) < SATOSHI


SPEC = SPECS[0]
ENGINE = StandardRiskEngine(LIMITS)
QUOTE = QuoteEvent(
    instrument_id=SPEC.instrument_id,
    ts_event=NOW,
    ts_available=NOW,
    origin=DataOrigin.FIXTURE,
    bid_price=D("99999.5"),
    bid_quantity=D(5),
    ask_price=D("100000.5"),
    ask_quantity=D(5),
)
MID = D(100_000)
BUY = OrderIntent(
    client_order_id=ORDER,
    mode=ExecutionMode.PAPER_SIM,
    strategy_id="test",
    instrument_id=SPEC.instrument_id,
    side=Side.BUY,
    order_type=OrderType.MARKET,
    quantity=D(1),
    limit_price=None,
    time_in_force=TimeInForce.IOC,
    ts_expire=None,
    reduce_only=False,
    origin=OrderOrigin.STRATEGY,
    ts_decision=NOW,
    decision_price=MID,
)


def test_no_approved_order_passes_a_limit() -> None:
    approved: Counter[Side] = Counter()
    refused: Counter[Side] = Counter()
    size = st.integers(0, 4_000_000).map(lambda n: SATOSHI * n)  # up to 4,000 USD of bitcoin
    waiting = st.integers(0, 1_500_000).map(lambda n: SATOSHI * n)
    order_size = st.integers(10_000, 3_000_000).map(lambda n: SATOSHI * n)
    dollars = st.integers(0, 10_000).map(D)
    aims = ("any", "cash", "weight", "gross", "holding", "holding")

    @settings(derandomize=True, deadline=None, max_examples=2000)
    @given(
        cash=dollars,
        other=dollars,
        held=size,
        waiting_buys=st.just(D(0)) | waiting,
        waiting_sells=st.just(D(0)) | waiting,
        quantity=order_size,
        aim=st.sampled_from(aims),  # most orders end within 3 satoshis of a limit
        extra=st.integers(-3, 3),
        cash_counts_waiting=st.booleans(),
        limit=st.none() | st.integers(970_000, 1_030_000).map(lambda n: D(n) / 10),
        side=st.sampled_from(Side),
        reduce_only=st.sampled_from((False, False, False, True)),
    )
    def check(
        cash: D,
        other: D,
        held: D,
        waiting_buys: D,
        waiting_sells: D,
        quantity: D,
        aim: str,
        extra: int,
        cash_counts_waiting: bool,
        limit: D | None,
        side: Side,
        reduce_only: bool,
    ) -> None:
        exposure = other + held * MID
        equity = cash + exposure
        pending = waiting_buys * MID
        # The exposure limit must hold also when the cash check does not see waiting orders.
        spendable = cash
        if cash_counts_waiting:
            spendable = max(cash - pending * D("1.008"), D(0))
        price = limit or QUOTE.ask_price
        room = {
            "cash": spendable / (price * D("1.008")),
            "weight": equity / 2 / price - held - waiting_buys,
            "gross": (equity - exposure - pending) / price,
            "holding": held - waiting_sells,
        }
        if aim != "any":
            side = Side.SELL if aim == "holding" else Side.BUY
            quantity = room[aim].quantize(SATOSHI, ROUND_FLOOR) + SATOSHI * extra
        if quantity <= 0:
            return
        account = AccountSnapshot(
            ts=NOW,
            cash_usd=cash,
            equity_usd=equity,
            gross_exposure_usd=exposure,
            day_start_equity_usd=equity,
            peak_equity_usd=equity,
            fees_paid_usd=D(0),
            funding_paid_usd=D(0),
            positions=(),
        )
        intent = replace(BUY, side=side, quantity=quantity, reduce_only=reduce_only)
        if limit is not None:
            intent = replace(
                intent,
                order_type=OrderType.LIMIT,
                limit_price=limit,
                time_in_force=TimeInForce.GTC,
            )
        inputs = RiskInputs(
            now_ns=NOW,
            account=account,
            instrument=SPEC,
            market_open=True,
            quote=QUOTE,
            last_bar_available_ns=NOW,
            position_quantity=held,
            pending_buy_quantity=waiting_buys,
            pending_sell_quantity=waiting_sells,
            pending_gross_notional_usd=pending,
            spendable_cash_usd=spendable,
            open_order_count=0,
            orders_last_minute=0,
            instrument_has_unknown_order=False,
            any_unknown_order=False,
            order_id_already_used=False,
            clock_drift_ns=0,
            kill_switch=KillSwitch(),
        )
        if not ENGINE.evaluate(intent, inputs).approved:
            refused[side] += 1
            return
        approved[side] += 1
        if side is Side.SELL:
            assert quantity + waiting_sells <= held  # never short
            return
        assert not reduce_only  # a purchase cannot reduce a spot position
        # The worst case: every waiting purchase fills too, and no waiting sale does.
        value = quantity * price
        assert value <= 2_500
        assert exposure + pending + value <= equity
        assert (held + waiting_buys + quantity) * price <= equity / 2
        assert value * D("1.008") <= spendable

    check()
    assert min(approved[s] for s in Side) > 20 and min(refused[s] for s in Side) > 20
