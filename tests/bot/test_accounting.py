from decimal import Decimal
from pathlib import Path

import pytest

from bot.kernel.accounting import SpotAccount
from bot.types.base import decode
from bot.types.instruments import InstrumentSpec
from bot.types.orders import Fill, Liquidity, Side

FIXTURE = Path(__file__).resolve().parents[2] / "tests/fixtures/instruments.jsonl"
BTC = "BTC-USD.SPOT.KRAKEN"
SPEC = decode(FIXTURE.read_text().splitlines()[0], InstrumentSpec)


def fill(fill_id: str, side: Side, price: str, fee: str, quantity: str = "0.01") -> Fill:
    return Fill(
        fill_id=fill_id,
        client_order_id="00000000-0000-4000-8000-000000000001",
        instrument_id=BTC,
        side=side,
        price=Decimal(price),
        quantity=Decimal(quantity),
        liquidity=Liquidity.TAKER,
        fee_asset="USD",
        fee_amount=Decimal(fee),
        ts_event=1,
        ts_available=2,
    )


def test_worked_example() -> None:
    account = SpotAccount(Decimal(10000), 0)
    trade, fee = account.apply_fill(fill("a", Side.BUY, "100000", "8"), SPEC)
    assert [(x.account.value, x.asset, x.amount) for x in (*trade.lines, *fee.lines)] == [
        ("HOLDINGS", "BTC", Decimal("0.01")),
        ("TRADE_CLEARING", "BTC", Decimal("-0.01")),
        ("CASH", "USD", Decimal(-1000)),
        ("TRADE_CLEARING", "USD", Decimal(1000)),
        ("CASH", "USD", Decimal(-8)),
        ("FEES", "USD", Decimal(8)),
    ]
    snap = account.mark({BTC: Decimal(100000)}, 3)
    assert (snap.cash_usd, snap.equity_usd, snap.fees_paid_usd) == (
        Decimal(8992),
        Decimal(9992),
        Decimal(8),
    )
    assert snap.positions[0].realized_pnl_usd == 0

    account.apply_fill(fill("b", Side.SELL, "110000", "8.80"), SPEC)
    snap = account.mark({}, 4)
    assert snap.cash_usd == Decimal("10083.20")
    assert snap.positions[0].realized_pnl_usd == 100


def test_unsafe_input_raises() -> None:
    account = SpotAccount(Decimal(10000), 0)
    account.apply_fill(fill("a", Side.BUY, "100000", "8"), SPEC)
    with pytest.raises(ValueError, match="larger"):
        account.apply_fill(fill("b", Side.SELL, "100000", "0", "0.02"), SPEC)
    with pytest.raises(ValueError, match="no price"):
        account.mark({}, 3)


def test_a_look_at_the_account_does_not_move_its_peak() -> None:
    account = SpotAccount(Decimal(10000), 0)
    account.apply_fill(fill("a", Side.BUY, "100000", "0"), SPEC)
    look = account.mark({BTC: Decimal(200000)}, 3, record_peak=False)
    assert look.peak_equity_usd == 11000
    assert account.mark({BTC: Decimal(100000)}, 4).peak_equity_usd == 10000
    account.mark({BTC: Decimal(200000)}, 5)
    assert account.mark({BTC: Decimal(100000)}, 6).peak_equity_usd == 11000
