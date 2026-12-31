from decimal import Decimal

import pytest
from msgspec.structs import replace

from bot.kernel.costs import TradeCost
from bot.performance import day_start_ns, performance
from bot.types.base import NS_PER_HOUR
from bot.types.orders import Side

EQUITY = (10_000, 10_100, 9_999, 10_200, 10_098)
DAYS = [(f"2027-01-0{n}", Decimal(value)) for n, value in enumerate(EQUITY, 1)]


def points(days: list[tuple[str, Decimal]]) -> list[tuple[int, Decimal]]:
    return [(day_start_ns(day), equity) for day, equity in days]


def test_worked_example() -> None:
    report = performance(DAYS, points(DAYS), (), None)
    assert (report.first_day, report.last_day, report.days) == ("2027-01-01", "2027-01-04", 4)
    assert report.total_return == Decimal("0.0098")
    assert report.max_drawdown == Decimal("0.01")
    assert report.sharpe is report.annual_return is report.annual_volatility is None
    assert "less than one year of data" in report.warnings
    with pytest.raises(ValueError, match="no equity"):
        performance(DAYS[:2] + DAYS[3:], (), (), None)

    # The same four returns nine times: 36 returns, so the ratios appear.
    long, value = [("2027-01-01", Decimal(1))], Decimal(1)
    for n in range(36):
        value *= DAYS[n % 4 + 1][1] / DAYS[n % 4][1]
        long.append((f"2027-0{1 + (n + 1) // 31}-{(n + 1) % 31 + 1:02}", value))
    report = performance(long, points(long), (), None)
    # The same mean; the sample deviation divides by 35 instead of 36 * 3 / 4.
    assert report.sharpe == pytest.approx(3.208151962 * (35 / 27) ** 0.5)
    assert report.annual_volatility == pytest.approx(0.015039704802 * (365 * 27 / 35) ** 0.5)


def test_costs_of_the_period() -> None:
    cost = TradeCost(
        instrument_id="BTC-USD.SPOT.KRAKEN",
        side=Side.BUY,
        ts_decision=day_start_ns("2027-01-02") + NS_PER_HOUR,
        quantity=Decimal(1),
        decision_notional_usd=Decimal(1000),
        slippage_usd=Decimal(1),
        fees_usd=Decimal(8),
        total_usd=Decimal(9),
        total_bps=Decimal(90),
        maker_share=Decimal(0),
        unfilled_quantity=Decimal(0),
    )
    late = replace(cost, ts_decision=day_start_ns("2027-01-05"))  # the unfinished day
    report = performance(DAYS, points(DAYS), (cost, late), Decimal(82))
    assert report.trade_count == 1
    assert report.fees_usd + report.slippage_usd == 9
    assert report.average_cost_bps == 90
    assert report.exposure_share == 0.5
    assert report.turnover_per_year is report.cost_ratio is None
