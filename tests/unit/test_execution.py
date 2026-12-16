import pandas as pd
import pytest

from meridian.config import CostsConfig
from meridian.execution import Account, Fill, Order, Rejection, execute

T = pd.Timestamp("2024-03-01 12:00", tz="UTC")
COSTS = CostsConfig(fee_rate=0.004, slippage_rate=0.0005)


def order(side, qty, asset="BTC"):
    return Order(asset, side, qty, decision_time=T, reason="test")


def test_buy_applies_slippage_and_fee_exactly():
    acct = Account(cash=10_000.0)
    f = execute(acct, order("buy", 0.1), 50_000.0, T + pd.Timedelta(minutes=1), COSTS)
    assert isinstance(f, Fill)
    assert f.price == pytest.approx(50_025.0)                 # +0.05%
    assert f.notional == pytest.approx(5_002.5)
    assert f.fee == pytest.approx(20.01)                      # 0.40% of notional
    assert f.cash_flow == pytest.approx(-5_022.51)
    assert acct.cash == pytest.approx(4_977.49)
    assert acct.positions == {"BTC": 0.1}
    assert acct.avg_cost["BTC"] == pytest.approx(50_225.1)   # cost incl. fee per unit
    assert f.time > f.decision_time


def test_round_trip_at_unchanged_price_costs_about_0_9_percent():
    acct = Account(cash=10_000.0)
    execute(acct, order("buy", 0.1), 50_000.0, T, COSTS)
    f = execute(acct, order("sell", 0.1), 50_000.0, T, COSTS)
    assert f.price == pytest.approx(49_975.0)
    assert f.cash_flow == pytest.approx(4_997.5 * 0.996)
    assert acct.positions == {} and acct.avg_cost == {}
    loss = 10_000.0 - acct.cash
    assert loss == pytest.approx(5_022.51 - 4_977.51)        # 45.00 on 5,000 = 0.90%
    assert acct.realized_pnl == pytest.approx(-loss)
    assert f.realized_pnl == pytest.approx(-loss)
    assert acct.fees_paid == pytest.approx(20.01 + 19.99)


def test_average_cost_and_partial_sell_pnl():
    free = CostsConfig(fee_rate=0.0, slippage_rate=0.0)
    acct = Account(cash=1_000.0)
    execute(acct, order("buy", 1.0), 100.0, T, free)
    execute(acct, order("buy", 1.0), 200.0, T, free)
    assert acct.avg_cost["BTC"] == pytest.approx(150.0)
    f = execute(acct, order("sell", 0.5), 180.0, T, free)
    assert f.realized_pnl == pytest.approx(15.0)
    assert acct.positions["BTC"] == pytest.approx(1.5)
    assert acct.avg_cost["BTC"] == pytest.approx(150.0)


def test_buy_is_reduced_to_available_cash_and_sell_to_holdings():
    acct = Account(cash=1_000.0)
    f = execute(acct, order("buy", 1.0), 50_000.0, T, COSTS)
    assert acct.cash == pytest.approx(0.0, abs=1e-9)
    assert f.quantity == pytest.approx(1_000.0 / (50_025.0 * 1.004))
    f = execute(acct, order("sell", 5.0), 50_000.0, T, COSTS)
    assert acct.positions == {}
    assert f.quantity == pytest.approx(1_000.0 / (50_025.0 * 1.004))


@pytest.mark.parametrize("side, price, cash, reason", [
    ("buy", float("nan"), 1_000.0, "no_price"),
    ("buy", 0.0, 1_000.0, "no_price"),
    ("buy", 100.0, 0.0, "insufficient_cash"),
    ("sell", 100.0, 1_000.0, "no_position"),
])
def test_rejections_leave_account_unchanged(side, price, cash, reason):
    acct = Account(cash=cash)
    r = execute(acct, order(side, 1.0), price, T, COSTS)
    assert isinstance(r, Rejection) and r.reason == reason
    assert acct.cash == cash and acct.positions == {}


def test_invalid_orders_raise():
    with pytest.raises(ValueError):
        execute(Account(cash=1.0), order("buy", 0.0), 1.0, T, COSTS)
    with pytest.raises(ValueError):
        execute(Account(cash=1.0), order("short", 1.0), 1.0, T, COSTS)


def test_valuation():
    acct = Account(cash=500.0, positions={"BTC": 0.01, "ETH": 1.0})
    prices = pd.Series({"BTC": 50_000.0, "ETH": 3_000.0, "SOL": 100.0})
    assert acct.equity(prices) == pytest.approx(4_000.0)
    assert acct.weights(prices).to_dict() == pytest.approx({"BTC": 0.125, "ETH": 0.75})
    with pytest.raises(ValueError, match="no price"):
        acct.equity(pd.Series({"BTC": 50_000.0}))
