"""Backtest liquidation must use available yesterday shares, including odd lots.

The real standalone strategies are imported with a fake SDK. No account query,
network request or real order is sent by these tests.
"""
from __future__ import annotations

from datetime import datetime
import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys

import pytest


PROJECT = Path(__file__).resolve().parents[1]
SYMBOL = "SZSE.000951"
DAY = "2021-09-29"


@pytest.fixture(params=["goldminer", "style_neutral"])
def strategy(request, monkeypatch):
    package = ModuleType("gm")
    package.__path__ = []
    api = ModuleType("gm.api")
    package.api = api
    for name, value in {
        "OrderSide_Buy": 1, "OrderSide_Sell": 2,
        "OrderType_Market": 1, "OrderType_Limit": 2,
        "PositionEffect_Open": 1, "PositionEffect_Close": 2,
    }.items():
        setattr(api, name, value)
    api.orders = []
    api.order_result = [{"status": 1}]

    def order_volume(**kwargs):
        api.orders.append(dict(kwargs))
        return api.order_result

    api.order_volume = order_volume
    monkeypatch.setitem(sys.modules, "gm", package)
    monkeypatch.setitem(sys.modules, "gm.api", api)
    path = PROJECT / "backtests" / request.param / "main.py"
    spec = importlib.util.spec_from_file_location(f"sell_test_{request.param}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return SimpleNamespace(module=module, api=api, name=request.param)


def position(volume=7560, **overrides):
    result = {"symbol": SYMBOL, "side": 1, "volume": volume,
              "available": volume, "available_today": 0,
              "volume_today": 0, "order_frozen": 0, "order_frozen_today": 0,
              # This protobuf default is not the backtest sellable quantity.
              "available_now": 0}
    result.update(overrides)
    return result


def context(rows, *, day=DAY, flag=0):
    account = SimpleNamespace(cash={"available": 10000.0, "balance": 20000.0})
    account.rows = rows
    account.positions = lambda: account.rows
    cycle = {"period": 1, "exit": day, "exit_order": day}
    ctx = SimpleNamespace(now=datetime.fromisoformat(day + " 14:55:00"),
                          account=lambda: account,
                          exit_days={day: cycle}, exit_flags={day: {}})
    if flag is not None:
        ctx.exit_flags[day] = {row["symbol"]: flag for row in rows}
    return ctx, account


@pytest.mark.parametrize("fields, expected", [
    ({"volume": 7560, "available": 7560, "available_today": 2160}, 5400),
    ({"volume": 7560, "available": 7560, "available_today": 0, "available_now": 0}, 7560),
    ({"volume": 56, "available": 56, "available_today": 0}, 56),
    ({"volume": 1000, "available": 700, "available_today": 100,
      "volume_today": 200, "order_frozen": 300, "order_frozen_today": 100}, 600),
    ({"volume": 1000, "volume_today": 200,
      "order_frozen": 300, "order_frozen_today": 100}, 600),
    ({"volume": 1000, "available": 800, "available_today": 0,
      "volume_today": 0, "order_frozen": 300, "order_frozen_today": 0}, 700),
    ({"volume": 1000, "available": 2000, "available_today": 0}, 1000),
    ({"volume": 1000, "available": 1000, "available_today": 1000}, 0),
    ({"volume": 1000, "available": 0, "available_today": 0}, 0),
    ({"volume": 1000, "available_now": 1000}, 0),
    ({"volume": 1000, "volume_today": 0, "order_frozen": 0}, 0),
    ({"volume": 1000, "available": 100, "available_today": 200}, 0),
    ({"volume": 0, "available": 100, "available_today": 0}, 0),
    ({"volume": float("nan"), "available": 100, "available_today": 0}, 0),
    ({"volume": 1000, "available": float("inf"), "available_today": 0}, 0),
])
def test_sellable_quantity_obeys_t_plus_one_and_freezes(strategy, fields, expected):
    assert strategy.module.stock_sellable_volume(fields) == expected


def test_snapshot_keeps_total_cash_and_sellable_quantities_separate(strategy):
    row = position(available_today=2160, volume_today=2160)
    ctx, _ = context([row])
    state = strategy.module.snapshot(ctx)
    assert state["holdings"] == {SYMBOL: 7560}
    assert state["sellable_holdings"] == {SYMBOL: 5400}
    assert state["available"] == 10000.0  # Cash, not available stock shares.
    assert state["balance"] == 20000.0
    # A snapshot must not change if the SDK later mutates its cached position.
    row["volume"] = 2160
    assert state["position_quantities"][SYMBOL]["volume"] == 7560


def test_reported_case_sells_5400_and_does_not_duplicate_same_day(strategy, capsys):
    row = position(available_today=2160, volume_today=2160)
    ctx, account = context([row])
    strategy.module.submit_close_sells(ctx)
    strategy.module.submit_close_sells(ctx)
    assert strategy.api.orders == [{"symbol": SYMBOL, "volume": 5400,
                                    "side": strategy.api.OrderSide_Sell,
                                    "order_type": strategy.api.OrderType_Market,
                                    "position_effect": strategy.api.PositionEffect_Close,
                                    "price": 0}]
    # The script does not fabricate a cleared position; the SDK owns fills.
    assert account.rows[0]["volume"] == 7560
    output = capsys.readouterr().out
    assert "持仓7560，可卖5400，保留2160" in output
    assert "收盘卖出委托1只" in output
    assert "收盘清仓1只" not in output


@pytest.mark.parametrize("quantity", [7560, 56])
def test_entire_available_odd_lot_is_not_rounded_to_100(strategy, quantity):
    ctx, _ = context([position(quantity)])
    strategy.module.submit_close_sells(ctx)
    assert len(strategy.api.orders) == 1
    assert strategy.api.orders[0]["volume"] == quantity


@pytest.mark.parametrize("flag", [1, 5 << 2, 6 << 2, None])
def test_suspended_down_limit_and_unknown_flags_remain_blocked(strategy, flag):
    ctx, _ = context([position()], flag=flag)
    strategy.module.submit_close_sells(ctx)
    assert strategy.api.orders == []


@pytest.mark.parametrize("row", [
    position(available_today=7560, volume_today=7560),
    {"symbol": SYMBOL, "volume": 7560},
])
def test_no_available_information_or_shares_never_sends_total_volume(strategy, row, capsys):
    ctx, _ = context([dict(row)])
    strategy.module.submit_close_sells(ctx)
    assert strategy.api.orders == []
    assert "无可卖数量1" in capsys.readouterr().out


def test_residual_can_be_submitted_on_next_scheduled_exit(strategy):
    ctx, account = context([position(available_today=2160, volume_today=2160)])
    strategy.module.submit_close_sells(ctx)
    # The engine filled 5400; the remaining 2160 later become fully sellable.
    account.rows = [position(2160)]
    later = "2021-10-13"
    ctx.now = datetime.fromisoformat(later + " 14:55:00")
    ctx.exit_days[later] = {"period": 2, "exit": later, "exit_order": later}
    ctx.exit_flags[later] = {SYMBOL: 0}
    strategy.module.submit_close_sells(ctx)
    assert [order["volume"] for order in strategy.api.orders] == [5400, 2160]


@pytest.mark.parametrize("status", [5, 8, 12])
def test_immediate_rejection_or_cancellation_is_not_counted_as_accepted(strategy, capsys, status):
    strategy.api.order_result = [{"status": status}]
    ctx, _ = context([position()])
    strategy.module.submit_close_sells(ctx)
    assert len(strategy.api.orders) == 1
    assert "收盘卖出委托0只" in capsys.readouterr().out


def test_empty_sdk_response_is_not_counted_as_accepted(strategy, capsys):
    strategy.api.order_result = []
    ctx, _ = context([position()])
    strategy.module.submit_close_sells(ctx)
    assert "收盘卖出委托0只" in capsys.readouterr().out


def test_non_exit_day_does_not_liquidate(strategy):
    ctx, _ = context([position()])
    ctx.now = datetime(2021, 9, 30, 14, 55)
    strategy.module.submit_close_sells(ctx)
    assert strategy.api.orders == []


@pytest.mark.parametrize("symbol, budget, expected", [
    ("SZSE.000951", 1050, 100),
    ("SHSE.600000", 2055, 200),
    ("SHSE.688001", 1999, 0),
    ("SHSE.688001", 2055, 205),
    ("SHSE.689001", 2055, 205),
    ("SZSE.000951", 99, 0),
])
def test_entry_lot_size_rules_are_preserved(strategy, symbol, budget, expected):
    assert strategy.module.share_quantity(symbol, budget, 10.0) == expected
