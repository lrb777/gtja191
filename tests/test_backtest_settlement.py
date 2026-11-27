"""Research settlement counterexamples; independent of live production panels."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import backtest_returns as settlement
from src.data import panel_utils


def make_panel(days=17, stocks=1):
    shape = (days, stocks)
    return {
        "panel_schema_version": np.array(2, dtype=np.int16),
        "quote_open": np.full(shape, 10.0),
        "quote_close": np.full(shape, 11.0),
        "quote_valid": np.ones(shape, dtype=bool),
        "ipo_eligible": np.ones(shape, dtype=bool),
    }


def window_oracle(panel, horizon):
    """Directly inspect each independent holding window, with no global carry."""
    opens, closes = panel["quote_open"], panel["quote_close"]
    valid, eligible = panel["quote_valid"], panel["ipo_eligible"]
    days, stocks = opens.shape
    result = np.full((days, stocks), np.nan)
    cash = np.zeros((days, stocks), dtype=bool)
    stale = np.zeros((days, stocks), dtype=bool)
    prices = np.full((days, stocks), np.nan)
    indices = np.full((days, stocks), -1, dtype=int)

    def observed(day, stock):
        return (valid[day, stock] and np.isfinite(opens[day, stock])
                and opens[day, stock] > 0 and np.isfinite(closes[day, stock])
                and closes[day, stock] > 0)

    for t in range(days - horizon):
        for stock in range(stocks):
            if not eligible[t, stock] or not observed(t, stock):
                continue
            if not observed(t + 1, stock):
                result[t, stock] = 0.0
                cash[t, stock] = True
                continue
            candidates = [day for day in range(t + 1, t + horizon + 1)
                          if observed(day, stock)]
            last_day = candidates[-1]
            with np.errstate(over="ignore", invalid="ignore"):
                period_return = closes[last_day, stock] / opens[t + 1, stock] - 1
            if not np.isfinite(period_return):
                continue
            result[t, stock] = period_return
            prices[t, stock] = closes[last_day, stock]
            indices[t, stock] = last_day
            stale[t, stock] = last_day < t + horizon
    return result, {"entry_unavailable": cash, "stale_exit": stale,
                    "settlement_price": prices, "last_quote_index": indices}


@pytest.mark.parametrize("horizon", [1, 5, 10])
def test_fully_observed_settlement_equals_unchanged_ic_labels(horizon):
    p = make_panel(31, 4)
    p["quote_open"] += np.arange(124).reshape(31, 4) / 100
    p["quote_close"] += np.arange(124).reshape(31, 4) / 80
    actual, details = settlement.build_settlement_returns(p, horizon)
    np.testing.assert_array_equal(actual, panel_utils.build_forward_returns(p, horizon))
    assert not details["entry_unavailable"].any()
    assert not details["stale_exit"].any()
    assert np.isnan(actual[-horizon:]).all()
    assert (details["last_quote_index"][-horizon:] == -1).all()


@pytest.mark.parametrize("horizon", [1, 5, 10])
def test_random_missing_windows_match_independent_oracle(horizon):
    rng = np.random.default_rng(190 + horizon)
    p = make_panel(73, 17)
    p["quote_open"] = rng.lognormal(2, .5, size=(73, 17))
    p["quote_close"] = rng.lognormal(2, .5, size=(73, 17))
    p["quote_valid"] = rng.random((73, 17)) > .28
    p["ipo_eligible"] = rng.random((73, 17)) > .08
    # Malformed positive-volume records must not become fresh valid quotes.
    for i, bad in enumerate([np.nan, np.inf, -np.inf, 0.0, -3.0]):
        p["quote_open"][3 + i, i] = bad
        p["quote_close"][20 + i, i + 4] = bad
    expected, expected_details = window_oracle(p, horizon)
    actual, details = settlement.build_settlement_returns(p, horizon)
    np.testing.assert_array_equal(actual, expected)
    for key in expected_details:
        np.testing.assert_array_equal(details[key], expected_details[key])


def test_suspension_uses_last_close_inside_period_and_never_future_quote():
    p = make_panel(12)
    p["quote_close"][:3, 0] = [10.0, 11.0, 12.0]
    p["quote_valid"][3:8, 0] = False
    p["quote_close"][3:8, 0] = 1000.0  # Invalid carried/corrupt prices are ignored.
    p["quote_open"][3:8, 0] = 1000.0
    p["quote_close"][8:, 0] = 6.0
    actual, details = settlement.build_settlement_returns(p, 5)
    assert actual[0, 0] == pytest.approx(.2)
    assert details["settlement_price"][0, 0] == 12.0
    assert details["last_quote_index"][0, 0] == 2
    assert details["stale_exit"][0, 0]
    p["quote_close"][6:, 0] = 99999.0
    changed, changed_details = settlement.build_settlement_returns(p, 5)
    assert changed[0, 0] == actual[0, 0]
    assert changed_details["last_quote_index"][0, 0] == 2


def test_entry_day_close_can_be_the_only_valuation_during_a_suspension():
    p = make_panel(7)
    p["quote_close"][0, 0] = 100.0  # Signal-day close must not be used.
    p["quote_close"][1, 0] = 12.0
    p["quote_valid"][2:, 0] = False
    actual, details = settlement.build_settlement_returns(p, 5)
    assert actual[0, 0] == pytest.approx(.2)
    assert details["last_quote_index"][0, 0] == 1
    assert details["settlement_price"][0, 0] == 12.0


def test_real_exit_close_takes_priority_after_resume_and_can_realize_loss():
    p = make_panel(7)
    p["quote_close"][1, 0] = 12.0
    p["quote_valid"][2:5, 0] = False
    p["quote_close"][5, 0] = 6.0
    actual, details = settlement.build_settlement_returns(p, 5)
    assert actual[0, 0] == pytest.approx(-.4)
    assert details["last_quote_index"][0, 0] == 5
    assert not details["stale_exit"][0, 0]


def test_missing_entry_stays_cash_even_if_prices_resume_before_period_end():
    p = make_panel(8)
    p["quote_valid"][1:3, 0] = False
    p["quote_close"][3:, 0] = 500.0
    actual, details = settlement.build_settlement_returns(p, 5)
    assert actual[0, 0] == 0.0
    assert details["entry_unavailable"][0, 0]
    assert not details["stale_exit"][0, 0]
    assert details["last_quote_index"][0, 0] == -1
    assert np.isnan(details["settlement_price"][0, 0])


@pytest.mark.parametrize("field", ["quote_open", "quote_close"])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, 0.0, -1.0])
def test_bad_entry_is_cash_and_never_uses_pre_entry_last_price(field, bad):
    p = make_panel(7)
    p["quote_close"][0, 0] = 99.0
    p[field][1, 0] = bad
    p["quote_valid"][2:, 0] = False
    actual, details = settlement.build_settlement_returns(p, 5)
    assert actual[0, 0] == 0.0
    assert details["entry_unavailable"][0, 0]
    assert np.isnan(details["settlement_price"][0, 0])


def test_suspended_stock_is_excluded_next_cycle_until_same_price_quote_resumes():
    p = make_panel(17)
    p["quote_close"][:, 0] = 12.0
    p["quote_valid"][2:10, 0] = False
    p["quote_open"][10:, 0] = 12.0
    p["quote_close"][15, 0] = 13.0
    actual, details = settlement.build_settlement_returns(p, 5)
    assert actual[0, 0] == pytest.approx(.2)
    assert details["stale_exit"][0, 0]
    assert np.isnan(actual[5, 0])
    assert not panel_utils.signal_eligibility(p)[5, 0]
    # A new valid observation is enough; its numeric price may be unchanged.
    assert p["quote_close"][10, 0] == p["quote_close"][1, 0]
    assert panel_utils.signal_eligibility(p)[10, 0]
    assert actual[10, 0] == pytest.approx(13 / 12 - 1)
    assert not details["stale_exit"][10, 0]


def test_ipo_and_invalid_signal_rows_are_not_converted_to_cash():
    p = make_panel(12, 3)
    p["ipo_eligible"][0, 0] = False
    p["quote_valid"][0, 1] = False
    p["quote_close"][0, 2] = np.nan
    p["quote_valid"][1] = False
    actual, details = settlement.build_settlement_returns(p, 5)
    assert np.isnan(actual[0]).all()
    assert not details["entry_unavailable"][0].any()
    assert (details["last_quote_index"][0] == -1).all()


def test_factor_filled_prices_are_ignored_and_input_arrays_unchanged():
    p = make_panel(17, 2)
    p["quote_valid"][3:12, 0] = False
    p["open"] = np.full((17, 2), 1000.0)
    p["close"] = np.full((17, 2), 2000.0)
    snapshot = {key: value.copy() for key, value in p.items()}
    before_ic = panel_utils.build_forward_returns(p, 5)
    actual, details = settlement.build_settlement_returns(p, 5)
    after_ic = panel_utils.build_forward_returns(p, 5)
    for key, value in p.items():
        np.testing.assert_array_equal(value, snapshot[key])
    np.testing.assert_array_equal(before_ic, after_ic)
    assert np.isnan(before_ic[0, 0]) and actual[0, 0] == pytest.approx(.1)
    assert details["last_quote_index"][0, 0] == 2
    actual[0, 0] = 123.0
    details["settlement_price"][0, 0] = 999.0
    np.testing.assert_array_equal(p["quote_close"], snapshot["quote_close"])


def test_date_boundaries_match_ic_and_exclude_partial_horizon(monkeypatch):
    for module in (settlement, panel_utils):
        monkeypatch.setattr(module, "BACKTEST_START", "2021-01-05")
        monkeypatch.setattr(module, "BACKTEST_END", "2021-01-18")
    p = make_panel(15)
    dates = pd.bdate_range("2021-01-01", periods=15)
    actual, details = settlement.build_settlement_returns(p, 5, dates)
    expected = panel_utils.build_forward_returns(p, 5, dates)
    np.testing.assert_array_equal(actual, expected)
    allowed = [t for t in range(10)
               if dates[t] >= pd.Timestamp("2021-01-05")
               and dates[t + 5] <= pd.Timestamp("2021-01-18")]
    assert np.flatnonzero(np.isfinite(actual[:, 0])).tolist() == allowed
    forbidden = ~np.isfinite(actual[:, 0])
    assert not details["entry_unavailable"][forbidden].any()
    assert (details["last_quote_index"][forbidden] == -1).all()


@pytest.mark.parametrize("days,horizon", [(0, 5), (3, 5), (5, 5)])
def test_no_complete_horizon_returns_empty_or_all_nan(days, horizon):
    p = make_panel(days, 2)
    actual, details = settlement.build_settlement_returns(p, horizon)
    assert actual.shape == (days, 2) and np.isnan(actual).all()
    assert not details["entry_unavailable"].any()
    assert not details["stale_exit"].any()
    assert (details["last_quote_index"] == -1).all()


@pytest.mark.parametrize("horizon", [0, -1, 1.5, True, np.bool_(True)])
def test_invalid_horizon_rejected(horizon):
    with pytest.raises(ValueError, match="正整数"):
        settlement.build_settlement_returns(make_panel(), horizon)


def test_old_schema_and_invalid_calendar_rejected():
    with pytest.raises(ValueError, match="step1_preprocess"):
        settlement.build_settlement_returns({"close": np.ones((12, 2))}, 5)
    with pytest.raises(ValueError, match="日期"):
        settlement.build_settlement_returns(make_panel(12), 5, ["2021-01-01"] * 12)


def step4_module():
    path = ROOT / "scripts" / "step4_group_backtest.py"
    spec = importlib.util.spec_from_file_location("settlement_group_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_selected_unavailable_entry_keeps_original_cash_weight_no_replacement():
    p = make_panel(3, 100)
    p["quote_valid"][1, 95] = False
    p["quote_close"][2, 95] = 1000.0  # Resume must not trigger a late buy.
    p["quote_close"][2, 49] = 500.0  # Another group's stock cannot replace it.
    returns, details = settlement.build_settlement_returns(p, 2)
    factor = np.tile(np.arange(100, dtype=float), (3, 1))
    step4 = step4_module()
    groups, diagnostic = step4.compute_group_returns(
        factor, returns, [0], 5, panel_utils.signal_eligibility(p),
        return_diagnostics=True, settlement_details=details)
    assert groups[0, 4] == pytest.approx(19 * .1 / 20)
    assert diagnostic["valid_signal_count"] == [100]
    assert diagnostic["group_cash_entries"] == [[0, 0, 0, 0, 1]]
    assert diagnostic["group_stale_settlements"] == [[0] * 5]
    assert diagnostic["group_missing_returns"] == [[0] * 5]
    assert diagnostic["group_sizes"] == [[20] * 5]
    summary = step4.summarize_missing_diagnostics(diagnostic)
    assert summary["group_cash_entry_periods"] == [0, 0, 0, 0, 1]
    assert summary["group_cash_entry_slots"] == [0, 0, 0, 0, 1]
    assert "top50" not in json.dumps(diagnostic).lower()
    assert "top50" not in json.dumps(summary).lower()


def test_group_diagnostics_count_stale_selected_holdings_and_exclude_paused_signals():
    p = make_panel(12, 100)
    p["quote_close"][1, 95] = 12.0
    p["quote_valid"][2:10, 95] = False
    factor = np.tile(np.arange(100, dtype=float), (12, 1))
    returns, details = settlement.build_settlement_returns(p, 5)
    step4 = step4_module()
    groups, diagnostic = step4.compute_group_returns(
        factor, returns, [0, 5], 5, panel_utils.signal_eligibility(p),
        return_diagnostics=True, settlement_details=details)
    assert groups[0, 4] == pytest.approx((19 * .1 + .2) / 20)
    np.testing.assert_allclose(groups[1], .1)
    assert diagnostic["valid_signal_count"] == [100, 99]
    assert diagnostic["group_stale_settlements"] == [[0, 0, 0, 0, 1], [0] * 5]
    assert diagnostic["group_cash_entries"] == [[0] * 5] * 2
    assert diagnostic["group_sizes"] == [[20] * 5, [20, 20, 20, 20, 19]]
    summary = step4.summarize_missing_diagnostics(diagnostic)
    assert summary["group_stale_settlement_periods"] == [0, 0, 0, 0, 1]
    assert summary["group_stale_settlement_slots"] == [0, 0, 0, 0, 1]


def test_main_settles_suspension_and_saves_same_policy_for_positive_negative_factors(
        tmp_path, monkeypatch, capsys):
    """Exercise actual main dispatch, missing quotes, statistics and both exports."""
    processed = tmp_path / "processed"
    processed.mkdir()
    days, stocks = 61, 100
    score = np.tile(np.arange(stocks, dtype=float), (days, 1))
    p = make_panel(days, stocks)
    p["quote_open"][:] = 100.0
    p["quote_close"] = p["quote_open"] * (1 - .05 + .001 * score)
    p["quote_valid"][3:8, 95] = False
    p["quote_valid"][1, 96] = False
    p["close"] = p["quote_close"].copy()  # main's factor panel shape source.
    np.savez(processed / "panel.npz", **p)
    np.save(processed / "dates.npy", pd.bdate_range("2021-01-04", periods=days).to_numpy())
    step4 = step4_module()
    monkeypatch.setattr(step4, "DATA_PROCESSED", processed)
    monkeypatch.setattr(step4, "OUTPUT", tmp_path / "settlement-output")
    monkeypatch.setattr(step4, "REBALANCE_DAYS", 5)
    monkeypatch.setattr(step4, "SELECTED_FACTORS", ["alpha42", "alpha132"])
    monkeypatch.setattr(step4, "POSITIVE_IC", ["alpha42"])
    factors = {"alpha42": score.copy(), "alpha132": -score.copy()}
    cache = SimpleNamespace(path=processed / "neutral_cache",
                            metadata={"fingerprint": "synthetic-neutral-cache"},
                            load_factor=lambda name: factors[name])
    monkeypatch.setattr(step4, "open_neutral_cache", lambda *args, **kwargs: cache)
    monkeypatch.setattr(step4, "get_alpha_func", lambda name: pytest.fail("Raw factors must not be recomputed"))
    step4.main()

    results = json.loads((step4.OUTPUT / "backtest_results.json").read_text(encoding="utf-8"))
    assert set(results) == {"alpha42", "alpha132"}
    assert results["alpha42"]["positive_ic"] is True
    assert results["alpha132"]["positive_ic"] is False
    for result in results.values():
        assert result["return_policy"] == settlement.SETTLEMENT_POLICY
        assert result["return_policy_details"] == settlement.SETTLEMENT_ASSUMPTIONS
        assert result["total_periods"] == 12
        assert result["long_short_stats"]["performance_status"] == "ok"
        assert result["long_short_stats"]["ann_return"] > 0
        assert all(group["performance_status"] == "ok" for group in result["group_stats"])
        assert result["missing_periods"] == {"groups": [0] * 5, "long_short": 0}
        assert result["grouping_policy"]
        assert result["grouping_policy_details"]
        assert len(result["group_cumret"]) == 5
        assert all(len(curve) == 12 for curve in result["group_cumret"])
        assert len(result["long_short_cumret"]) == 12
        # Stock 96's apparent 4.6% return is excluded without redistributing its 5% slot.
        assert result["group_cumret"][4][0] == pytest.approx(1 + .0395 - .046 / 20)
        diag = result["missing_diagnostics"]
        assert diag["group_cash_entries"][0] == [0, 0, 0, 0, 1]
        assert diag["group_stale_settlements"][0] == [0, 0, 0, 0, 1]
        # The still-suspended stock 95 cannot participate at the next signal t=5.
        assert diag["valid_signal_count"] == [100, 99] + [100] * 10
        assert diag["rebalance_indices"] == list(range(0, 56, 5))
        summary = result["missing_diagnostic_summary"]
        for name in ("group_cash_entry_periods", "group_cash_entry_slots",
                     "group_stale_settlement_periods", "group_stale_settlement_slots"):
            assert summary[name] == [0, 0, 0, 0, 1]
        assert diag["group_sizes"] == [[20] * 5, [20, 20, 20, 20, 19]] + [[20] * 5] * 10
        for g in range(5):
            sizes = np.asarray(diag["group_sizes"])[:, g]
            assert result["group_size_stats"][g] == {
                "min": int(sizes.min()), "max": int(sizes.max()), "mean": float(sizes.mean())}
    np.testing.assert_allclose(results["alpha42"]["group_mean_returns"],
                               results["alpha132"]["group_mean_returns"])
    np.testing.assert_allclose(results["alpha42"]["group_cumret"],
                               results["alpha132"]["group_cumret"])
    np.testing.assert_allclose(results["alpha42"]["long_short_cumret"],
                               results["alpha132"]["long_short_cumret"])
    assert "top50" not in json.dumps(results).lower()

    csv = pd.read_csv(step4.OUTPUT / "backtest_summary.csv").set_index("factor")
    assert csv.loc["alpha42", "direction"] == "因子升序"
    assert csv.loc["alpha132", "direction"] == "因子降序"
    assert (csv["return_policy"] == settlement.SETTLEMENT_POLICY).all()
    for name in ("Q5_cash_entry_periods", "Q5_cash_entry_slots",
                 "Q5_stale_settlement_periods", "Q5_stale_settlement_slots"):
        assert (csv[name] == 1).all()
    assert not any("top50" in name.lower() for name in csv.columns)
    for factor, result in results.items():
        assert csv.loc[factor, "grouping_policy"] == result["grouping_policy"]
        for g in range(5):
            prefix = f"Q{g+1}"
            assert csv.loc[factor, f"{prefix}_missing_periods"] == 0
            assert csv.loc[factor, f"{prefix}_ann_return"] == pytest.approx(result["group_stats"][g]["ann_return"])
            for field, source in [("mean_size", "mean"), ("min_size", "min"), ("max_size", "max")]:
                assert csv.loc[factor, f"{prefix}_{field}"] == pytest.approx(result["group_size_stats"][g][source])
    output = capsys.readouterr().out
    assert "期内停更按最后有效收盘价估值、期末结算" in output
    assert "停更期间不选，报价恢复后可重新入选" in output
    assert "买入端无报价原权重留现金，不补位" in output
    assert "IC仍使用原有真实端点" in output
    assert "Top50" not in output
    assert "ERROR:" not in output
