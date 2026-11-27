"""Equal-count market groups and portfolio counterexamples; synthetic data only."""
import importlib.util
import json
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "step4_group_backtest.py"
SPEC = importlib.util.spec_from_file_location("step4_backtest_under_test", SCRIPT)
step4 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(step4)


@pytest.mark.parametrize("positive", [True, False])
def test_group_direction_always_places_best_signal_in_q5(positive):
    score = np.arange(100, dtype=float)[None, :]
    factor = score if positive else -score
    returns = -.05 + .001 * score
    groups = step4.compute_group_returns(
        factor, returns, [0], 5, np.ones_like(factor, dtype=bool), positive=positive)
    assert isinstance(groups, np.ndarray)
    np.testing.assert_allclose(groups[0], [-.0405, -.0205, -.0005, .0195, .0395])
    assert np.all(np.diff(groups[0]) > 0)
    assert groups[0, -1] - groups[0, 0] == pytest.approx(.08)
    assert step4.group_monotonicity(groups[0]) is True


@pytest.mark.parametrize("annual_returns,expected", [
    ([0., .01, .02, .03, .04], True),
    ([-.04, -.03, -.02, -.01, 0.], True),
    ([0., .02, .01, .03, .04], False),
    ([.02, .01, .04, .03, .05], False),
    ([.04, .03, .02, .01, 0.], False),
    ([.01, .01, .02, .03, .04], False),
    ([0., .01, .01, .03, .04], False),
    ([0., .01, .02, .02, .04], False),
    ([0., .01, .02, .03, .03], False),
    ([.01, .01, .01, .01, .01], False),
    ([0., None, .02, .03, .04], None),
    ([0., np.nan, .02, .03, .04], None),
    ([0., np.inf, .02, .03, .04], None),
    ([0., -np.inf, .02, .03, .04], None),
])
def test_monotonicity_requires_strict_increase_in_one_shared_direction(annual_returns, expected):
    assert step4.group_monotonicity(annual_returns) is expected


@pytest.mark.parametrize("returns,expected", [
    ([-.10] + [0.] * 9, -.10),
    ([.10, -.20] + [0.] * 8, -.20),
    ([.10] + [0.] * 9, 0.),
])
def test_drawdown_includes_initial_capital(returns, expected):
    stats = step4.compute_stats(returns)
    assert stats["performance_status"] == "ok"
    assert stats["max_drawdown"] == pytest.approx(expected)


@pytest.mark.parametrize("missing", [np.nan, np.inf, -np.inf])
def test_one_missing_period_still_blocks_complete_strategy_statistics(missing):
    stats = step4.compute_stats(np.r_[np.full(273, .01), missing])
    assert stats["n_periods"] == 274
    assert stats["n_observed_periods"] == 273
    assert stats["missing_periods"] == 1
    assert stats["observed_win_rate"] == 1.
    assert stats["performance_status"] == "incomplete_periods"
    for field in ("total_return", "ann_return", "ann_vol", "sharpe",
                  "max_drawdown", "win_rate"):
        assert stats[field] is None


@pytest.mark.parametrize("stocks", [4999, 5000, 5003])
@pytest.mark.parametrize("positive", [True, False])
def test_entire_large_universe_appears_once_in_balanced_signal_order(stocks, positive):
    rng = np.random.default_rng(191 + stocks)
    factor = rng.permutation(stocks).astype(float)
    groups = step4.split_signal_groups(factor, np.ones(stocks, dtype=bool), 5, positive)
    assert len(groups) == 5
    sizes = [len(group) for group in groups]
    assert sum(sizes) == stocks and max(sizes) - min(sizes) <= 1
    assert sizes == [len(group) for group in np.array_split(np.arange(stocks), 5)]
    flattened = np.concatenate(groups)
    assert len(np.unique(flattened)) == stocks
    np.testing.assert_array_equal(np.sort(flattened), np.arange(stocks))
    expected = np.argsort(factor if positive else -factor, kind="stable")
    np.testing.assert_array_equal(flattened, expected)
    for group in groups:
        assert np.issubdtype(group.dtype, np.integer)


@pytest.mark.parametrize("positive", [True, False])
@pytest.mark.parametrize("all_constant", [False, True])
def test_ties_split_stably_by_panel_column_with_no_empty_groups(positive, all_constant):
    factor = (np.ones(103) if all_constant
              else np.array([2., 0., 1., 2., 1., 0., 2.] * 14 + [1.] * 5))
    eligible = np.ones(len(factor), dtype=bool)
    groups = step4.split_signal_groups(factor, eligible, 5, positive=positive)
    expected_order = np.argsort(factor if positive else -factor, kind="stable")
    for actual, expected in zip(groups, np.array_split(expected_order, 5)):
        np.testing.assert_array_equal(actual, expected)
    assert [len(group) for group in groups] == [21, 21, 21, 20, 20]
    if all_constant:
        np.testing.assert_array_equal(np.concatenate(groups), np.arange(103))


@pytest.mark.parametrize("positive", [True, False])
def test_split_filters_invalid_factors_and_signal_day_ineligible_only(positive):
    factor = np.array([3., np.nan, 1., np.inf, 2., -np.inf, 5., 4., 6., 7., 8., 9.])
    eligible = np.ones(12, dtype=bool)
    eligible[[6, 10]] = False  # E.g. suspended or not yet IPO eligible at signal time.
    groups = step4.split_signal_groups(factor, eligible, 5, positive)
    valid = np.flatnonzero(np.isfinite(factor) & eligible)
    expected = valid[np.argsort(factor[valid] if positive else -factor[valid], kind="stable")]
    np.testing.assert_array_equal(np.concatenate(groups), expected)
    assert sorted(map(len, groups)) == [1, 1, 1, 2, 2]
    assert sum(map(len, groups)) == len(valid)


def test_missing_selected_holding_does_not_get_removed_or_replaced():
    factor = np.arange(103, dtype=float)[None, :]
    returns = np.full_like(factor, .01)
    returns[0, 95] = np.nan
    groups, diagnostic = step4.compute_group_returns(
        factor, returns, [0], 5, np.ones_like(factor, dtype=bool),
        return_diagnostics=True)
    assert np.isnan(groups[0, -1]) and np.isfinite(groups[0, :-1]).all()
    assert diagnostic["valid_signal_count"] == [103]
    assert diagnostic["group_missing_returns"] == [[0, 0, 0, 0, 1]]
    assert diagnostic["group_sizes"] == [[21, 21, 21, 20, 20]]
    # Future returns, including unknown ones, must never affect group membership.
    returns[:] = np.arange(103, dtype=float) / 100
    returns[0, 95] = np.nan
    changed, changed_diagnostic = step4.compute_group_returns(
        factor, returns, [0], 5, np.ones_like(factor, dtype=bool),
        return_diagnostics=True)
    assert changed_diagnostic["group_sizes"] == diagnostic["group_sizes"]
    assert changed_diagnostic["group_missing_returns"] == diagnostic["group_missing_returns"]
    assert np.isnan(changed[0, -1])
    # An independent ordering oracle identifies the same exact holdings.
    expected_groups = np.array_split(np.arange(103), 5)
    for g in range(4):
        assert changed[0, g] == pytest.approx(returns[0, expected_groups[g]].mean())


def test_signal_day_eligibility_excludes_stock_without_using_future_returns():
    factor = np.arange(100, dtype=float)[None, :]
    returns = np.full_like(factor, .01)
    returns[0, 95] = np.nan
    eligible = np.ones_like(factor, dtype=bool)
    eligible[0, 95] = False
    groups, diagnostic = step4.compute_group_returns(
        factor, returns, [0], 5, eligible, return_diagnostics=True)
    np.testing.assert_allclose(groups, .01)
    assert diagnostic["valid_signal_count"] == [99]
    assert diagnostic["group_sizes"] == [[20, 20, 20, 20, 19]]
    assert diagnostic["group_missing_returns"] == [[0] * 5]


def test_diagnostics_distinguish_missing_holdings_insufficient_signals_and_ties():
    factor = np.tile(np.arange(100, dtype=float), (5, 1))
    returns = np.full_like(factor, .01)
    eligible = np.ones_like(factor, dtype=bool)
    returns[0, 95] = np.nan
    eligible[1, 4:] = False  # Fewer than five valid stocks, no actual grouping.
    factor[2] = 1.  # Constant signals still form five balanced groups.
    eligible[3] = False
    eligible[4, 5:] = False  # Five valid stocks suffice; no fifty-stock threshold.
    groups, diagnostic = step4.compute_group_returns(
        factor, returns, [0, 1, 2, 3, 4], 5, eligible, return_diagnostics=True)
    assert diagnostic["valid_signal_count"] == [100, 4, 100, 0, 5]
    assert diagnostic["insufficient_signal"] == [False, True, False, True, False]
    assert diagnostic["constant_signal"] == [False, False, True, False, False]
    assert diagnostic["group_sizes"] == [[20] * 5, [0] * 5, [20] * 5, [0] * 5, [1] * 5]
    assert diagnostic["group_missing_returns"] == [
        [0, 0, 0, 0, 1], [None] * 5, [0] * 5, [None] * 5, [0] * 5]
    assert np.isnan(groups[[1, 3]]).all()
    np.testing.assert_allclose(groups[[2, 4]], .01)
    summary = step4.summarize_missing_diagnostics(diagnostic)
    assert summary["insufficient_signal_periods"] == 2
    assert summary["constant_signal_periods"] == 1
    assert summary["group_empty_periods"] == [0] * 5
    assert summary["group_missing_return_periods"] == [0, 0, 0, 0, 1]
    assert summary["group_missing_return_holdings"] == [0, 0, 0, 0, 1]
    assert summary["counts_can_overlap"] is True
    assert "top50" not in json.dumps(diagnostic).lower()
    assert "top50" not in json.dumps(summary).lower()
    json.dumps(diagnostic, allow_nan=False)
    json.dumps(summary, allow_nan=False)
    default = step4.compute_group_returns(factor, returns, [0, 1, 2, 3, 4], 5, eligible)
    assert isinstance(default, np.ndarray)
    np.testing.assert_allclose(default, groups, equal_nan=True)


def test_empty_rebalance_list_keeps_requested_diagnostic_group_count():
    groups, diagnostic = step4.compute_group_returns(
        np.ones((1, 100)), np.ones((1, 100)), [], 3,
        np.ones((1, 100), dtype=bool), return_diagnostics=True)
    assert groups.shape == (0, 3)
    summary = step4.summarize_missing_diagnostics(diagnostic)
    assert summary["group_empty_periods"] == [0, 0, 0]


def run_synthetic_main(tmp_path, monkeypatch, score):
    processed = tmp_path / "processed"
    processed.mkdir()
    days, stocks = score.shape
    open_ = np.full_like(score, 100.)
    # Price ordering remains informative even if the factor is constant.
    close = open_ * (1 - .05 + .001 * np.arange(stocks)[None, :])
    valid = np.ones_like(score, dtype=bool)
    np.savez(processed / "panel.npz", close=close, panel_schema_version=np.array(2),
             quote_open=open_, quote_close=close, quote_valid=valid, ipo_eligible=valid)
    dates = pd.bdate_range("2021-01-04", periods=days).to_numpy()
    np.save(processed / "dates.npy", dates)
    monkeypatch.setattr(step4, "DATA_PROCESSED", processed)
    monkeypatch.setattr(step4, "OUTPUT", tmp_path / "test-output")
    # Keep the established five-day settlement examples independent of the
    # production default; the ten-day path has its own integration oracle.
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
    frame = pd.read_csv(step4.OUTPUT / "backtest_summary.csv").set_index("factor")
    return results, frame


def test_main_negative_and_positive_groups_save_all_performance_and_curves(tmp_path, monkeypatch, capsys):
    score = np.tile(np.arange(103, dtype=float), (61, 1))
    results, frame = run_synthetic_main(tmp_path, monkeypatch, score)
    assert set(results) == {"alpha42", "alpha132"}
    assert "top50" not in json.dumps(results).lower()
    assert not any("top50" in column.lower() for column in frame.columns)
    for name, result in results.items():
        assert result["factor_representation"] == "industry_size_ols_residual"
        assert result["factor_cache"]["fingerprint"] == "synthetic-neutral-cache"
        assert result["grouping_policy"]
        assert result["grouping_policy_details"]
        assert result["long_short_stats"]["ann_return"] > 0
        assert result["monotonic"] is True
        assert result["missing_periods"] == {"groups": [0] * 5, "long_short": 0}
        assert len(result["group_stats"]) == len(result["group_cumret"]) == 5
        assert len(result["long_short_cumret"]) == result["total_periods"] == 12
        diagnostic = result["missing_diagnostics"]
        assert diagnostic["rebalance_indices"] == list(range(0, 56, 5))
        assert len(diagnostic["rebalance_dates"]) == 12
        assert diagnostic["valid_signal_count"] == [103] * 12
        assert diagnostic["group_sizes"] == [[21, 21, 21, 20, 20]] * 12
        expected_groups = np.array_split(np.arange(103), 5)
        expected_returns = np.array([(-.05 + .001 * group).mean() for group in expected_groups])
        for g, stats in enumerate(result["group_stats"]):
            curve = result["group_cumret"][g]
            np.testing.assert_allclose(curve, (1 + expected_returns[g]) ** np.arange(1, 13))
            assert stats["total_return"] == pytest.approx(curve[-1] - 1)
            assert stats["n_periods"] == stats["n_observed_periods"] == 12
            for csv_field, stat_field in [("ann_return", "ann_return"), ("sharpe", "sharpe"),
                                          ("max_dd", "max_drawdown"), ("win_rate", "win_rate"),
                                          ("observed_win_rate", "observed_win_rate")]:
                assert frame.loc[name, f"Q{g+1}_{csv_field}"] == pytest.approx(stats[stat_field])
            for size_field in ("mean_size", "min_size", "max_size"):
                assert frame.loc[name, f"Q{g+1}_{size_field}"] == len(expected_groups[g])
            assert frame.loc[name, f"Q{g+1}_missing_periods"] == 0
        ls_return = expected_returns[-1] - expected_returns[0]
        np.testing.assert_allclose(result["long_short_cumret"], (1 + ls_return) ** np.arange(1, 13))
        assert frame.loc[name, "grouping_policy"] == result["grouping_policy"]
    np.testing.assert_allclose(results["alpha42"]["group_mean_returns"],
                               results["alpha132"]["group_mean_returns"])
    output = capsys.readouterr().out
    assert "信号不足" in output
    assert "Top50" not in output


def test_main_requires_neutral_cache_without_raw_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(step4, "OUTPUT", tmp_path / "output")

    def missing_cache(*args, **kwargs):
        raise FileNotFoundError("Neutral cache is missing")

    monkeypatch.setattr(step4, "open_neutral_cache", missing_cache)
    monkeypatch.setattr(step4, "get_alpha_func", lambda name: pytest.fail("Raw factors must not be computed"))
    with pytest.raises(FileNotFoundError, match="Neutral cache is missing"):
        step4.main()
    assert not (step4.OUTPUT / "backtest_results.json").exists()


def test_main_keeps_other_groups_curves_when_one_group_remains_incomplete(tmp_path, monkeypatch):
    original = step4.build_settlement_returns

    def missing_one_member(*args, **kwargs):
        returns, details = original(*args, **kwargs)
        returns[0, 95] = np.nan
        return returns, details

    monkeypatch.setattr(step4, "build_settlement_returns", missing_one_member)
    score = np.tile(np.arange(103, dtype=float), (61, 1))
    results, frame = run_synthetic_main(tmp_path, monkeypatch, score)
    for name, result in results.items():
        assert result["missing_periods"] == {"groups": [0, 0, 0, 0, 1], "long_short": 1}
        assert all(curve is not None for curve in result["group_cumret"][:4])
        assert result["group_cumret"][4] is None
        assert result["long_short_cumret"] is None
        assert result["group_stats"][4]["performance_status"] == "incomplete_periods"
        assert result["group_stats"][4]["ann_return"] is None
        assert result["long_short_stats"]["ann_return"] is None
        assert result["monotonic"] is None
        assert pd.isna(frame.loc[name, "Q5_ann_return"])
        assert frame.loc[name, "Q5_missing_periods"] == 1
        assert frame.loc[name, "Q4_missing_periods"] == 0


@pytest.mark.parametrize("all_constant", [True, False])
def test_constant_signal_periods_still_have_balanced_groups_and_scope_monotonicity(
        tmp_path, monkeypatch, all_constant):
    score = np.tile(np.arange(103, dtype=float), (61, 1))
    if all_constant:
        score[:] = 1.
    else:
        score[0] = 1.
    results, _ = run_synthetic_main(tmp_path, monkeypatch, score)
    for result in results.values():
        assert result["missing_diagnostics"]["constant_signal"] == ([True] * 12 if all_constant else [True] + [False] * 11)
        assert result["missing_diagnostics"]["group_sizes"] == [[21, 21, 21, 20, 20]] * 12
        if all_constant:
            assert result["missing_diagnostics"]["tied_boundary_count"] == [4] * 12
        assert all(group["performance_status"] == "ok" for group in result["group_stats"])
        assert result["monotonic"] is (None if all_constant else True)
