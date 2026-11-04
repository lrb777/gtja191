"""Independent finite-window and missing-state contracts for time operators."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.lib import ts_operators as op


def _scalar_rolling(values, n, calculation):
    result = np.full(values.shape, np.nan)
    for stock in range(values.shape[1]):
        for t in range(n - 1, len(values)):
            observations = values[t - n + 1:t + 1, stock]
            if all(np.isfinite(value) for value in observations):
                result[t, stock] = calculation(observations)
    return result


ROLLING = [
    (op.SUM, lambda x: sum(x)),
    (op.MEAN, lambda x: sum(x) / len(x)),
    (op.STD, lambda x: np.std(x, ddof=1)),
    (op.TSMAX, max),
    (op.TSMIN, min),
    (op.MAX, max),
    (op.MIN, min),
    (op.TSRANK, lambda x: sum(value <= x[-1] for value in x) / len(x)),
    (op.PROD, lambda x: np.prod(x)),
    (op.WMA, lambda x: sum(value * weight for value, weight in zip(x, range(len(x), 0, -1)))
     / sum(range(1, len(x) + 1))),
    (op.DECAYLINEAR, lambda x: sum(value * weight for value, weight in zip(x, range(1, len(x) + 1)))
     / sum(range(1, len(x) + 1))),
    (op.HIGHDAY, lambda x: len(x) - 1 - list(x).index(max(x))),
    (op.LOWDAY, lambda x: len(x) - 1 - list(x).index(min(x))),
    (op.SUMAC, lambda x: sum(x)),
]


@pytest.mark.parametrize("operator,reference", ROLLING, ids=[item[0].__name__ for item in ROLLING])
def test_finite_windows_and_recovery_match_independent_scalar_oracle(operator, reference):
    values = np.random.default_rng(20261020).normal(size=(17, 4))
    values[0, 0] = np.nan
    values[5, 1] = np.inf
    values[7, 2] = -np.inf
    values[6, 3] = np.nan
    values[7, 3] = np.nan
    before = values.copy()
    actual = operator(values, 3)
    expected = _scalar_rolling(values, 3, reference)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12, equal_nan=True)
    assert np.isfinite(actual[-1]).all(), "missing values must not poison future complete windows"
    assert not np.isinf(actual).any()
    np.testing.assert_array_equal(values, before)


@pytest.mark.parametrize("operator,reference", ROLLING, ids=[item[0].__name__ for item in ROLLING])
def test_insufficient_history_and_invalid_windows(operator, reference):
    values = np.ones((3, 2))
    assert np.isnan(operator(values, 4)).all()
    for invalid in [0, -1, True, 1.5, np.nan]:
        with pytest.raises((ValueError, TypeError)):
            operator(values, invalid)


@pytest.mark.parametrize("operator", [op.CORR, op.COVIANCE])
def test_pairwise_rolling_requires_every_observation_in_both_panels(operator):
    x = np.random.default_rng(11).normal(size=(20, 3))
    y = np.random.default_rng(42).normal(size=(20, 3))
    x[5, 0] = np.inf
    y[8, 1] = np.nan
    y[1, 2] = -np.inf
    expected = np.full_like(x, np.nan)
    for stock in range(x.shape[1]):
        for t in range(3, len(x)):
            wx, wy = x[t - 3:t + 1, stock], y[t - 3:t + 1, stock]
            if not (np.isfinite(wx).all() and np.isfinite(wy).all()):
                continue
            expected[t, stock] = (np.corrcoef(wx, wy)[0, 1] if operator is op.CORR
                                   else np.cov(wx, wy, ddof=1)[0, 1])
    np.testing.assert_allclose(operator(x, y, 4), expected, atol=1e-13, equal_nan=True)
    assert np.isfinite(operator(x, y, 4)[-1]).all()


def test_zero_variance_is_nan_for_correlation_and_real_zero_for_std_covariance():
    constant = np.full((9, 2), 0.1)
    varying = np.arange(18, dtype=float).reshape(9, 2)
    assert np.isnan(op.CORR(constant, varying, 7)).all()
    np.testing.assert_array_equal(op.STD(constant, 7)[6:], 0.0)
    np.testing.assert_array_equal(op.COVIANCE(constant, varying, 7)[6:], 0.0)
    assert np.isnan(op.STD(varying, 1)).all()
    np.testing.assert_array_equal(op.STD(varying, 1, ddof=0), 0.0)


def test_paired_operators_reject_broadcasting():
    x = np.ones((8, 2))
    for operator in (op.CORR, op.COVIANCE):
        with pytest.raises(ValueError):
            operator(x, np.ones((8, 1)), 3)


def test_lags_only_require_dependent_endpoints_and_handle_zero():
    values = np.array([[1.0], [np.nan], [3.0], [4.0], [np.inf], [6.0]])
    np.testing.assert_allclose(op.DELTA(values, 2)[:, 0],
                               [np.nan, np.nan, 2.0, np.nan, np.nan, 2.0], equal_nan=True)
    np.testing.assert_allclose(op.DELAY(values, 2)[:, 0],
                               [np.nan, np.nan, 1.0, np.nan, 3.0, 4.0], equal_nan=True)
    np.testing.assert_allclose(op.DELTA(values, 0)[:, 0], [0, np.nan, 0, 0, np.nan, 0], equal_nan=True)
    np.testing.assert_allclose(op.DELAY(values, 0)[:, 0], [1, np.nan, 3, 4, np.nan, 6], equal_nan=True)
    for operator in (op.DELTA, op.DELAY):
        assert np.isnan(operator(values, 99)).all()
        for lag in [-1, 1.5, True]:
            with pytest.raises((TypeError, ValueError)):
                operator(values, lag)


def test_sma_restarts_each_stock_after_nan_and_infinity():
    values = np.array([[1.0, np.nan], [2.0, 10.0], [np.nan, 20.0],
                       [8.0, np.inf], [10.0, 40.0], [12.0, 50.0]])
    expected = np.array([[1.0, np.nan], [1.5, 10.0], [np.nan, 15.0],
                         [8.0, np.nan], [9.0, 40.0], [10.5, 45.0]])
    np.testing.assert_allclose(op.SMA(values, 4, 2), expected, equal_nan=True)


def test_count_uses_finite_nonzero_truth_and_propagates_explicit_unknown():
    condition = np.array([[2.0], [0.0], [-3.0], [np.nan], [1.0], [np.inf], [0.0], [4.0]])
    expected = [np.nan, 1.0, 1.0, np.nan, np.nan, np.nan, np.nan, 1.0]
    np.testing.assert_allclose(op.COUNT(condition, 2)[:, 0], expected, equal_nan=True)
    bool_condition = np.array([[True], [False], [True]])
    np.testing.assert_allclose(op.COUNT(bool_condition, 2)[:, 0], [np.nan, 1, 1], equal_nan=True)


def test_conditional_operators_only_require_selected_branch_and_known_condition():
    condition = np.array([[1.0], [0.0], [np.nan], [0.0], [1.0], [np.inf], [-2.0]])
    x = np.array([[2.0], [np.nan], [3.0], [np.inf], [4.0], [5.0], [6.0]])
    y = np.array([[np.nan], [10.0], [20.0], [30.0], [np.inf], [40.0], [np.nan]])
    np.testing.assert_allclose(op.WHERE(condition, x, y)[:, 0],
                               [2, 10, np.nan, 30, 4, np.nan, 6], equal_nan=True)
    np.testing.assert_allclose(op.SUMIF(x, condition, 2)[:, 0],
                               [np.nan, 2, np.nan, np.nan, 4, np.nan, np.nan], equal_nan=True)
    assert np.isnan(op.WHERE(1, np.inf, 2))
    assert op.WHERE(0, np.inf, 2) == 2


def test_filter_is_per_stock_and_only_emitted_signals_start_suppression():
    signals = np.array([[1.0, 0.0], [1.0, 1.0], [np.nan, 1.0],
                        [1.0, 0.0], [1.0, 1.0], [0.0, np.inf], [1.0, 1.0]])
    expected = np.array([[1.0, 0.0], [0.0, 1.0], [np.nan, 0.0],
                         [1.0, 0.0], [0.0, 1.0], [0.0, np.nan], [1.0, 0.0]])
    np.testing.assert_allclose(op.FILTER(signals, 3), expected, equal_nan=True)


def test_ties_keep_existing_count_le_and_first_extreme_conventions():
    values = np.array([[5.0], [1.0], [5.0], [1.0]])
    assert op.TSRANK(values, 4)[-1, 0] == 0.5
    assert op.HIGHDAY(values, 4)[-1, 0] == 3
    assert op.LOWDAY(values, 4)[-1, 0] == 2
    assert op.TSRANK(np.ones((1, 1)), 1)[0, 0] == 1.0


def test_elementwise_nonfinite_domain_errors_and_overflow_stay_missing():
    values = np.array([[-np.inf, np.nan, np.inf, -2.0, 0.0, 2.0]])
    np.testing.assert_allclose(op.ABS(values), [[np.nan, np.nan, np.nan, 2, 0, 2]], equal_nan=True)
    np.testing.assert_allclose(op.SIGN(values), [[np.nan, np.nan, np.nan, -1, 0, 1]], equal_nan=True)
    np.testing.assert_allclose(op.LOG(values), [[np.nan, np.nan, np.nan, np.nan, np.nan, np.log(2)]], equal_nan=True)
    np.testing.assert_allclose(op.POWER(values, 0), [[np.nan, np.nan, np.nan, 1, 1, 1]], equal_nan=True)
    assert np.isnan(op.POWER(1.0, np.inf))
    assert np.isnan(op.POWER(np.inf, 0))
    assert np.isnan(op.POWER(-1.0, 0.5))
    assert np.isnan(op.POWER(1e200, 2))


def test_scale_excludes_nonfinite_and_never_fills_degenerate_cross_sections():
    values = np.array([[1.0, 3.0, np.inf, np.nan], [2.0, np.nan, np.inf, np.nan],
                       [4.0, 4.0, -np.inf, np.nan], [np.nan, np.nan, np.nan, np.nan]])
    expected = np.array([[-1.0, 1.0, np.nan, np.nan], [np.nan] * 4,
                         [np.nan] * 4, [np.nan] * 4])
    np.testing.assert_allclose(op.SCALE(values), expected, equal_nan=True)


def test_sum_recovers_from_overflowing_prefix_and_product_does_not_impute_one():
    values = np.array([[1e308], [1e308], [1.0], [2.0], [3.0]])
    actual = op.SUM(values, 2)
    assert np.isnan(actual[1, 0])
    assert actual[-1, 0] == 5.0
    np.testing.assert_allclose(op.PROD(np.array([[2.0], [np.nan], [3.0], [4.0]]), 2)[:, 0],
                               [np.nan, np.nan, np.nan, 12.0], equal_nan=True)


def test_sum_does_not_lose_recovered_window_behind_a_large_historical_prefix():
    values = np.array([[1e30], [np.nan], [1.0], [2.0], [3.0]])
    np.testing.assert_allclose(op.SUM(values, 2)[:, 0],
                               [np.nan, np.nan, np.nan, 3.0, 5.0], equal_nan=True)
    np.testing.assert_allclose(op.SUM(values, 1), values, equal_nan=True)


@pytest.mark.parametrize("shape", [(0, 3), (3, 0), (0, 0)])
def test_empty_panels_keep_shape_and_do_not_raise(shape):
    values = np.empty(shape)
    for operator, _ in ROLLING:
        assert operator(values, 2).shape == shape
    for operator in (op.DELTA, op.DELAY):
        assert operator(values, 0).shape == shape
        assert operator(values, 2).shape == shape
    for operator in (op.CORR, op.COVIANCE):
        assert operator(values, values, 2).shape == shape
    assert op.SMA(values, 3, 1).shape == shape
    assert op.COUNT(values, 2).shape == shape
    assert op.FILTER(values, 2).shape == shape
    assert op.SCALE(values).shape == shape


def test_window_operators_are_causal_when_future_observations_change():
    values = np.random.default_rng(17).normal(size=(12, 2))
    changed_future = values.copy()
    changed_future[8:] = np.inf
    for operator, _ in ROLLING:
        np.testing.assert_allclose(operator(values, 3)[:8], operator(changed_future, 3)[:8],
                                   equal_nan=True)
    np.testing.assert_allclose(op.SMA(values, 3, 1)[:8], op.SMA(changed_future, 3, 1)[:8])
