"""Independent scalar-reference and invariance checks for the missing-data policy.

These references deliberately use explicit per-stock, per-window evaluation rather
than the vectorized implementation.  Valid-data formula choices are preserved,
including WMA's historical weight direction and TSRANK's count-le percentile.
"""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.lib import ts_operators as ts
from src.lib.cross_section import RANK, REGBETA, REGRESI


def _data(seed=807, days=33, stocks=5):
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(days, stocks))
    values[3, 0] = np.nan
    values[8, 1] = np.inf
    values[17, 2] = -np.inf
    values[26:28, 3] = np.nan
    return values


def _rolling_reference(values, window, operation):
    result = np.full(values.shape, np.nan)
    for stock in range(values.shape[1]):
        for today in range(window - 1, len(values)):
            observations = values[today - window + 1:today + 1, stock]
            if np.isfinite(observations).all():
                with np.errstate(all="ignore"):
                    value = operation(observations)
                result[today, stock] = value if np.isfinite(value) else np.nan
    return result


_OPERATIONS = [
    (ts.SUM, lambda x: np.sum(x)),
    (ts.SUMAC, lambda x: np.sum(x)),
    (ts.MEAN, lambda x: np.mean(x)),
    (ts.STD, lambda x: np.std(x, ddof=1) if len(x) > 1 else np.nan),
    (ts.TSMAX, lambda x: np.max(x)),
    (ts.TSMIN, lambda x: np.min(x)),
    (ts.PROD, lambda x: np.prod(x)),
    (ts.TSRANK, lambda x: np.count_nonzero(x <= x[-1]) / len(x)),
    (ts.HIGHDAY, lambda x: len(x) - 1 - np.argmax(x)),
    (ts.LOWDAY, lambda x: len(x) - 1 - np.argmin(x)),
    (ts.WMA, lambda x: np.dot(x, np.arange(len(x), 0, -1)) /
     (len(x) * (len(x) + 1) / 2)),
    (ts.DECAYLINEAR, lambda x: np.dot(x, np.arange(1, len(x) + 1)) /
     (len(x) * (len(x) + 1) / 2)),
]


@pytest.mark.parametrize("window", [1, 2, 7, 34])
@pytest.mark.parametrize("operator,reference", _OPERATIONS,
                         ids=[entry[0].__name__ for entry in _OPERATIONS])
def test_rolling_operators_match_independent_full_finite_window_reference(
        operator, reference, window):
    values = _data()
    actual = operator(values, window)
    expected = _rolling_reference(values, window, reference)
    np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=2e-11,
                               equal_nan=True)
    assert not np.isinf(actual).any()


@pytest.mark.parametrize("operator", [ts.SUM, ts.MEAN, ts.STD, ts.CORR,
                                      ts.TSMAX, ts.TSMIN, ts.PROD,
                                      ts.TSRANK, ts.HIGHDAY, ts.LOWDAY,
                                      ts.WMA, ts.DECAYLINEAR])
def test_rolling_functions_are_causal_and_stock_independent(operator):
    left = _data()
    right = _data(31)
    def calculate(a, b):
        return operator(a, b, 5) if operator is ts.CORR else operator(a, 5)
    baseline = calculate(left, right)
    changed_left, changed_right = left.copy(), right.copy()
    changed_left[20:] = 1000
    changed_right[20:] = -1000
    np.testing.assert_allclose(calculate(changed_left, changed_right)[:20],
                               baseline[:20], equal_nan=True)
    for stock in range(left.shape[1]):
        only_stock = calculate(left[:, stock:stock + 1], right[:, stock:stock + 1])
        np.testing.assert_allclose(only_stock[:, 0], baseline[:, stock],
                                   equal_nan=True)


@pytest.mark.parametrize("window", [1, 2, 6, 34])
def test_covariance_and_correlation_match_scalar_paired_reference(window):
    left, right = _data(), _data(92)
    right[11, 0] = np.nan
    cov_expected = np.full(left.shape, np.nan)
    corr_expected = np.full(left.shape, np.nan)
    for stock in range(left.shape[1]):
        for today in range(window - 1, len(left)):
            a = left[today - window + 1:today + 1, stock]
            b = right[today - window + 1:today + 1, stock]
            if window < 2 or not (np.isfinite(a).all() and np.isfinite(b).all()):
                continue
            centered_a, centered_b = a - a.mean(), b - b.mean()
            cross = np.dot(centered_a, centered_b)
            cov_expected[today, stock] = cross / (window - 1)
            denominator = np.linalg.norm(centered_a) * np.linalg.norm(centered_b)
            if denominator > 0:
                corr_expected[today, stock] = cross / denominator
    np.testing.assert_allclose(ts.COVIANCE(left, right, window), cov_expected,
                               rtol=2e-11, atol=2e-11, equal_nan=True)
    actual_corr = ts.CORR(left, right, window)
    np.testing.assert_allclose(actual_corr, corr_expected,
                               rtol=2e-11, atol=2e-11, equal_nan=True)
    assert (np.abs(actual_corr[np.isfinite(actual_corr)]) <= 1 + 1e-12).all()


def test_constant_inputs_are_distinguished_from_missing_data():
    values = np.full((9, 2), 7.0)
    values[4, 1] = np.nan
    expected_std = _rolling_reference(values, 3, lambda x: 0.0)
    np.testing.assert_allclose(ts.STD(values, 3), expected_std, equal_nan=True)
    assert np.isnan(ts.CORR(values, values, 3)).all()
    assert np.isnan(REGBETA(values, values, 3)).all()
    assert np.isnan(REGRESI(values, values, 3)).all()


@pytest.mark.parametrize("operator", [REGBETA, REGRESI])
@pytest.mark.parametrize("with_selection", [False, True])
def test_constant_decimal_regression_input_is_rank_deficient_despite_roundoff(
        operator, with_selection):
    x = np.full((14, 2), .1)
    y = np.arange(28., dtype=float).reshape(14, 2)
    kwargs = {}
    if with_selection:
        selected = np.tile(np.array([1., 0., 1., 0., 1., 0., 0.]), 2)
        kwargs["selection"] = selected
    # A decimal constant's calculated mean may differ by one ULP; this must
    # not turn a mathematically constant regressor into a valid slope/residual.
    assert np.isnan(operator(y, x, 7, **kwargs)).all()


@pytest.mark.parametrize("operator,is_residual", [(REGBETA, False), (REGRESI, True)])
def test_rolling_regression_matches_independent_lstsq(operator, is_residual):
    x, y = _data(13), _data(94)
    expected = np.full(x.shape, np.nan)
    window = 7
    for stock in range(x.shape[1]):
        for today in range(window - 1, len(x)):
            xx = x[today - window + 1:today + 1, stock]
            yy = y[today - window + 1:today + 1, stock]
            if not (np.isfinite(xx).all() and np.isfinite(yy).all()):
                continue
            design = np.column_stack([np.ones(window), xx])
            coefficient, _, rank, _ = np.linalg.lstsq(design, yy, rcond=None)
            if rank == 2:
                expected[today, stock] = (yy[-1] - design[-1] @ coefficient
                                          if is_residual else coefficient[1])
    np.testing.assert_allclose(operator(y, x, window), expected,
                               rtol=2e-11, atol=2e-11, equal_nan=True)


def test_sma_restarts_after_every_missing_run_and_never_looks_forward():
    values = _data()
    expected = np.full(values.shape, np.nan)
    for stock in range(values.shape[1]):
        previous = np.nan
        for today in range(len(values)):
            value = values[today, stock]
            if not np.isfinite(value):
                previous = np.nan
                continue
            previous = value if not np.isfinite(previous) else .2 * value + .8 * previous
            expected[today, stock] = previous
    actual = ts.SMA(values, 10, 2)
    np.testing.assert_allclose(actual, expected, equal_nan=True)
    changed = values.copy()
    changed[20:] = 1234
    np.testing.assert_allclose(ts.SMA(changed, 10, 2)[:20], actual[:20], equal_nan=True)
    for stock in range(values.shape[1]):
        np.testing.assert_allclose(ts.SMA(values[:, stock:stock + 1], 10, 2)[:, 0],
                                   actual[:, stock], equal_nan=True)


def test_cross_section_rank_finite_only_ties_singleton_and_permutation():
    values = np.array([[3., np.inf, 1., 3., np.nan, -np.inf],
                       [np.nan, 8., np.inf, -np.inf, np.nan, np.nan]])
    expected = np.array([[.75, np.nan, 0., .75, np.nan, np.nan],
                         [np.nan, .5, np.nan, np.nan, np.nan, np.nan]])
    np.testing.assert_allclose(RANK(values), expected, equal_nan=True)
    permutation = np.array([5, 1, 4, 0, 2, 3])
    np.testing.assert_allclose(RANK(values[:, permutation]), expected[:, permutation],
                               equal_nan=True)
    np.testing.assert_allclose(RANK(values * 2 + 99), expected, equal_nan=True)


def test_where_unknown_conditions_and_unselected_missing_branches():
    condition = np.array([[1., 0., np.nan, np.inf, -np.inf, 1., 0.]])
    left = np.array([[4., np.nan, 4., 4., 4., np.inf, 8.]])
    right = np.array([[np.nan, 9., 9., 9., 9., 6., -np.inf]])
    expected = np.array([[4., 9., np.nan, np.nan, np.nan, np.nan, np.nan]])
    np.testing.assert_allclose(ts.WHERE(condition, left, right), expected, equal_nan=True)


def test_sumif_and_count_scalar_three_state_window_reference():
    values = np.array([[np.nan, 1.], [2., np.inf], [8., 3.], [np.inf, 4.],
                       [5., 5.], [6., 6.], [7., 7.], [8., 8.]])
    condition = np.array([[0., 1.], [1., 0.], [np.nan, 1.], [0., np.inf],
                          [1., 1.], [0., 0.], [1., 1.], [0., 0.]])
    selected = np.full(values.shape, np.nan)
    flags = np.full(values.shape, np.nan)
    for index in np.ndindex(values.shape):
        cond = condition[index]
        if not np.isfinite(cond):
            continue
        flags[index] = float(cond != 0)
        if cond == 0:
            selected[index] = 0.
        elif np.isfinite(values[index]):
            selected[index] = values[index]
    sum_expected = _rolling_reference(selected, 3, np.sum)
    count_expected = _rolling_reference(flags, 3, np.sum)
    np.testing.assert_allclose(ts.SUMIF(values, condition, 3), sum_expected, equal_nan=True)
    np.testing.assert_allclose(ts.COUNT(condition, 3), count_expected, equal_nan=True)


@pytest.mark.parametrize("operator", [ts.ABS, ts.SIGN, ts.LOG])
def test_elementwise_unary_operators_do_not_convert_infinite_inputs_to_valid_numbers(operator):
    values = np.array([[np.nan, np.inf, -np.inf, 2., 3.]])
    result = operator(values)
    assert np.isnan(result[:, :3]).all()
    assert np.isfinite(result[:, 3:]).all()


def test_power_cannot_create_values_from_missing_base_or_exponent():
    base = np.array([[np.nan, np.inf, -np.inf, 1., 2., -2., 0.]])
    exponent = np.array([[0., 0., 0., np.nan, np.inf, .5, -1.]])
    assert np.isnan(ts.POWER(base, exponent)).all()


def test_scale_ignores_nonfinite_cross_section_and_preserves_missing_positions():
    values = np.array([[1., np.inf, 3., np.nan], [2., 2., np.nan, -np.inf],
                       [np.nan, np.inf, -np.inf, np.nan]])
    # Standardisation at zero variance is explicitly undefined under this policy.
    expected = np.array([[-1., np.nan, 1., np.nan], [np.nan, np.nan, np.nan, np.nan],
                         [np.nan, np.nan, np.nan, np.nan]])
    np.testing.assert_allclose(ts.SCALE(values), expected, equal_nan=True)


def test_delay_and_delta_normalize_missing_and_leave_input_untouched():
    values = _data()
    before = values.copy()
    normalized = np.where(np.isfinite(values), values, np.nan)
    np.testing.assert_allclose(ts.DELAY(values, 0), normalized, equal_nan=True)
    expected_delay = np.full(values.shape, np.nan)
    expected_delay[2:] = normalized[:-2]
    np.testing.assert_allclose(ts.DELAY(values, 2), expected_delay, equal_nan=True)
    expected_delta = np.full(values.shape, np.nan)
    expected_delta[2:] = normalized[2:] - normalized[:-2]
    np.testing.assert_allclose(ts.DELTA(values, 2), expected_delta, equal_nan=True)
    for operator, _ in _OPERATIONS:
        operator(values, 5)
    ts.SMA(values, 10, 2)
    RANK(values)
    np.testing.assert_array_equal(values, before)


def test_missing_window_recovers_exactly_after_last_bad_observation_exits():
    values = np.arange(1., 13.)[:, None]
    values[4] = np.inf
    for operator, _ in _OPERATIONS:
        result = operator(values, 3)
        assert np.isnan(result[4:7]).all(), operator.__name__
        assert np.isfinite(result[7:]).all(), operator.__name__
