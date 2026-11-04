"""Missing values must remain distinguishable from genuine zero observations."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.lib.cross_section import RANK, REGBETA, REGRESI, SEQUENCE
from src.lib.special import DBM, DTM, SELF


def test_rank_excludes_all_nonfinite_values_and_averages_ties():
    values = np.array([[3, 1, 1, np.nan, np.inf, -np.inf],
                       [np.nan, 7, np.inf, -np.inf, np.nan, np.nan],
                       [np.nan, np.inf, -np.inf, np.nan, np.nan, np.nan]])
    original = values.copy()
    expected = np.array([[1, .25, .25, np.nan, np.nan, np.nan],
                         [np.nan, .5, np.nan, np.nan, np.nan, np.nan],
                         [np.nan] * 6])
    np.testing.assert_allclose(RANK(values), expected, equal_nan=True)
    np.testing.assert_array_equal(values, original)


def _ols_reference(y, x, n, residual=False, selection=None):
    result = np.full(y.shape, np.nan)
    for today in range(n - 1, len(y)):
        for stock in range(y.shape[1]):
            yw = y[today - n + 1:today + 1, stock]
            xw = x[today - n + 1:today + 1, stock]
            keep = np.ones(n, dtype=bool)
            if selection is not None:
                sw = selection[today - n + 1:today + 1, stock]
                if not np.isfinite(sw).all():
                    continue
                keep = sw != 0
            if (keep.sum() < 2 or not np.isfinite(yw[keep]).all()
                    or not np.isfinite(xw[keep]).all() or np.ptp(xw[keep]) == 0):
                continue
            design = np.column_stack((np.ones(keep.sum()), xw[keep]))
            intercept, beta = np.linalg.lstsq(design, yw[keep], rcond=None)[0]
            if not residual:
                result[today, stock] = beta
            elif keep[-1]:
                result[today, stock] = yw[-1] - intercept - beta * xw[-1]
    return result


@pytest.mark.parametrize("operator,residual", [(REGBETA, False), (REGRESI, True)])
def test_regression_complete_windows_match_independent_ols_and_recover(operator, residual):
    rng = np.random.default_rng(20261020)
    x = rng.normal(size=(25, 4))
    y = 3 * x + 7 + rng.normal(size=x.shape)
    y[6, 0] = np.nan
    y[9, 1] = np.inf
    x[12, 2] = -np.inf
    x[15:19, 3] = 2
    y_original, x_original = y.copy(), x.copy()
    expected = _ols_reference(y, x, 4, residual)
    actual = operator(y, x, 4)
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11, equal_nan=True)
    assert np.isnan(actual[:3]).all()
    assert np.isnan(actual[6:10, 0]).all()
    assert np.isfinite(actual[10, 0])
    assert np.isnan(actual[9:13, 1]).all()
    assert np.isnan(actual[12:16, 2]).all()
    assert np.isnan(actual[18, 3])
    np.testing.assert_array_equal(y, y_original)
    np.testing.assert_array_equal(x, x_original)


@pytest.mark.parametrize("operator,residual", [(REGBETA, False), (REGRESI, True)])
def test_regression_sequence_template_is_reused_in_every_window(operator, residual):
    y = np.column_stack((2 * np.arange(11) + 9, -4 * np.arange(11) + 5))
    n = 3
    expected = np.full(y.shape, np.nan)
    expected[n - 1:] = [0, 0] if residual else [2, -4]
    np.testing.assert_allclose(operator(y, SEQUENCE(n), n), expected,
                               atol=1e-12, equal_nan=True)


@pytest.mark.parametrize("operator,residual", [(REGBETA, False), (REGRESI, True)])
def test_regression_accepts_full_history_and_two_observation_fit(operator, residual):
    x = np.arange(1., 8.)
    y = (3 * x + 11)[:, None]
    expected = np.full_like(y, np.nan)
    expected[1:] = 0 if residual else 3
    np.testing.assert_allclose(operator(y, x, 2), expected, atol=1e-12, equal_nan=True)
    assert np.isnan(operator(y, np.ones(len(x)), 2)).all()
    assert np.isnan(operator(y, SEQUENCE(10), 10)).all()


@pytest.mark.parametrize("operator,residual", [(REGBETA, False), (REGRESI, True)])
def test_selected_regression_distinguishes_excluded_values_from_missing_data(operator, residual):
    x = np.tile(np.arange(1., 13.)[:, None], (1, 4))
    y = 2 * x + 5
    select = np.tile(np.array([1., 0., 1., 0.] * 3)[:, None], (1, 4))
    # Excluded missing data are allowed, selected missing data are not.
    y[1, :] = np.nan
    x[3, :] = np.inf
    y[6, 1] = np.nan
    select[5, 2] = np.nan
    select[:, 3] = 0
    select[10, 3] = 1  # One selected pair cannot define a regression.
    expected = _ols_reference(y, x, 4, residual, select)
    actual = operator(y, x, 4, selection=select)
    np.testing.assert_allclose(actual, expected, atol=1e-12, equal_nan=True)
    if not residual:
        assert actual[3, 0] == pytest.approx(2)
    else:
        assert np.isnan(actual[3, 0])  # Latest observation is excluded.
        assert actual[4, 0] == pytest.approx(0)
    assert np.isnan(actual[6:10, 1]).all()
    assert np.isnan(actual[5:9, 2]).all()
    assert np.isnan(actual[:, 3]).all()


def test_selection_shared_series_and_constant_selected_x():
    x = np.arange(8., dtype=float)
    y = np.column_stack((3 * x + 1, -x))
    select = np.array([1, 0] * 4)
    actual = REGBETA(y, x, 4, selection=select)
    np.testing.assert_allclose(actual[3:], [[3, -1]] * 5, atol=1e-12)
    np.testing.assert_allclose(actual, REGBETA(y, x, 4, selection=select[:, None]),
                               equal_nan=True)
    assert np.isnan(REGBETA(y, np.ones(4), 4, selection=select)).all()


@pytest.mark.parametrize("bad_n", [0, -1, 1.5, True, np.nan, np.inf])
def test_sequence_rejects_non_positive_integer_lengths(bad_n):
    with pytest.raises((ValueError, TypeError)):
        SEQUENCE(bad_n)


@pytest.mark.parametrize("operator", [REGBETA, REGRESI])
def test_regression_rejects_bad_windows_and_shapes(operator):
    values = np.ones((4, 2))
    for bad_n in (1, 0, -1, 2.5, True):
        with pytest.raises((ValueError, TypeError)):
            operator(values, np.ones(4), bad_n)
    for bad_x in (1, np.ones(5), np.ones((4, 1)), np.ones((4, 2, 1))):
        with pytest.raises(ValueError):
            operator(values, bad_x, 3)
    with pytest.raises(ValueError):
        operator(values, np.arange(4), 3, selection=np.ones(3))


def _opening_reference(opening, relevant, rising):
    result = np.full_like(opening, np.nan)
    for today in range(1, len(opening)):
        for stock in range(opening.shape[1]):
            o, po = opening[today, stock], opening[today - 1, stock]
            if not np.isfinite([o, po]).all():
                continue
            active = o > po if rising else o < po
            if not active:
                result[today, stock] = 0
            elif np.isfinite(relevant[today, stock]):
                price_diff = relevant[today, stock] - o if rising else o - relevant[today, stock]
                result[today, stock] = max(price_diff, o - po)
    return result


@pytest.mark.parametrize("operator,rising", [(DTM, True), (DBM, False)])
def test_opening_missing_values_obey_actual_dependency_and_active_branch(operator, rising):
    rng = np.random.default_rng(710)
    opening = rng.uniform(9, 12, (16, 4))
    relevant = opening + (1 if rising else -1) * rng.uniform(0, 2, opening.shape)
    opening[4, 0] = np.nan
    opening[6, 1] = np.inf
    opening[9, 2] = -np.inf
    # Missing selected price invalidates an active branch, but not an inactive one.
    opening[10, 3] = opening[9, 3] + (1 if rising else -1)
    relevant[10, 3] = np.inf
    opening[12, 3] = opening[11, 3] - (1 if rising else -1)
    relevant[12, 3] = np.nan
    opening[13, 3] = opening[12, 3] + (1 if rising else -1)
    relevant[13, 3] = -np.inf
    unused = np.full_like(opening, np.nan)
    original = opening.copy()
    actual = operator(opening, relevant if rising else unused,
                      unused if rising else relevant, unused, 20)
    expected = _opening_reference(opening, relevant, rising)
    np.testing.assert_allclose(actual, expected, equal_nan=True)
    assert np.isnan(actual[0]).all()
    assert np.isnan(actual[4, 0])
    assert np.isnan(actual[7, 1])
    assert np.isnan(actual[9, 2])
    assert np.isnan(actual[10, 3])
    assert np.isnan(actual[13, 3])
    assert actual[12, 3] == 0
    np.testing.assert_array_equal(opening, original)


def test_self_preserves_real_lag_and_does_not_seed_missing_as_zero():
    values = np.array([[1., np.nan, np.inf], [-np.inf, 3, 5], [7, 8, 9]])
    expected = np.array([[np.nan, np.nan, np.nan], [1, np.nan, np.nan], [np.nan, 3, 5]])
    np.testing.assert_allclose(SELF(values, 0), expected, equal_nan=True)
    np.testing.assert_allclose(SELF(values, 99, init_value=np.inf), expected, equal_nan=True)
    expected[0] = [0, np.nan, 2]
    np.testing.assert_allclose(SELF(values, 0, init_value=[0, -np.inf, 2]), expected,
                               equal_nan=True)
    assert SELF(np.empty((0, 3)), 0, init_value=1).shape == (0, 3)
