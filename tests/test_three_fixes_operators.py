"""Focused contracts for DECAYLINEAR and the report-literal DTM/DBM fixes.

These tests do not assess factor IC or change the existing test contracts.
DBM deliberately uses OPEN(t)-OPEN(t-1), as printed in the source report.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.factors.alpha_151_191 import alpha187
from src.lib.special import DBM, DTM
from src.lib.ts_operators import DECAYLINEAR


def _decay_reference(values, window):
    """Scalar window calculation, with latest observation's weight = window."""
    result = np.full(values.shape, np.nan)
    denominator = window * (window + 1) / 2
    for stock in range(values.shape[1]):
        for today in range(window - 1, len(values)):
            observations = values[today - window + 1:today + 1, stock]
            if np.isnan(observations).any():
                continue
            weighted_sum = 0.0
            for weight, observation in enumerate(observations, start=1):
                weighted_sum += weight * observation
            result[today, stock] = weighted_sum / denominator
    return result


def _opening_reference(open_prices, relevant_prices, rising):
    """Evaluate report formulas stock by stock, independently of numpy branches."""
    result = np.full(open_prices.shape, np.nan)
    for stock in range(open_prices.shape[1]):
        for today in range(1, len(open_prices)):
            previous = open_prices[today - 1, stock]
            current = open_prices[today, stock]
            if np.isnan(previous) or np.isnan(current):
                continue
            active = current > previous if rising else current < previous
            if not active:
                result[today, stock] = 0.0
                continue
            relevant = relevant_prices[today, stock]
            if np.isnan(relevant):
                continue
            price_difference = relevant - current if rising else current - relevant
            result[today, stock] = max(price_difference, current - previous)
    return result


def _market_data(seed=20261013, days=80, stocks=6):
    rng = np.random.default_rng(seed)
    opening = np.exp(rng.normal(3.0, 0.1, (days, stocks)))
    # Equal opening prices must exercise the inactive branch of both operators.
    opening[10] = opening[9]
    opening[40] = opening[39]
    high = opening + rng.uniform(0.01, 2.0, opening.shape)
    low = opening - rng.uniform(0.01, 2.0, opening.shape)
    close = rng.uniform(low, high)
    return opening, high, low, close


def test_decaylinear_latest_observation_gets_largest_weight():
    values = np.array([[1.0], [2.0], [3.0]])
    assert DECAYLINEAR(values, 3)[-1, 0] == pytest.approx(14 / 6)


@pytest.mark.parametrize("window", [1, 2, 3, 7, 17, 40, 41])
def test_decaylinear_random_multicolumn_windows_match_reference(window):
    values = np.random.default_rng(20261013).normal(size=(40, 5))
    actual = DECAYLINEAR(values, window)
    expected = _decay_reference(values, window)
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13, equal_nan=True)
    assert np.isnan(actual[:min(window - 1, len(values))]).all()


def test_decaylinear_missing_observation_only_invalidates_affected_windows():
    values = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0],
                       [np.nan, 40.0], [5.0, 50.0], [6.0, 60.0], [7.0, 70.0]])
    actual = DECAYLINEAR(values, 3)
    np.testing.assert_allclose(actual, _decay_reference(values, 3), equal_nan=True)
    assert np.isnan(actual[:2]).all()
    assert np.isnan(actual[3:6, 0]).all()
    assert np.isfinite(actual[2:, 1]).all()
    assert actual[-1, 0] == pytest.approx(38 / 6)


def test_decaylinear_window_one_preserves_values_and_missing_positions():
    values = np.array([[np.nan, 2.0], [3.0, np.nan], [4.0, 5.0]])
    np.testing.assert_allclose(DECAYLINEAR(values, 1), values, equal_nan=True)


def test_dtm_does_not_depend_on_yesterdays_high():
    opening = np.array([10.0, 10.0, 11.0])[:, None]
    high = np.array([11.0, 15.0, 12.0])[:, None]
    actual = DTM(opening, high, opening - 1, opening, 20)
    assert actual[-1, 0] == pytest.approx(1.0)
    high[1, 0] = 11.0
    assert DTM(opening, high, opening - 1, opening, 20)[-1, 0] == pytest.approx(1.0)


def test_dbm_preserves_report_literal_gap_and_ignores_yesterdays_low():
    opening = np.array([10.0, 10.0, 9.0])[:, None]
    low = np.array([9.0, 5.0, 8.8])[:, None]
    actual = DBM(opening, opening + 1, low, opening, 20)
    assert actual[-1, 0] == pytest.approx(0.2)
    # A reversed-gap candidate would produce 1.0; that is not this contract.
    assert actual[-1, 0] != pytest.approx(1.0)
    low[1, 0] = 9.0
    assert DBM(opening, opening + 1, low, opening, 20)[-1, 0] == pytest.approx(0.2)


@pytest.mark.parametrize("operator,rising", [(DTM, True), (DBM, False)])
def test_opening_operators_random_multicolumn_match_scalar_formulas(operator, rising):
    opening, high, low, close = _market_data()
    relevant = high if rising else low
    expected = _opening_reference(opening, relevant, rising)
    actual = operator(opening, high, low, close, 20)
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14, equal_nan=True)
    assert np.isnan(actual[0]).all()
    assert (actual[[10, 40]] == 0.0).all()


def test_dtm_dbm_up_down_equal_opening_branches():
    opening = np.array([10.0, 11.0, 10.0, 10.0])[:, None]
    high = np.array([12.0, 13.0, 14.0, 15.0])[:, None]
    low = np.array([8.0, 9.0, 8.5, 7.0])[:, None]
    np.testing.assert_allclose(DTM(opening, high, low, opening, 20)[:, 0],
                               [np.nan, 2.0, 0.0, 0.0], equal_nan=True)
    np.testing.assert_allclose(DBM(opening, high, low, opening, 20)[:, 0],
                               [np.nan, 0.0, 1.5, 0.0], equal_nan=True)


@pytest.mark.parametrize("operator,rising", [(DTM, True), (DBM, False)])
def test_opening_operators_missing_inputs_match_branch_contract(operator, rising):
    opening, high, low, close = _market_data()
    opening[0, 0] = np.nan
    opening[24, 1] = np.nan
    # Missing the relevant price on an active day must propagate NaN.
    opening[30, 2] = opening[29, 2] + (1.0 if rising else -1.0)
    (high if rising else low)[30, 2] = np.nan
    # Missing the relevant price on an inactive day does not override zero.
    opening[35, 3] = opening[34, 3]
    (high if rising else low)[35, 3] = np.nan
    actual = operator(opening, high, low, close, 20)
    expected = _opening_reference(opening, high if rising else low, rising)
    np.testing.assert_allclose(actual, expected, equal_nan=True)
    assert np.isnan(actual[0]).all()
    assert np.isnan(actual[1, 0])
    assert np.isnan(actual[24:26, 1]).all()
    assert np.isnan(actual[30, 2])
    assert actual[35, 3] == 0.0


@pytest.mark.parametrize("operator,rising", [(DTM, True), (DBM, False)])
def test_opening_operators_ignore_unused_prices_and_keep_n_signature(operator, rising):
    opening, high, low, close = _market_data()
    expected = _opening_reference(opening, high if rising else low, rising)
    unused = np.full_like(opening, np.nan)
    actual = operator(opening, high if rising else unused,
                      unused if rising else low, unused, 1)
    np.testing.assert_allclose(actual, expected, equal_nan=True)
    np.testing.assert_allclose(operator(opening, high, low, close, 20), actual, equal_nan=True)


def test_dtm_twenty_day_sum_matches_alpha187_direct_definition():
    opening, high, low, close = _market_data(days=60, stocks=4)
    increments = DTM(opening, high, low, close, 20)
    expected = np.full_like(opening, np.nan)
    for stock in range(opening.shape[1]):
        for today in range(19, len(opening)):
            observations = increments[today - 19:today + 1, stock]
            if not np.isnan(observations).any():
                expected[today, stock] = sum(observations)
    volume = np.ones_like(opening)
    actual = alpha187(open=opening, high=high, low=low, close=close,
                      vol=volume, amount=volume * close, vwap=close)
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13, equal_nan=True)
    assert np.isnan(actual[:20]).all()
    assert np.isfinite(actual[20:]).all()
