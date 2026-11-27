"""Small independent checks for greedy factor selection and equal-weight scores."""
import importlib.util
from pathlib import Path
import warnings

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    'factor_combination_under_test', ROOT / 'scripts/select_factor_combination.py'
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def ranked(names):
    return [dict(factor=name, ic_mean=(-1 if index % 2 else 1) * (.2 - index * .01),
                 abs_ic_mean=.2 - index * .01, n_ic_dates=100,
                 direction=-1 if index % 2 else 1)
            for index, name in enumerate(names)]


def test_greedy_checks_every_previously_selected_factor_and_advances():
    ranking = ranked(['A', 'B', 'C', 'D', 'E', 'F'])
    correlations = {('B', 'A'): .5, ('C', 'A'): .3, ('C', 'B'): .8,
                    ('D', 'A'): .71, ('E', 'A'): .7, ('E', 'B'): .6}
    calls = []

    def compare(candidate, selected):
        calls.append((candidate, selected))
        return dict(mean_abs_correlation=correlations[candidate, selected],
                    mean_correlation=-correlations[candidate, selected], n_dates=100)

    selected, decisions, checks = MODULE.greedy_select(
        ranking, compare, count=3, max_correlation=.7
    )
    assert [item['factor'] for item in selected] == ['A', 'B', 'E']
    assert calls == [('B', 'A'), ('C', 'A'), ('C', 'B'), ('D', 'A'), ('E', 'A'), ('E', 'B')]
    assert [item['accepted'] for item in decisions] == [True, True, False, False, True]
    assert decisions[2]['reason'] == 'correlation_above_threshold:B'
    assert selected[1]['ic_mean'] < 0 and selected[1]['direction'] == -1
    assert checks[-2]['mean_abs_correlation'] == .7  # Boundary is accepted.
    assert checks[0]['mean_correlation'] == -.5


def test_missing_or_too_few_pair_dates_are_not_treated_as_zero_correlation():
    ranking = ranked(['A', 'B', 'C', 'D'])
    metrics = {'B': (.01, 9), 'C': (np.nan, 100), 'D': (.2, 10)}

    def compare(candidate, previous):
        correlation, count = metrics[candidate]
        return dict(mean_abs_correlation=correlation, n_dates=count)

    selected, decisions, _ = MODULE.greedy_select(ranking, compare, count=2, min_days=10)
    assert [item['factor'] for item in selected] == ['A', 'D']
    assert decisions[1]['reason'] == decisions[2]['reason'] == 'insufficient_pair_samples:A'


def test_insufficient_qualifying_factors_fails_explicitly():
    with pytest.raises(ValueError, match='Only 1 factors'):
        MODULE.greedy_select(
            ranked(['A', 'B']),
            lambda *_: dict(mean_abs_correlation=.99, n_dates=100), count=2
        )


def test_scale_statistics_describe_training_values_and_daily_dispersion():
    values = np.array([[1., 2., 3., np.nan], [10., 20., 30., 40.]])
    result = MODULE.scale_statistics('alpha01', values)
    finite = np.array([1., 2., 3., 10., 20., 30., 40.])
    assert result['factor'] == 'alpha01'
    assert result['n_values'] == 7
    assert result['minimum'] == 1 and result['maximum'] == 40
    assert result['median'] == 10
    assert result['global_std'] == pytest.approx(np.std(finite))
    assert result['median_daily_std'] == pytest.approx(
        np.median([np.std([1., 2., 3.]), np.std([10., 20., 30., 40.])])
    )


def test_scale_statistics_excludes_inf_per_stock_without_losing_the_whole_day():
    result = MODULE.scale_statistics('alpha01', np.array([[1., 2., 3., np.inf]]))
    assert result['n_values'] == 3
    assert result['median_daily_std'] == pytest.approx(np.std([1., 2., 3.]))


def test_daily_zscore_removes_units_and_honors_negative_factor_direction():
    base = np.arange(25, dtype=float)[None, :]
    second = 1_000_000 - 10_000 * base
    eligible = np.ones(base.shape, dtype=bool)
    expected = (base - base.mean()) / base.std()
    actual = MODULE.equal_weight_block([base, second], eligible, [1, -1], mode='zscore')
    np.testing.assert_allclose(actual, expected, atol=1e-13)
    # Positive rescaling and shifting one component cannot change its Z-score.
    altered = MODULE.equal_weight_block([base, second * 1e3 + 7e8], eligible, [1, -1])
    np.testing.assert_allclose(altered, actual, atol=1e-13)


@pytest.mark.parametrize('mode', ['zscore', 'raw'])
def test_common_finite_eligible_stock_sample_retains_all_factor_weights(mode):
    first = np.arange(25, dtype=float)[None, :]
    second = (np.arange(25, dtype=float) ** 2 * 100)[None, :]
    first[0, 2] = np.inf
    second[0, 3] = np.nan
    eligible = np.ones(first.shape, dtype=bool)
    eligible[0, 4] = False
    common = np.isfinite(first[0]) & np.isfinite(second[0]) & eligible[0]
    a, b = first[0, common], second[0, common]
    if mode == 'zscore':
        a, b = (a - a.mean()) / a.std(), (b - b.mean()) / b.std()
    expected = (a + b) / 2
    actual = MODULE.equal_weight_block([first, second], eligible, [1, 1], mode=mode)
    np.testing.assert_allclose(actual[0, common], expected, atol=1e-13)
    assert np.isnan(actual[0, ~common]).all()
    assert np.isfinite(actual).sum() == 22


def test_fewer_than_twenty_common_stocks_invalidates_the_day():
    first = np.arange(21, dtype=float)[None, :]
    second = first.copy()
    first[0, 0] = np.nan
    second[0, 1] = np.nan
    actual = MODULE.equal_weight_block([first, second], np.ones(first.shape, dtype=bool), [1, 1])
    assert np.isnan(actual).all()


def test_zero_variance_component_or_no_eligible_stocks_produces_missing_day():
    first = np.tile(np.arange(25, dtype=float), (3, 1))
    second = first ** 2
    second[0] = 1
    eligible = np.ones(first.shape, dtype=bool)
    eligible[2] = False
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        actual = MODULE.equal_weight_block([first, second], eligible, [1, 1])
    assert np.isnan(actual[[0, 2]]).all()
    assert np.isfinite(actual[1]).all()
