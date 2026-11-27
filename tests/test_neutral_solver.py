"""Finite-sample OLS residuals must survive missing industry categories."""
import numpy as np
import pytest

from scripts import step3_neutralize_ic as step3


def case(stocks=80):
    rng = np.random.default_rng(19120261106)
    log_mv = rng.uniform(8, 15, stocks)
    industry = (np.arange(stocks) % 2).astype(float)
    dummy = industry[:, None]
    factor = 2 + 0.8 * log_mv + 1.5 * industry + rng.normal(size=stocks)
    return factor, dummy, log_mv


def assert_orthogonal(residual, dummy, log_mv):
    finite = np.isfinite(residual)
    design = np.column_stack([dummy[finite], log_mv[finite], np.ones(finite.sum())])
    np.testing.assert_allclose(design.T @ residual[finite], 0, atol=1e-8)


def test_single_inf_factor_excludes_only_that_stock():
    factor, dummy, log_mv = case()
    factor[5] = np.inf
    actual = step3.neutralize_factor(factor[None, :], dummy, log_mv[None, :])[0]
    assert np.isfinite(actual).sum() == 79
    assert np.isnan(actual[5])
    assert_orthogonal(actual, dummy, log_mv)


def test_missing_industry_zero_column_keeps_available_residuals():
    factor, dummy, log_mv = case()
    dummy = np.column_stack([dummy, np.zeros(len(factor))])
    design = np.column_stack([dummy, log_mv, np.ones(len(factor))])
    assert np.linalg.matrix_rank(design) < design.shape[1]
    actual = step3.neutralize_factor(factor[None, :], dummy, log_mv[None, :])[0]
    assert np.isfinite(actual).sum() == len(factor)
    assert_orthogonal(actual, dummy, log_mv)


def test_absent_baseline_industry_does_not_destroy_the_cross_section():
    factor, dummy, log_mv = case()
    # Every stock belongs to one of two nonbaseline industries. The omitted
    # baseline is absent, so the industry columns sum to the intercept.
    dummy = np.column_stack([dummy, 1 - dummy])
    design = np.column_stack([dummy, log_mv, np.ones(len(factor))])
    assert np.linalg.matrix_rank(design) < design.shape[1]
    actual = step3.neutralize_factor(factor[None, :], dummy, log_mv[None, :])[0]
    assert np.isfinite(actual).all()
    assert_orthogonal(actual, dummy, log_mv)


def test_nonfinite_market_cap_and_design_rows_are_excluded():
    factor, dummy, log_mv = case()
    log_mv[0] = np.inf
    dummy[1, 0] = np.nan
    actual = step3.neutralize_factor(factor[None, :], dummy, log_mv[None, :])[0]
    assert np.isnan(actual[:2]).all()
    assert np.isfinite(actual[2:]).all()
    assert_orthogonal(actual, dummy, log_mv)


def test_fewer_than_fifty_joint_finite_stocks_remains_missing():
    factor, dummy, log_mv = case()
    factor[49:] = np.nan
    assert np.isnan(step3.neutralize_factor(factor[None, :], dummy, log_mv[None, :])).all()


def test_exactly_fifty_stocks_can_be_neutralized():
    factor, dummy, log_mv = case()
    factor[50:] = np.nan
    actual = step3.neutralize_factor(factor[None, :], dummy, log_mv[None, :])[0]
    assert np.isfinite(actual[:50]).all()
    assert np.isnan(actual[50:]).all()
    assert_orthogonal(actual, dummy, log_mv)


def test_full_rank_result_matches_existing_ols_model():
    factor, dummy, log_mv = case()
    design = np.column_stack([dummy, log_mv, np.ones(len(factor))])
    expected = factor - design @ np.linalg.solve(design.T @ design, design.T @ factor)
    actual = step3.neutralize_factor(factor[None, :], dummy, log_mv[None, :])[0]
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-10)


def test_actual_lstsq_failure_is_reported_instead_of_silent_all_nan(monkeypatch):
    factor, dummy, log_mv = case()

    def failure(*args, **kwargs):
        raise np.linalg.LinAlgError('SVD did not converge')

    monkeypatch.setattr(step3.np.linalg, 'lstsq', failure)
    with pytest.raises(RuntimeError):
        step3.neutralize_factor(factor[None, :], dummy, log_mv[None, :])
