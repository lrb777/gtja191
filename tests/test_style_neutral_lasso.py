"""Offline numerical and storage acceptance checks for the separate Lasso Step 2.

The numerical oracles use closed-form soft thresholding, the *joint* convex
objective and its KKT conditions.  Fitted cross-sectional returns are estimator
outputs; none of these checks interprets them as causal portfolio performance.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import types
import warnings

import numpy as np
import pytest
from scipy.optimize import minimize

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.data.panel_utils import build_forward_returns
from src.strategy import style_neutral_lasso as lasso
from src.strategy import style_neutral_lasso_step2 as step2
from src.strategy import style_neutral_model as model
from src.strategy import style_neutral_pipeline as pipeline
from src.strategy import style_neutral_store as store
from test_style_neutral_pipeline import _count_kernel_calls, _rows, _step1, tiny_project


def _problem(*, n=160, p=6, seed=191):
    """Full-rank controls and normalized factor directions orthogonal to them."""
    rng = np.random.default_rng(seed)
    dummy = np.column_stack([np.arange(n) % 3 == i for i in (1, 2)]).astype(float)
    styles = rng.normal(size=(n, 3))
    controls = np.column_stack([np.ones(n), dummy, styles])
    q, _ = np.linalg.qr(np.column_stack([controls, rng.normal(size=(n, p))]))
    orthogonal = np.sqrt(n) * q[:, controls.shape[1]:]
    gamma = np.array([0.3, -0.2, 0.4, 0.1, -0.3, 0.2])
    beta = np.linspace(-0.7, 0.9, p)
    return types.SimpleNamespace(
        rng=rng, x=orthogonal.copy(), orthogonal=orthogonal,
        y=controls @ gamma + orthogonal @ beta, controls=controls,
        dummy=dummy, style_z=styles.T[:, None, :], base=np.ones(n, dtype=bool),
        gamma=gamma, beta=beta,
    )


def _fit(problem, *, penalty=0.05, **kwargs):
    return lasso.fit_lasso_factor_return_details(
        problem.x, problem.base, problem.y[None, :], 0, problem.style_z,
        problem.dummy, penalty=penalty, **kwargs,
    )


def _assert_joint_kkt(x, controls, y, fit, penalty, *, atol=2e-8):
    """Check the original unprojected, partially penalized problem directly."""
    assert fit["status"] == "ok"
    beta, gamma = fit["factor_returns"], fit["control_returns"]
    residual = y - controls @ gamma - x @ beta
    n = len(y)
    np.testing.assert_allclose(controls.T @ residual / n, 0, atol=atol, rtol=0)
    score = x.T @ residual / n
    active = beta != 0
    np.testing.assert_allclose(score[active], penalty * np.sign(beta[active]),
                               atol=atol, rtol=0)
    assert np.max(np.abs(score[~active]), initial=0) <= penalty + atol
    objective = residual @ residual / (2 * n) + penalty * np.abs(beta).sum()
    assert fit["objective"] == pytest.approx(objective, abs=atol)
    assert fit["nonzero_count"] == int(active.sum())
    return objective


def test_orthogonal_factors_have_known_signed_soft_threshold_solution():
    problem = _problem(p=5)
    problem.beta = np.array([0.8, -0.6, 0.02, -0.01, 0.3])
    problem.y = problem.controls @ problem.gamma + problem.x @ problem.beta
    fit = _fit(problem, penalty=0.1)
    expected = np.sign(problem.beta) * np.maximum(np.abs(problem.beta) - 0.1, 0)
    np.testing.assert_allclose(fit["factor_returns"], expected, atol=2e-12, rtol=0)
    np.testing.assert_allclose(fit["control_returns"], problem.gamma, atol=2e-12, rtol=0)
    assert fit["factor_returns"][1] < 0
    assert np.count_nonzero(fit["factor_returns"]) == 3
    _assert_joint_kkt(problem.x, problem.controls, problem.y, fit, 0.1)


def test_fwl_projects_both_sides_and_preserves_original_factor_units():
    problem = _problem(p=4)
    scales = np.array([0.25, 1.0, 4.0, 2.0])
    mixing = problem.rng.normal(size=(problem.controls.shape[1], 4))
    problem.x = problem.orthogonal * scales + problem.controls @ mixing
    problem.beta = np.array([2.0, -0.8, 0.03, 0.005])
    problem.y = problem.controls @ problem.gamma + problem.x @ problem.beta
    fit = _fit(problem, penalty=0.1)
    # A second standardization, projecting only y, or penalizing controls changes
    # this closed-form answer, particularly the first and third coordinates.
    expected = np.sign(problem.beta) * np.maximum(
        np.abs(problem.beta) - 0.1 / scales**2, 0)
    expected_gamma = problem.gamma + mixing @ (problem.beta - expected)
    np.testing.assert_allclose(fit["factor_returns"], expected, atol=2e-10, rtol=0)
    np.testing.assert_allclose(fit["control_returns"], expected_gamma, atol=2e-10, rtol=0)
    _assert_joint_kkt(problem.x, problem.controls, problem.y, fit, 0.1)


def test_controls_remain_unpenalized_even_with_large_control_only_returns():
    problem = _problem(p=4)
    problem.gamma = np.array([1e6, -2e6, 3e6, 4e6, -5e6, 6e6])
    problem.y = problem.controls @ problem.gamma
    fit = _fit(problem, penalty=100.0)
    np.testing.assert_array_equal(fit["factor_returns"], np.zeros(4))
    np.testing.assert_allclose(fit["control_returns"], problem.gamma, atol=2e-8, rtol=0)
    np.testing.assert_allclose(problem.controls @ fit["control_returns"], problem.y,
                               atol=5e-8, rtol=0)


def test_solution_matches_an_independent_joint_convex_objective():
    problem = _problem(p=5)
    # Correlated, unnormalized factor columns make this different from the
    # orthogonal closed-form cases.  Optimize gamma, beta+ and beta- jointly.
    mixing = problem.rng.normal(size=(5, 5))
    problem.x = (problem.orthogonal @ mixing
                 + problem.controls @ problem.rng.normal(size=(6, 5)))
    problem.y = (problem.controls @ problem.gamma + problem.x @ problem.beta
                 + problem.rng.normal(0, 0.15, len(problem.y)))
    penalty = 0.08
    fit = _fit(problem, penalty=penalty, tol=1e-10, max_iter=100000)
    actual = _assert_joint_kkt(problem.x, problem.controls, problem.y, fit, penalty)
    n, k, p = len(problem.y), problem.controls.shape[1], problem.x.shape[1]

    def objective(parameters):
        gamma, plus, minus = parameters[:k], parameters[k:k + p], parameters[k + p:]
        residual = problem.y - problem.controls @ gamma - problem.x @ (plus - minus)
        return residual @ residual / (2 * n) + penalty * (plus + minus).sum()

    def gradient(parameters):
        residual = (problem.y - problem.controls @ parameters[:k]
                    - problem.x @ (parameters[k:k + p] - parameters[k + p:]))
        score = problem.x.T @ residual / n
        return np.r_[-problem.controls.T @ residual / n, penalty - score, penalty + score]

    independent = minimize(
        objective, np.zeros(k + 2 * p), jac=gradient, method="SLSQP",
        bounds=[(None, None)] * k + [(0, None)] * (2 * p),
        options={"ftol": 1e-12, "maxiter": 2000},
    )
    assert independent.success, independent.message
    assert actual == pytest.approx(independent.fun, abs=2e-10)
    np.testing.assert_allclose(fit["factor_returns"],
                               independent.x[k:k + p] - independent.x[k + p:],
                               atol=3e-6, rtol=0)


def test_collinear_control_span_and_zero_columns_do_not_trigger_ols_fallback():
    problem = _problem(p=3)
    u, v, w = problem.orthogonal.T
    problem.x = np.column_stack([u, u + 1e-12 * v, np.zeros(len(u)),
                                 problem.controls[:, 2], w])
    problem.y = problem.controls @ problem.gamma + u - 0.5 * w
    fit = _fit(problem, penalty=0.1)
    beta = fit["factor_returns"]
    assert beta[0] + beta[1] == pytest.approx(0.9, abs=2e-10)
    assert beta[-1] == pytest.approx(-0.4, abs=2e-10)
    np.testing.assert_array_equal(beta[2:4], np.zeros(2))
    assert fit["effective_factor_count"] == 3
    assert fit["rank"] < problem.controls.shape[1] + problem.x.shape[1]
    _assert_joint_kkt(problem.x, problem.controls, problem.y, fit, 0.1)


def test_all_factors_in_control_span_have_exact_zero_penalized_coefficients():
    problem = _problem(p=4)
    problem.x = np.column_stack([
        np.zeros(len(problem.y)), problem.controls[:, 1], problem.controls[:, 3],
        2 * problem.controls[:, 5] - 3 * problem.controls[:, 0],
    ])
    problem.y = problem.controls @ problem.gamma
    fit = _fit(problem)
    np.testing.assert_array_equal(fit["factor_returns"], np.zeros(4))
    np.testing.assert_allclose(fit["control_returns"], problem.gamma, atol=2e-12, rtol=0)
    assert fit["effective_factor_count"] == fit["n_iter"] == 0
    _assert_joint_kkt(problem.x, problem.controls, problem.y, fit, 0.05)


def test_rank_deficient_controls_preserve_the_fitted_control_effect():
    problem = _problem(p=4)
    styles = problem.style_z[:, 0, :].T.copy()
    styles[:, 1] = styles[:, 0]
    styles[:, 2] = problem.dummy[:, 0]
    problem.style_z = styles.T[:, None, :]
    problem.controls = np.column_stack([np.ones(len(styles)), problem.dummy, styles])
    problem.y = problem.controls @ problem.gamma + problem.x @ problem.beta
    fit = _fit(problem, penalty=0.1)
    expected = np.sign(problem.beta) * np.maximum(np.abs(problem.beta) - 0.1, 0)
    np.testing.assert_allclose(fit["factor_returns"], expected, atol=2e-12, rtol=0)
    assert fit["control_rank"] < problem.controls.shape[1]
    # The control coefficients are not unique, but their fitted effect is.
    np.testing.assert_allclose(problem.controls @ fit["control_returns"],
                               problem.controls @ problem.gamma, atol=2e-12, rtol=0)
    _assert_joint_kkt(problem.x, problem.controls, problem.y, fit, 0.1)


def test_missing_labels_and_base_mask_define_the_fwl_sample():
    problem = _problem(p=4)
    problem.y[::7] = np.nan
    problem.base[1::11] = False
    problem.x[~problem.base] = np.nan
    fit = _fit(problem, penalty=0.1, tol=1e-10)
    valid = problem.base & np.isfinite(problem.y)
    assert fit["valid_count"] == int(valid.sum())
    _assert_joint_kkt(problem.x[valid], problem.controls[valid], problem.y[valid], fit, 0.1)
    # These excluded values must have no influence on projection or recovery.
    problem.x[~valid] = 1e12
    problem.y[~problem.base] = -1e15
    repeated = _fit(problem, penalty=0.1, tol=1e-10)
    np.testing.assert_array_equal(repeated["factor_returns"], fit["factor_returns"])
    np.testing.assert_array_equal(repeated["control_returns"], fit["control_returns"])


def test_penalty_at_or_above_lambda_max_gives_zero_factors_and_fitted_controls():
    problem = _problem(p=5)
    problem.x += problem.controls @ problem.rng.normal(size=(6, 5))
    fitted_controls = np.linalg.lstsq(problem.controls, problem.y, rcond=None)[0]
    residual = problem.y - problem.controls @ fitted_controls
    lambda_max = np.max(np.abs(problem.x.T @ residual)) / len(residual)
    for penalty in (lambda_max * (1 + 1e-10), lambda_max * 10):
        fit = _fit(problem, penalty=penalty)
        np.testing.assert_array_equal(fit["factor_returns"], np.zeros(5))
        np.testing.assert_allclose(fit["control_returns"], fitted_controls, atol=2e-12)
        _assert_joint_kkt(problem.x, problem.controls, problem.y, fit, penalty)


def test_penalty_changes_sparsity_in_known_orthogonal_case():
    problem = _problem(p=6)
    problem.beta = np.array([0.03, -0.09, 0.2, -0.4, 0.7, -1.1])
    problem.y = problem.controls @ problem.gamma + problem.x @ problem.beta
    fits = [_fit(problem, penalty=penalty) for penalty in (0.01, 0.15, 0.5, 1.2)]
    assert [fit["nonzero_count"] for fit in fits] == [6, 4, 2, 0]


@pytest.mark.parametrize("n", [0, 49, 50])
def test_minimum_finite_return_sample_is_fifty(n):
    problem = _problem(n=80, p=4)
    problem.y[n:] = np.nan
    fit = _fit(problem, penalty=10)
    assert fit["valid_count"] == n
    if n < 50:
        assert fit["status"] == "too_few_observations"
        assert fit["factor_returns"] is None and fit["control_returns"] is None
    else:
        assert fit["status"] == "ok"
        assert np.isfinite(fit["factor_returns"]).all()


@pytest.mark.parametrize("parameters", [
    {"penalty": 0}, {"penalty": -1}, {"penalty": np.nan}, {"penalty": np.inf},
    {"max_iter": 0}, {"max_iter": 1.5}, {"max_iter": True},
    {"tol": 0}, {"tol": np.nan}, {"tol": -1},
])
def test_invalid_solver_parameters_fail_explicitly(parameters):
    with pytest.raises(ValueError):
        _fit(_problem(), **parameters)


def test_nonfinite_included_factor_design_is_rejected():
    problem = _problem()
    problem.x[0, 0] = np.nan
    with pytest.raises(ValueError, match="(?i)(finite|design)"):
        _fit(problem)


def test_max_iter_exhaustion_raises_without_usable_ols_coefficients():
    problem = _problem(p=25)
    problem.x = problem.orthogonal @ problem.rng.normal(size=(25, 25))
    problem.y = problem.controls @ problem.gamma + problem.x @ problem.beta
    with pytest.raises(RuntimeError, match="(?i)converg") as error:
        _fit(problem, penalty=0.001, max_iter=1, tol=1e-14)
    assert error.value.details["status"] == "not_converged"
    assert error.value.details["factor_returns"] is None
    assert error.value.details["control_returns"] is None


def test_a_convergence_warning_is_a_failure_even_if_coefficients_are_optimal(monkeypatch):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import Lasso

    real_fit = Lasso.fit

    def warned_fit(self, *args, **kwargs):
        result = real_fit(self, *args, **kwargs)
        warnings.warn("injected convergence warning", ConvergenceWarning)
        return result

    monkeypatch.setattr(Lasso, "fit", warned_fit)
    with pytest.raises(RuntimeError, match="(?i)converg") as error:
        _fit(_problem())
    assert error.value.details["convergence_warnings"]
    assert error.value.details["factor_returns"] is None


def test_independent_kkt_and_dual_check_rejects_a_silent_bad_solver(monkeypatch):
    from sklearn.linear_model import Lasso

    def silently_bad_fit(self, x, y, **kwargs):
        self.coef_ = np.zeros(x.shape[1])
        self.n_iter_ = 1
        self.dual_gap_ = 0.0  # A misleading solver-reported diagnostic.
        return self

    monkeypatch.setattr(Lasso, "fit", silently_bad_fit)
    with pytest.raises(RuntimeError, match="(?i)converg") as error:
        _fit(_problem())
    assert error.value.details["kkt_violation"] > error.value.details["kkt_tolerance"]
    assert error.value.details["duality_gap"] > error.value.details["duality_gap_tolerance"]
    assert error.value.details["factor_returns"] is None


@pytest.mark.parametrize("failed_check", ["kkt", "duality_gap"])
def test_either_independent_optimality_check_can_reject_without_a_warning(monkeypatch, failed_check):
    from sklearn.linear_model import Lasso

    problem = _problem(p=4)
    if failed_check == "kkt":
        problem.beta = np.array([0.051, 0.2, -0.3, 0.4])
        penalty, perturbation = 0.05, 2e-8
    else:
        problem.beta = np.array([0.02, 0.0, 0.0, 0.0])
        penalty, perturbation = 0.01, 5e-9
    problem.y = problem.controls @ problem.gamma + problem.x @ problem.beta
    real_fit = Lasso.fit

    def slightly_inexact_fit(self, *args, **kwargs):
        result = real_fit(self, *args, **kwargs)
        self.coef_[0] += perturbation
        self.dual_gap_ = 0.0
        return result

    monkeypatch.setattr(Lasso, "fit", slightly_inexact_fit)
    with pytest.raises(RuntimeError, match="(?i)converg") as error:
        _fit(problem, penalty=penalty)
    details = error.value.details
    assert not details["convergence_warnings"]
    kkt_failed = details["kkt_violation"] > details["kkt_tolerance"]
    gap_failed = (details["duality_gap"] > details["duality_gap_tolerance"]
                  + details["duality_gap_roundoff"])
    assert (kkt_failed, gap_failed) == ((True, False) if failed_check == "kkt" else (False, True))
    assert details["factor_returns"] is None and details["control_returns"] is None


def _run_lasso(fixture, output=None, **parameters):
    parameters = {"penalty": 0.0005, **parameters}
    return step2.step2_lasso(fixture.exposures, output or fixture.returns, **parameters)


def test_lasso_stage_preserves_contract_and_original_steps_three_four_consume_it(tiny_project):
    fixture = tiny_project
    _step1(fixture, max_periods=3)
    _run_lasso(fixture)
    pipeline.step3_predict_alpha(fixture.exposures, fixture.returns, fixture.alpha, window=3)
    pipeline.step4_weights(fixture.exposures, fixture.alpha, fixture.weights, max_weight=0.02)
    source, result = store.open_stage(fixture.exposures), store.open_stage(fixture.returns)
    context = source.read_npz("context.npz")
    manifest = result.manifest
    assert manifest["stage"] == "factor_returns" and manifest["complete"]
    assert manifest["upstream"]["exposures"] == source.manifest["fingerprint"]
    assert manifest["extra"]["method"] == "lasso"
    assert manifest["extra"]["factor_names"] == fixture.factors
    assert manifest["extra"]["control_order"] == [
        "intercept", "industry_1", "industry_2", *model.STYLE_NAMES]
    records = _rows(fixture.returns / "factor_return_dates.csv")
    diagnostics = _rows(fixture.returns / "regression_diagnostics.csv")
    factors = result.read_npy("factor_returns.npy")
    controls = result.read_npy("control_returns.npy")
    assert len(records) == len(diagnostics) == len(context["indices"])
    assert factors.shape == (len(records), len(fixture.factors))
    assert controls.shape == (len(records), 1 + 2 + len(model.STYLE_NAMES))
    assert [row["date"] for row in records] == [row["date"] for row in diagnostics]
    assert {"penalty", "n_iter", "nonzero_count", "duality_gap", "kkt_violation", "status"} <= set(diagnostics[0])
    forward = build_forward_returns(fixture.panel, model.HOLDING_DAYS, dates=fixture.dates)
    successful = [i for i, row in enumerate(diagnostics) if row["status"] == "ok"]
    assert len(successful) >= 3
    for position in set(range(len(records))) - set(successful):
        assert np.isnan(factors[position]).all() and np.isnan(controls[position]).all()
    for position in (successful[0], successful[len(successful) // 2], successful[-1]):
        row = records[position]
        t = int(row["index"])
        assert row["label_end_date"] == str(fixture.days[t + model.HOLDING_DAYS])
        sample = source.read_npz(f"exposures/{row['date']}.npz")
        packed = result.read_npz(f"regressions/{row['date']}.npz")
        np.testing.assert_array_equal(packed["factor_returns"], factors[position])
        np.testing.assert_array_equal(packed["control_returns"], controls[position])
        valid = sample["base"] & np.isfinite(forward[t])
        control_design = np.column_stack([
            np.ones(int(valid.sum())), context["dummy"][valid], sample["styles"][valid]])
        fit = {"status": str(packed["status"]), "factor_returns": factors[position],
               "control_returns": controls[position], "nonzero_count": int(packed["nonzero_count"]),
               "objective": float(packed["objective"])}
        _assert_joint_kkt(sample["exposure"][valid], control_design, forward[t, valid], fit, 0.0005)
    alpha_manifest, weights_manifest = store.load_stage(fixture.alpha), store.load_stage(fixture.weights)
    assert alpha_manifest["upstream"]["factor_returns"] == manifest["fingerprint"]
    assert alpha_manifest["complete"] and weights_manifest["complete"]
    assert len(_rows(fixture.weights / "schedules.csv")) == 3
    assert _rows(fixture.weights / "weights.csv")
    assert fixture.loaded == fixture.factors


def test_completed_lasso_reuses_cache_and_rejects_parameter_or_upstream_changes(tiny_project):
    fixture = tiny_project
    _step1(fixture)
    _run_lasso(fixture)
    original = (fixture.returns / "manifest.json").read_bytes()
    calls = _count_kernel_calls(lasso.fit_lasso_factor_return_details, lambda: _run_lasso(fixture))
    assert calls == 0
    for changed in ({"penalty": 0.001}, {"max_iter": 12345}, {"tol": 1e-7}):
        with pytest.raises(store.StoreError, match="(?i)(identity|mismatch|different|upstream)"):
            _run_lasso(fixture, resume=True, **changed)
        assert (fixture.returns / "manifest.json").read_bytes() == original
    other = fixture.root / "other-exposures"
    _step1(fixture, other, start="2021-01-05")
    with pytest.raises(store.StoreError, match="(?i)(identity|mismatch|upstream)"):
        step2.step2_lasso(other, fixture.returns, penalty=0.0005, resume=True)
    with pytest.raises(ValueError, match="(?i)(exposure|上游|同一批|混用)"):
        pipeline.step3_predict_alpha(other, fixture.returns, fixture.root / "wrong-alpha", window=3)
    assert (fixture.returns / "manifest.json").read_bytes() == original


def test_stage_never_commits_a_nonconverged_result_and_can_resume(tiny_project, monkeypatch):
    from sklearn.linear_model import Lasso

    fixture = tiny_project
    _step1(fixture)

    def silently_bad_fit(self, x, y, **kwargs):
        self.coef_ = np.zeros(x.shape[1])
        self.n_iter_ = 1
        self.dual_gap_ = 0.0
        return self

    with monkeypatch.context() as injected:
        injected.setattr(Lasso, "fit", silently_bad_fit)
        with pytest.raises(RuntimeError, match="(?i)converg"):
            _run_lasso(fixture)
    partial = json.loads((fixture.returns / "manifest.json").read_text(encoding="utf-8"))
    assert partial["complete"] is False
    assert "factor_returns.npy" not in partial["files"]
    partial_state = store.begin_stage(fixture.returns, "factor_returns", partial["identity"],
                                      resume=True, upstream=partial["upstream"])
    # Early history has no valid style exposure; those explicit missing rows can
    # be cached before the first actual fit. A failed fit must add no finite row.
    for name in partial["files"]:
        if name.startswith("regressions/"):
            packed = partial_state.read_npz(name)
            assert str(packed["status"]) != "ok"
            assert np.isnan(packed["factor_returns"]).all()
            assert np.isnan(packed["control_returns"]).all()
    _run_lasso(fixture, resume=True)
    assert store.load_stage(fixture.returns)["complete"]


def test_interrupted_lasso_resumes_without_refitting_committed_dates(tiny_project):
    fixture = tiny_project
    _step1(fixture)
    seen = 0

    def interrupt_second_fit(frame):
        nonlocal seen
        seen += 1
        if seen == 2:
            raise RuntimeError("simulated Lasso interruption")

    with pytest.raises(RuntimeError, match="simulated Lasso interruption"):
        _count_kernel_calls(lasso.fit_lasso_factor_return_details,
                            lambda: _run_lasso(fixture), on_call=interrupt_second_fit)
    partial = json.loads((fixture.returns / "manifest.json").read_text(encoding="utf-8"))
    assert partial["complete"] is False
    completed_dates = sum(name.startswith("regressions/") for name in partial["files"])
    source = store.open_stage(fixture.exposures)
    expected_fit_dates = {
        row["date"] for row in _rows(fixture.exposures / "dates.csv")
        if bool(source.read_npz(f"exposures/{row['date']}.npz")["exposure_valid"])
    }
    cached_fit_dates = expected_fit_dates & {
        Path(name).stem for name in partial["files"] if name.startswith("regressions/")
    }
    assert len(cached_fit_dates) == 1 and completed_dates >= 1
    committed = {
        entry["path"]: (entry["sha256"], (fixture.returns / entry["path"]).stat().st_mtime_ns)
        for descriptor in partial["files"].values() for entry in descriptor["files"]
    }
    with pytest.raises(store.StoreError, match="(?i)(incomplete|resume)"):
        pipeline.step3_predict_alpha(fixture.exposures, fixture.returns, fixture.alpha, window=3)
    with pytest.raises(store.StoreError, match="(?i)(partial|resume)"):
        _run_lasso(fixture)
    refitted = _count_kernel_calls(lasso.fit_lasso_factor_return_details,
                                   lambda: _run_lasso(fixture, resume=True))
    assert refitted == len(expected_fit_dates) - len(cached_fit_dates)
    for name, (digest, mtime) in committed.items():
        path = fixture.returns / name
        assert store.sha256_file(path) == digest
        assert path.stat().st_mtime_ns == mtime
    assert store.load_stage(fixture.returns)["complete"]
    fresh = fixture.root / "fresh-lasso"
    _run_lasso(fixture, fresh)
    for filename in ("factor_returns.npy", "control_returns.npy"):
        np.testing.assert_array_equal(store.read_npy(fixture.returns, filename),
                                       store.read_npy(fresh, filename))
    assert _rows(fixture.returns / "regression_diagnostics.csv") == _rows(fresh / "regression_diagnostics.csv")
