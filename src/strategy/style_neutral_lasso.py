# coding=utf-8
"""Lasso factor returns with unpenalized legacy industry/style controls.

This estimator consumes the saved Step 1 exposures without changing their
units.  On the finite-return sample it projects both returns and exposures off
the control design, solves ``||y_res - Z_res beta||^2 / (2*n) + penalty*|beta|_1``,
then recovers the unpenalized controls from ``y - Z beta`` by least squares.
There is no second standardization, positivity constraint, or sum constraint.

Importing this module neither imports scikit-learn nor runs a pipeline.
"""
from __future__ import annotations

from numbers import Integral
import warnings

import numpy as np

from .style_neutral_model import _design


class LassoConvergenceError(RuntimeError):
    """A failed solve, with diagnostics but no publishable coefficient arrays."""

    def __init__(self, message, details):
        super().__init__(message)
        self.details = details


def _diagnostics(x, y, beta, penalty):
    """Return primal/dual objectives and the coordinatewise KKT residual.

    The dual candidate is a scaled residual, so it satisfies
    ``||X.T @ theta||_inf <= penalty``.  All objectives use the same ``1/n``
    convention as sklearn's Lasso rather than its internal unnormalized form.
    """
    n = len(y)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        residual = y - x @ beta
        correlation = x.T @ residual / n
        max_correlation = float(np.max(np.abs(correlation), initial=0.0))
        scale = min(1.0, penalty / max_correlation) if max_correlation else 1.0
        theta = (scale / n) * residual
        primal = float(0.5 * np.dot(residual, residual) / n
                       + penalty * np.sum(np.abs(beta)))
        dual = float(np.dot(y, theta) - 0.5 * n * np.dot(theta, theta))
        gap = primal - dual
        active = beta != 0.0
        kkt = np.maximum(np.abs(correlation) - penalty, 0.0)
        kkt[active] = np.abs(correlation[active] - penalty * np.sign(beta[active]))
        kkt_violation = float(np.max(kkt, initial=0.0))
    # A negative gap beyond rounding error signals an invalid diagnostic.
    roundoff = 64.0 * np.finfo(np.float64).eps * max(abs(primal), abs(dual),
                                                     np.finfo(np.float64).tiny)
    if not np.isfinite([primal, dual, gap, kkt_violation]).all() or gap < -roundoff:
        raise RuntimeError("Lasso produced non-finite or inconsistent optimality diagnostics")
    return {
        "objective": primal,
        "dual_objective": dual,
        "duality_gap": float(max(gap, 0.0)),
        "kkt_violation": kkt_violation,
        "duality_gap_roundoff": float(roundoff),
    }


def fit_lasso_factor_return_details(
    exposure, base, forward, t, style_z, dummy, *, penalty,
    max_iter=10000, tol=1e-8,
):
    """Estimate factor returns while leaving all legacy controls unpenalized.

    ``penalty`` is strictly positive and applies only to factor coefficients.
    The returned mapping includes the legacy ``fit_factor_return_details``
    keys.  ``rank``, ``singular_values`` and ``condition_number`` describe the
    original full ``[controls, exposure]`` design, including any collinearity;
    they do not describe an OLS refit of the selected factors.  Factor returns
    are the shrunken Lasso coefficients, including exact zeros.

    Fewer than 50 finite-return observations produce status
    ``too_few_observations`` with coefficient arrays set to ``None``.  Invalid
    inputs raise ``ValueError``; numerical failures raise ``RuntimeError``.
    A convergence warning or failed independent dual-gap/KKT check raises
    ``LassoConvergenceError`` rather than returning usable factor returns.
    """
    try:
        penalty = float(penalty)
        tol = float(tol)
    except (TypeError, ValueError) as exc:
        raise ValueError("Lasso penalty and tol must be finite positive numbers") from exc
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("Lasso penalty must be finite and strictly positive")
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("Lasso tol must be finite and strictly positive")
    if not isinstance(max_iter, Integral) or isinstance(max_iter, bool) or max_iter < 1:
        raise ValueError("Lasso max_iter must be a positive integer")
    if not isinstance(t, Integral) or isinstance(t, bool) or t < 0:
        raise ValueError("Lasso t must be a nonnegative integer")

    base = np.asarray(base, dtype=bool)
    exposure = np.asarray(exposure)
    style_z = np.asarray(style_z)
    dummy = np.asarray(dummy)
    if base.ndim != 1 or exposure.ndim != 2 or exposure.shape[0] != base.size:
        raise ValueError("Lasso base/exposure must have shapes (stocks,) and (stocks, factors)")
    if (style_z.ndim != 3 or style_z.shape[2] != base.size
            or t >= style_z.shape[1]):
        raise ValueError("Lasso style_z must have shape (styles, dates, stocks) containing t")
    if dummy.ndim != 2 or dummy.shape[0] != base.size:
        raise ValueError("Lasso dummy must have shape (stocks, industry_controls)")
    try:
        returns = np.asarray(forward[t], dtype=np.float64)
    except (IndexError, TypeError, ValueError) as exc:
        raise ValueError("Lasso forward must contain a numeric return row at t") from exc
    if returns.ndim != 1 or returns.size != base.size:
        raise ValueError("Lasso forward[t] must have shape (stocks,)")

    valid = base & np.isfinite(returns)
    n = int(valid.sum())
    details = {
        "factor_returns": None,
        "control_returns": None,
        "valid_count": n,
        "rank": None,
        "singular_values": None,
        "condition_number": None,
        "max_abs_coefficient": None,
        "status": "too_few_observations",
        "n_iter": None,
        "nonzero_count": None,
        "effective_factor_count": None,
        "control_rank": None,
        "duality_gap": None,
        "sklearn_dual_gap": None,
        "kkt_violation": None,
        "objective": None,
        "penalty": penalty,
        "max_iter": int(max_iter),
        "tol": tol,
        "solver": "sklearn.linear_model.Lasso",
    }
    if n < 50:
        return details

    try:
        controls = np.asarray(_design(style_z, dummy, valid, t), dtype=np.float64)
        x = np.asarray(exposure[valid], dtype=np.float64)
    except (TypeError, ValueError, IndexError) as exc:
        raise ValueError("Lasso failed to build the numeric daily regression design") from exc
    y = returns[valid]
    if not np.isfinite(controls).all() or not np.isfinite(x).all():
        raise ValueError(f"Lasso non-finite regression design at t={t}")

    try:
        # Joint projection uses exactly the return-valid sample for y and Z.
        projection, _, control_rank, _ = np.linalg.lstsq(
            controls, np.column_stack([y, x]), rcond=None,
        )
        residualized = np.column_stack([y, x]) - controls @ projection
        singular = np.linalg.svd(np.column_stack([controls, x]), compute_uv=False)
    except np.linalg.LinAlgError as exc:
        raise RuntimeError(f"Lasso control projection/design SVD failed at t={t}") from exc
    if not np.isfinite(residualized).all() or not np.isfinite(singular).all():
        raise RuntimeError(f"Lasso control projection/design diagnostics are non-finite at t={t}")
    rank_cutoff = (np.finfo(np.float64).eps
                   * max(n, controls.shape[1] + x.shape[1]) * singular[0])
    details.update({
        "rank": int(np.count_nonzero(singular > rank_cutoff)),
        "singular_values": singular,
        "condition_number": float(singular[0] / singular[-1]) if singular[-1] > 0 else float("inf"),
        "control_rank": int(control_rank),
    })
    yr = residualized[:, 0]
    xr = np.asfortranarray(residualized[:, 1:])
    beta = np.zeros(x.shape[1], dtype=np.float64)

    # Pure control-span columns are numerically zero after projection.  Do not
    # amplify projection roundoff into enormous coefficients for such columns.
    original_norm = np.linalg.norm(x, axis=0)
    residual_norm = np.linalg.norm(xr, axis=0)
    zero_threshold = (np.finfo(np.float64).eps * max(controls.shape)
                      * original_norm)
    effective = residual_norm > zero_threshold
    details["effective_factor_count"] = int(effective.sum())
    details["factor_projection_zero_threshold"] = zero_threshold
    initial_correlation = xr.T @ yr / n
    max_initial_correlation = float(np.max(np.abs(initial_correlation), initial=0.0))
    y_scale = float(np.dot(yr, yr) / n)
    if not np.isfinite([max_initial_correlation, y_scale]).all():
        raise RuntimeError(f"Lasso residualized scale is non-finite at t={t}")

    convergence_warnings = []
    n_iter = 0
    sklearn_gap = 0.0
    if effective.any() and max_initial_correlation > penalty:
        try:
            from sklearn.exceptions import ConvergenceWarning
            from sklearn.linear_model import Lasso
        except ImportError as exc:
            raise RuntimeError("Lasso requires scikit-learn; use the prepared project environment") from exc
        estimator = Lasso(
            alpha=penalty, fit_intercept=False, max_iter=int(max_iter), tol=tol,
            selection="cyclic", positive=False, copy_X=True,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            try:
                estimator.fit(np.asfortranarray(xr[:, effective]), yr)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                raise RuntimeError(f"Lasso solver failed at t={t}: {exc}") from exc
        convergence_warnings = [str(w.message) for w in caught
                                if issubclass(w.category, ConvergenceWarning)]
        for warning in caught:
            if not issubclass(warning.category, ConvergenceWarning):
                warnings.warn(warning.message, warning.category, stacklevel=2)
        beta[effective] = estimator.coef_
        n_iter = int(estimator.n_iter_)
        sklearn_gap = float(estimator.dual_gap_)
    if not np.isfinite(beta).all() or not np.isfinite(sklearn_gap):
        raise RuntimeError(f"Lasso returned non-finite coefficients/duality gap at t={t}")

    try:
        diagnostics = _diagnostics(xr, yr, beta, penalty)
    except (FloatingPointError, RuntimeError) as exc:
        raise RuntimeError(f"Lasso optimality diagnostics failed at t={t}: {exc}") from exc
    gap_tolerance = tol * y_scale
    kkt_tolerance = tol * max(1.0, penalty, max_initial_correlation)
    details.update(diagnostics)
    details.update({
        "n_iter": n_iter,
        "nonzero_count": int(np.count_nonzero(beta)),
        "sklearn_dual_gap": sklearn_gap,
        "duality_gap_tolerance": gap_tolerance,
        "kkt_tolerance": kkt_tolerance,
        "convergence_warnings": convergence_warnings,
    })
    if (convergence_warnings
            or diagnostics["duality_gap"] > gap_tolerance + diagnostics["duality_gap_roundoff"]
            or diagnostics["kkt_violation"] > kkt_tolerance):
        details["status"] = "not_converged"
        raise LassoConvergenceError(
            f"Lasso not converged at t={t}: n_iter={n_iter}/{max_iter}, "
            f"duality_gap={diagnostics['duality_gap']:.6g} (tol={gap_tolerance:.6g}), "
            f"kkt_violation={diagnostics['kkt_violation']:.6g} "
            f"(tol={kkt_tolerance:.6g}), warnings={convergence_warnings}",
            details,
        )

    try:
        control_beta = np.linalg.lstsq(controls, y - x @ beta, rcond=None)[0]
    except np.linalg.LinAlgError as exc:
        raise RuntimeError(f"Lasso unpenalized control recovery failed at t={t}") from exc
    if not np.isfinite(control_beta).all():
        raise RuntimeError(f"Lasso recovered non-finite control coefficients at t={t}")
    all_beta = np.concatenate([control_beta, beta])
    details.update({
        "factor_returns": beta,
        "control_returns": control_beta,
        "max_abs_coefficient": float(np.max(np.abs(all_beta))),
        "status": "ok",
    })
    return details
