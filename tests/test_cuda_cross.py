"""GPU parity for ranks, selected regressions, and real daily Rank IC."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
cp = pytest.importorskip("cupy")
try:
    if cp.cuda.runtime.getDeviceCount() < 1:
        pytest.skip("CUDA device unavailable", allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip("CUDA runtime unavailable", allow_module_level=True)

from src.cuda import cross_section as gpu
from src.cuda import special as gpu_special
from src.data.panel_utils import daily_rank_ic
from src.lib import cross_section as cpu
from src.lib import special as cpu_special


@pytest.mark.parametrize("shape", [(75, 41), (3, 2051), (0, 5), (5, 0)])
def test_cuda_rank_ties_and_missing_across_batches(shape):
    rng = np.random.default_rng(20261020)
    values = rng.integers(-10, 11, size=shape).astype(float)
    if values.size:
        values[rng.random(shape) < .15] = np.nan
        values[rng.random(shape) < .05] = np.inf
        values[rng.random(shape) < .05] = -np.inf
        values[0] = np.nan
        values[1] = 7
        values[2] = np.nan
        values[2, 0] = 3
    original = values.copy()
    actual = gpu.RANK(cp.asarray(values))
    assert actual.dtype == cp.float64
    np.testing.assert_allclose(cp.asnumpy(actual), cpu.RANK(values), equal_nan=True,
                               atol=0, rtol=0)
    np.testing.assert_array_equal(values, original)


@pytest.mark.parametrize("name", ["REGBETA", "REGRESI"])
@pytest.mark.parametrize("x_mode", ["matrix", "history", "template"])
@pytest.mark.parametrize("selection_mode", [None, "matrix", "shared", "column"])
def test_cuda_regression_matches_complete_window_cpu(name, x_mode, selection_mode):
    rng = np.random.default_rng(42)
    times, stocks, n = 27, 5, 5
    values = rng.normal(size=(times, stocks))
    values[3, 0] = np.nan
    values[8, 1] = np.inf
    if x_mode == "matrix":
        x = rng.normal(size=values.shape)
        x[9:14, 2] = .1
        x[17, 3] = -np.inf
    elif x_mode == "history":
        x = rng.normal(size=times)
        x[13] = np.nan
    else:
        x = np.arange(1., n + 1)
    selection = None
    if selection_mode:
        selection = rng.integers(0, 2, size=values.shape).astype(float)
        selection[:, 4] = 0
        selection[7, 2] = np.nan
        selection[12, 1] = np.inf
        if selection_mode in ("shared", "column"):
            selection = selection[:, 0]
            selection[7] = np.nan
            if selection_mode == "column":
                selection = selection[:, None]
    original_values, original_x = values.copy(), x.copy()
    expected = getattr(cpu, name)(values, x, n, selection=selection)
    actual = getattr(gpu, name)(cp.asarray(values), cp.asarray(x), np.int64(n),
                                selection=selection)
    np.testing.assert_allclose(cp.asnumpy(actual), expected, equal_nan=True,
                               atol=2e-12, rtol=2e-12)
    np.testing.assert_array_equal(values, original_values)
    np.testing.assert_array_equal(x, original_x)


@pytest.mark.parametrize("name", ["REGBETA", "REGRESI"])
def test_cuda_regression_excluded_missing_and_undefined_slope(name):
    x = np.tile(np.arange(1., 13.)[:, None], (1, 4))
    values = 2 * x + 5
    selected = np.tile(np.array([1., 0., 1., 0.] * 3)[:, None], (1, 4))
    values[1] = np.nan
    x[3] = np.inf
    values[6, 1] = np.nan
    selected[5, 2] = np.nan
    selected[:, 3] = 0
    selected[10, 3] = 1
    expected = getattr(cpu, name)(values, x, 4, selection=selected)
    actual = getattr(gpu, name)(values, x, 4, selection=selected)
    np.testing.assert_allclose(cp.asnumpy(actual), expected, equal_nan=True,
                               atol=1e-12, rtol=1e-12)
    assert cp.asnumpy(getattr(gpu, name)(values, np.ones(4) * .1, 4)).shape == values.shape
    assert np.isnan(cp.asnumpy(getattr(gpu, name)(values, np.ones(4) * .1, 4))).all()


def test_cuda_daily_ic_uses_common_finite_stocks_and_handles_ties():
    rng = np.random.default_rng(16)
    factors = rng.integers(-5, 6, size=(77, 41)).astype(float)
    returns = rng.integers(-9, 10, size=factors.shape).astype(float)
    factors[rng.random(factors.shape) < .1] = np.nan
    returns[rng.random(factors.shape) < .1] = np.inf
    factors[0] = np.nan
    factors[1] = 1
    returns[2] = 2
    factors[3, :25] = np.nan
    factors[4] = np.nan
    factors[4, 0] = 1
    for threshold in (2, 20, 41):
        actual = cp.asnumpy(gpu.daily_rank_ic_cuda(factors, returns, threshold))
        expected = daily_rank_ic(factors, returns, threshold)
        np.testing.assert_allclose(actual, expected, equal_nan=True, atol=1e-12, rtol=1e-12)
    for invalid in (1, 0, True, 2.5):
        with pytest.raises(ValueError):
            gpu.daily_rank_ic_cuda(factors, returns, invalid)


@pytest.mark.parametrize("count", [4, 5, 8, 12, 20, 24, 32])
def test_cuda_zero_ic_is_exact_zero_so_win_count_does_not_change(count):
    rng = np.random.default_rng(count)
    factors = rng.integers(0, 5, size=(80, count + 7)).astype(float)
    returns = rng.integers(0, 5, size=factors.shape).astype(float)
    factors[rng.random(factors.shape) < .1] = np.nan
    returns[rng.random(factors.shape) < .1] = np.inf
    # Two exact orthogonal rank constructions: no ties (5) and ties (4k).
    for row in (0, 32, 64):
        factors[row] = np.nan
        returns[row] = np.nan
        if count == 5:
            factors[row, :count] = [1, 2, 3, 4, 5]
            returns[row, :count] = [1, 5, 4, 3, 2]
        else:
            factors[row, :count] = np.tile([1, 1, 2, 2], count // 4)
            returns[row, :count] = np.tile([1, 2, 2, 1], count // 4)
        # Additional observations present only on one side must be excluded.
        factors[row, count] = 100
        returns[row, count + 1] = -100
    expected = daily_rank_ic(factors, returns, 2)
    actual = cp.asnumpy(gpu.daily_rank_ic_cuda(factors, returns, 2))
    assert np.count_nonzero(expected == 0) >= 3
    np.testing.assert_array_equal(actual[expected == 0], 0)
    np.testing.assert_array_equal(np.sign(actual), np.sign(expected))
    assert np.count_nonzero(actual > 0) == np.count_nonzero(expected > 0)
    assert np.count_nonzero(actual < 0) == np.count_nonzero(expected < 0)
    np.testing.assert_allclose(actual, expected, equal_nan=True, atol=1e-14, rtol=1e-14)


@pytest.mark.parametrize("name", ["DTM", "DBM"])
def test_cuda_special_branch_missing_matches_cpu(name):
    rng = np.random.default_rng(10)
    opening = rng.normal(10, 1, size=(19, 5))
    high, low = opening + 1, opening - 1
    opening[3, 0] = np.nan
    opening[5, 1] = np.inf
    opening[7, 2] = -np.inf
    high[10] = np.nan
    low[12] = np.inf
    unused_close = np.full_like(opening, np.nan)
    inputs = (opening, high, low, unused_close, 20)
    np.testing.assert_allclose(cp.asnumpy(getattr(gpu_special, name)(*inputs)),
                               getattr(cpu_special, name)(*inputs), equal_nan=True,
                               atol=0, rtol=0)


@pytest.mark.parametrize("init", [None, np.inf, 0, [0, -np.inf, 2]])
def test_cuda_self_preserves_true_lag_and_initial_missing(init):
    values = np.array([[1., np.nan, np.inf], [-np.inf, 3, 5], [7, 8, 9]])
    np.testing.assert_allclose(cp.asnumpy(gpu_special.SELF(values, 0, init)),
                               cpu_special.SELF(values, 0, init), equal_nan=True)


def test_cuda_regression_rejects_cpu_invalid_shapes_and_windows():
    values = np.ones((4, 2))
    for name in ("REGBETA", "REGRESI"):
        operator = getattr(gpu, name)
        for invalid in (1, 0, -1, 2.5, True):
            with pytest.raises(ValueError):
                operator(values, np.arange(4), invalid)
        for x in (1, np.ones(5), np.ones((4, 1)), np.ones((4, 2, 1))):
            with pytest.raises(ValueError):
                operator(values, x, 3)
        with pytest.raises(ValueError):
            operator(values, np.arange(4), 3, selection=np.ones(3))
