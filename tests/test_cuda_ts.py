"""CUDA parity checks: small synthetic arrays only, never production panels."""
import numpy as np
import pytest

cp = pytest.importorskip('cupy')
try:
    if cp.cuda.runtime.getDeviceCount() < 1:
        pytest.skip('No CUDA device available', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('No usable CUDA driver available', allow_module_level=True)

from src.lib import ts_operators as cpu
from src.cuda import ts_operators as gpu


def assert_parity(name, *args, **kwargs):
    with np.errstate(all='ignore'):
        expected = getattr(cpu, name)(*args, **kwargs)
        actual = cp.asnumpy(getattr(gpu, name)(*args, **kwargs))
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=2e-11,
                               equal_nan=True)
    return actual


@pytest.fixture
def values():
    rng = np.random.default_rng(20261020)
    x = rng.normal(size=(45, 9))
    x[5, 0], x[10, 1], x[20, 2] = np.nan, np.inf, -np.inf
    x[:, 3] = 0.1
    x[12:21, 4] = 2.0
    x[:, 5] = np.nan
    return x


@pytest.mark.parametrize('name', ['SUM', 'MEAN', 'STD', 'TSMAX', 'TSMIN',
    'MAX', 'MIN', 'TSRANK', 'WMA', 'DECAYLINEAR', 'PROD', 'HIGHDAY',
    'LOWDAY', 'SUMAC', 'COUNT', 'FILTER'])
@pytest.mark.parametrize('n', [1, 5, 45, 50])
def test_fixed_windows(values, name, n):
    assert_parity(name, values, n)


@pytest.mark.parametrize('name', ['CORR', 'COVIANCE'])
@pytest.mark.parametrize('n', [1, 2, 8, 50])
def test_paired_windows(values, name, n):
    other = values[::-1].copy() * 1.8 + 0.5
    other[30, 7] = np.nan
    assert_parity(name, values, other, n)


@pytest.mark.parametrize('name', ['STD', 'COVIANCE'])
@pytest.mark.parametrize('ddof', [0, 1, 5, 6])
def test_ddof(values, name, ddof):
    args = (values, values * 3, 5) if name == 'COVIANCE' else (values, 5)
    assert_parity(name, *args, ddof=ddof)


@pytest.mark.parametrize('name', ['DELTA', 'DELAY'])
@pytest.mark.parametrize('lag', [0, 1, 5, 50])
def test_lag(values, name, lag):
    assert_parity(name, values, lag)


@pytest.mark.parametrize('n,m', [(1, 1), (5, 1), (5, 5), (50, 3)])
def test_sma_resets(values, n, m):
    assert_parity('SMA', values, n, m)


@pytest.mark.parametrize('name', ['ABS', 'LOG', 'SIGN', 'SCALE'])
def test_unary(values, name):
    assert_parity(name, values)


def test_where_and_sumif_use_selected_branch(values):
    cond = np.ones_like(values)
    cond[2, 0], cond[5, 0], cond[10, 1] = np.nan, 0, 0
    assert_parity('WHERE', cond, values, 7.0)
    assert_parity('SUMIF', values, cond, 4)


@pytest.mark.parametrize('exponent', [0, 1, 0.5, -1, np.nan, np.inf])
def test_power(values, exponent):
    assert_parity('POWER', values, exponent)


def test_gpu_input_noncontiguous(values):
    for name in ['SUM', 'STD', 'TSRANK', 'SMA', 'FILTER', 'SCALE']:
        host = values[:, ::2]
        device = cp.asarray(values)[:, ::2]
        args = (5, 2) if name == 'SMA' else (() if name == 'SCALE' else (5,))
        with np.errstate(all='ignore'):
            expected = getattr(cpu, name)(host, *args)
        actual = cp.asnumpy(getattr(gpu, name)(device, *args))
        np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=2e-11,
                                   equal_nan=True)


def test_overflow_recovery_and_exact_constants():
    x = np.array([[1e308, 0.1], [1e308, 0.1], [1.0, 0.1],
                  [2.0, 0.1], [3.0, 0.1], [4.0, 0.1]])
    assert_parity('SUM', x, 2)
    assert_parity('STD', x, 2)
    assert_parity('CORR', x, x, 2)
    assert_parity('COVIANCE', x, x, 2)
    assert_parity('SMA', x, 2, 1)


def test_tie_day_uses_oldest_equal_extremum():
    x = np.array([[3.0], [3.0], [2.0], [1.0], [1.0]])
    assert_parity('HIGHDAY', x, 5)
    assert_parity('LOWDAY', x, 5)
    assert_parity('TSRANK', x, 5)


def test_corr_tiny_variation_and_signed_zero():
    tiny = np.array([[0.0], [1e-170], [2e-170]])
    assert_parity('CORR', tiny, tiny, 2)
    zeros = np.array([[-0.0], [0.0]])
    actual = assert_parity('SUM', zeros, 1)
    np.testing.assert_array_equal(np.signbit(actual), np.signbit(zeros))


def test_long_filter_interval_cannot_wrap_integer():
    x = np.ones((5, 1))
    assert_parity('FILTER', x, 2 ** 35)


@pytest.mark.parametrize('stocks', [1, 2, 9])
@pytest.mark.parametrize('mode', ['ordinary', 'cancellation', 'overflow'])
def test_sum_matches_cpu_prefix_and_repair_order_exactly(stocks, mode):
    rng = np.random.default_rng(44321)
    x = rng.normal(size=(310, stocks))
    if mode == 'cancellation':
        x[0, ::3] = 1e20
    elif mode == 'overflow':
        x[:2, 0] = 1e308
    x[40, -1] = np.nan
    for n in [2, 5, 8, 9, 20, 127, 128, 129, 252]:
        with np.errstate(all='ignore'):
            expected = cpu.SUM(x, n)
        actual = cp.asnumpy(gpu.SUM(x, n))
        # Thresholds and ranks must see the same values, including when a
        # prefix is huge or NumPy's repair takes the fast-axis pairwise path.
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('name', ['SUM', 'CORR', 'FILTER', 'SMA'])
@pytest.mark.parametrize('bad', [True, False, 0, -1, 1.5, np.nan])
def test_invalid_window(values, name, bad):
    args = (values, values, bad) if name == 'CORR' else (values, bad)
    if name == 'SMA':
        args += (1,)
    with pytest.raises(ValueError):
        getattr(gpu, name)(*args)


@pytest.mark.parametrize('name', ['DELTA', 'DELAY'])
@pytest.mark.parametrize('bad', [True, -1, 1.5])
def test_invalid_lag(values, name, bad):
    with pytest.raises(ValueError):
        getattr(gpu, name)(values, bad)


def test_input_unchanged(values):
    device = cp.asarray(values)
    before = device.copy()
    gpu.SUM(device, 5)
    cp.testing.assert_array_equal(device, before)


@pytest.mark.parametrize('shape', [(0, 3), (3, 0)])
def test_empty_panels(shape):
    x = np.empty(shape)
    for name in ['SUM', 'STD', 'SCALE', 'FILTER']:
        args = () if name == 'SCALE' else (2,)
        assert_parity(name, x, *args)
