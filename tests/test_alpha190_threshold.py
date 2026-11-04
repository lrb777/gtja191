"""Check the confirmed price-ratio threshold without resolving report ambiguities."""
import numpy as np
import pytest

from src.factors.alpha_151_191 import alpha190


def arguments(close):
    return dict(open=None, high=None, low=None, close=close, vol=None, amount=None, vwap=None)


def reference(close):
    """Independent window calculation for the existing symmetric candidate."""
    close = np.asarray(close)
    result = np.full_like(close, np.nan)
    for t in range(38, len(close)):
        for stock in range(close.shape[1]):
            current = close[t-19:t+1, stock]
            previous = close[t-20:t, stock]
            lag19 = close[t-38:t-18, stock]
            if not all(np.isfinite(a).all() and (a > 0).all() for a in (current, previous, lag19)):
                continue
            daily = current / previous - 1
            threshold = (current / lag19) ** (1/20) - 1
            deviation = daily - threshold
            up, down = daily > threshold, daily < threshold
            numerator = (up.sum() - 1) * np.sum(deviation[down] ** 2)
            denominator = down.sum() * np.sum(deviation[up] ** 2)
            if numerator > 0 and denominator > 0:
                result[t, stock] = np.log(numerator / denominator)
    return result


def prices(days=140):
    t = np.arange(days, dtype=float)[:, None]
    return np.array([20., 5., 100.])[None, :] * np.exp(.01 * np.sin(.9 * t + np.arange(3)))


def test_threshold_matches_price_return_ratio_and_full_window():
    close = prices()
    actual = alpha190(**arguments(close))
    expected = reference(close)
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    np.testing.assert_allclose(actual, expected, equal_nan=True, rtol=1e-11, atol=1e-11)
    assert np.isnan(actual[:38]).all()
    assert np.isfinite(actual[38:]).all()


def test_price_units_cannot_change_the_factor():
    close = prices()
    expected = alpha190(**arguments(close))
    for scale in (.05, 100.):
        actual = alpha190(**arguments(close * scale))
        np.testing.assert_allclose(actual, expected, equal_nan=True, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize('missing', [np.nan, np.inf, -np.inf])
def test_unknown_conditions_invalidate_full_windows_and_recover(missing):
    close = prices()
    close[60, 0] = missing
    actual = alpha190(**arguments(close))
    expected = reference(close)
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    np.testing.assert_allclose(actual, expected, equal_nan=True, rtol=1e-10, atol=1e-10)
    assert np.isnan(actual[60:99, 0]).all()
    assert np.isfinite(actual[99:, 0]).all()


def test_undefined_constant_series_stays_missing():
    assert np.isnan(alpha190(**arguments(np.full((100, 3), 20.)))).all()


def test_corrected_threshold_agrees_on_cpu_and_cuda():
    pytest.importorskip('cupy')
    from src.execution import ComputingBackend
    try:
        cuda = ComputingBackend('cuda')
    except RuntimeError as exc:
        pytest.skip(str(exc))
    close = prices()
    close[60, 0] = np.nan
    expected = alpha190(**arguments(close))
    actual = cuda.factor(alpha190, arguments(close))
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    np.testing.assert_allclose(actual, expected, equal_nan=True, rtol=1e-12, atol=1e-12)
