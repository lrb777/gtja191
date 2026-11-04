"""Conditional regression selects down days without hiding real missing data."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.factors.alpha_101_150 import alpha149


def market():
    rng=np.random.default_rng(149)
    r=rng.normal(0,.015,600)
    r[260:262]=[.01,.02]  # Adjacent, deliberately unselected days.
    r[280]=-.02
    bench=100*np.cumprod(1+r)
    stock=50*np.cumprod(1+.001+2*r)
    return np.tile(stock[:,None],(1,2)),np.tile(bench[:,None],(1,2))


def compute(close,benchmark):
    return alpha149(open=close,high=close,low=close,close=close,
                    vol=np.ones_like(close),amount=close,vwap=close,
                    benchmark_close=benchmark)


def test_down_day_selection_still_estimates_beta():
    close,benchmark=market()
    actual=compute(close,benchmark)
    assert np.isnan(actual[:252]).all()
    np.testing.assert_allclose(actual[252:],2,atol=1e-10)


def test_missing_unselected_observation_does_not_break_conditional_regression():
    close,benchmark=market()
    close[260,0]=np.nan
    actual=compute(close,benchmark)
    np.testing.assert_allclose(actual[252:],2,atol=1e-10)


def test_selected_missing_stock_return_invalidates_window_and_recovers():
    close,benchmark=market()
    close[280,0]=np.nan
    actual=compute(close,benchmark)
    assert np.isnan(actual[280:532,0]).all()
    np.testing.assert_allclose(actual[533:,0],2,atol=1e-10)
    np.testing.assert_allclose(actual[252:,1],2,atol=1e-10)


def test_unknown_selection_is_missing_instead_of_false():
    close,benchmark=market()
    benchmark[260,0]=np.nan
    actual=compute(close,benchmark)
    assert np.isnan(actual[260:513,0]).all()
    np.testing.assert_allclose(actual[513:,0],2,atol=1e-10)
    np.testing.assert_allclose(actual[252:,1],2,atol=1e-10)
