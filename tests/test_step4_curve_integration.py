"""Verify the actual computation hands direct returns and dates to reporting."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


def test_main_saves_exact_period_returns_and_calls_benchmark_report(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location('step4_curve_integration',
                                                 root / 'scripts/step4_group_backtest.py')
    step4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(step4)
    days, stocks = 61, 103
    score = np.tile(np.arange(stocks, dtype=float), (days, 1))
    dates = pd.bdate_range('2021-01-04', periods=days).to_numpy()
    open_ = np.full((days, stocks), 100.)
    close = open_ * (1 + score / 10000.)
    valid = np.ones_like(score, dtype=bool)
    bench_open = np.broadcast_to((100 + np.arange(days))[:, None], score.shape).copy()
    bench_close = bench_open + .5
    processed = tmp_path / 'processed'
    processed.mkdir()
    np.savez(processed / 'panel.npz', panel_schema_version=np.array(2), close=close,
             quote_open=open_, quote_close=close, quote_valid=valid, ipo_eligible=valid,
             benchmark_open=bench_open, benchmark_close=bench_close)
    np.save(processed / 'dates.npy', dates)
    monkeypatch.setattr(step4, 'DATA_PROCESSED', processed)
    monkeypatch.setattr(step4, 'OUTPUT', tmp_path / 'output')
    monkeypatch.setattr(step4, 'REBALANCE_DAYS', 5)
    monkeypatch.setattr(step4, 'SELECTED_FACTORS', ['alpha42'])
    monkeypatch.setattr(step4, 'POSITIVE_IC', ['alpha42'])
    cache = SimpleNamespace(path=processed / 'neutral_cache',
                            metadata={'fingerprint': 'synthetic-neutral-cache'},
                            load_factor=lambda name: score.copy())
    monkeypatch.setattr(step4, 'open_neutral_cache', lambda *args, **kwargs: cache)
    monkeypatch.setattr(step4, 'get_alpha_func', lambda name: pytest.fail('Raw factor must not be recomputed'))
    captured = {}

    def export(results, report_dates, index_open, index_close, output, **kwargs):
        captured.update(results=results, dates=report_dates, open=index_open,
                        close=index_close, output=output, kwargs=kwargs)
        return {'status': 'verified_stub'}

    monkeypatch.setattr(step4, 'export_backtest_curves', export)
    step4.main()
    saved = json.loads((step4.OUTPUT / 'backtest_results.json').read_text(encoding='utf-8'))
    result = saved['alpha42']
    assert result['output_schema_version'] == 5
    assert result['holding_period_days'] == result['rebalance_days'] == 5
    assert result['factor_selection']['mode'] == 'fixed_list'
    assert result['factor_selection']['automatic_reselection'] is False
    assert result['factor_representation'] == 'industry_size_ols_residual'
    assert result['factor_cache']['fingerprint'] == 'synthetic-neutral-cache'
    returns = np.asarray(result['group_period_returns'])
    expected = np.array([np.mean(group / 10000.) for group in np.array_split(np.arange(stocks), 5)])
    assert returns.shape == (12, 5)
    np.testing.assert_allclose(returns, np.tile(expected, (12, 1)))
    np.testing.assert_allclose(np.cumprod(1 + returns, axis=0).T, result['group_cumret'])
    first = result['holding_periods'][0]
    assert first == {'period': 1, 'signal_date': '2021-01-04',
                     'entry_date': '2021-01-05', 'exit_date': '2021-01-11'}
    assert result['holding_periods'][-1]['exit_date'] == str(pd.Timestamp(dates[60]).date())
    assert captured['results'] == saved
    np.testing.assert_array_equal(captured['dates'], dates)
    np.testing.assert_array_equal(captured['open'], bench_open[:, 0])
    np.testing.assert_array_equal(captured['close'], bench_close[:, 0])
    assert captured['output'] == step4.OUTPUT
    assert captured['kwargs'] == {'horizon': 5, 'make_plots': True}


def test_actual_ten_day_main_uses_t_plus_one_open_to_t_plus_ten_close(
        tmp_path, monkeypatch):
    """Exercise the production ten-day default against raw-price arithmetic."""
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        'step4_ten_day_integration', root / 'scripts/step4_group_backtest.py')
    step4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(step4)
    monkeypatch.setattr(step4, 'REBALANCE_DAYS', 10)
    days, stocks = 121, 103
    day = np.arange(days, dtype=float)[:, None]
    stock = np.arange(stocks, dtype=float)[None, :]
    score = np.broadcast_to(stock, (days, stocks)).copy()
    # Both date and stock affect prices so a five-day exit, a signal-day
    # entry, or a different rebalance stride cannot pass this oracle.
    open_ = 100. + .11 * day + .01 * stock
    close = 100. + .20 * day + .04 * stock
    valid = np.ones_like(score, dtype=bool)
    dates = pd.bdate_range('2021-01-04', periods=days).to_numpy()
    bench_open = np.broadcast_to(100. + .15 * day, score.shape).copy()
    bench_close = bench_open + .07
    processed = tmp_path / 'processed'
    processed.mkdir()
    np.savez(processed / 'panel.npz', panel_schema_version=np.array(2), close=close,
             quote_open=open_, quote_close=close, quote_valid=valid, ipo_eligible=valid,
             benchmark_open=bench_open, benchmark_close=bench_close)
    np.save(processed / 'dates.npy', dates)
    monkeypatch.setattr(step4, 'DATA_PROCESSED', processed)
    monkeypatch.setattr(step4, 'OUTPUT', tmp_path / 'output-ten-day')
    monkeypatch.setattr(step4, 'SELECTED_FACTORS', ['alpha42', 'alpha70'])
    monkeypatch.setattr(step4, 'POSITIVE_IC', ['alpha42'])
    factors = {'alpha42': score.copy(), 'alpha70': -score.copy()}
    cache = SimpleNamespace(path=processed / 'neutral_cache',
                            metadata={'fingerprint': 'synthetic-neutral-cache'},
                            load_factor=lambda name: factors[name])
    monkeypatch.setattr(step4, 'open_neutral_cache', lambda *args, **kwargs: cache)
    monkeypatch.setattr(step4, 'get_alpha_func', lambda name: pytest.fail('Raw factor must not be recomputed'))
    captured = {}

    def export(results, report_dates, index_open, index_close, output, **kwargs):
        captured.update(results=results, dates=report_dates, open=index_open,
                        close=index_close, output=output, kwargs=kwargs)
        return {'status': 'verified_stub'}

    monkeypatch.setattr(step4, 'export_backtest_curves', export)
    step4.main()
    saved = json.loads((step4.OUTPUT / 'backtest_results.json').read_text(encoding='utf-8'))
    summary = pd.read_csv(step4.OUTPUT / 'backtest_summary.csv').set_index('factor')
    signals = list(range(0, 111, 10))
    groups = np.array_split(np.arange(stocks), 5)
    expected = np.array([
        [(close[t + 10, group] / open_[t + 1, group] - 1).mean()
         for group in groups] for t in signals])
    expected_ls = expected[:, 4] - expected[:, 0]
    years = len(signals) * 10 / 244
    assert set(saved) == {'alpha42', 'alpha70'}
    for name, result in saved.items():
        assert result['output_schema_version'] == 5
        assert result['holding_period_days'] == result['rebalance_days'] == 10
        assert result['factor_selection']['mode'] == 'fixed_list'
        assert result['positive_ic'] is (name == 'alpha42')
        assert result['factor_representation'] == 'industry_size_ols_residual'
        assert result['total_periods'] == 12
        assert result['missing_diagnostics']['rebalance_indices'] == signals
        assert result['missing_diagnostics']['group_sizes'] == [[21, 21, 21, 20, 20]] * 12
        assert result['monotonic'] is True
        np.testing.assert_allclose(result['group_period_returns'], expected)
        np.testing.assert_allclose(result['group_cumret'], np.cumprod(1 + expected, axis=0).T)
        np.testing.assert_allclose(result['long_short_cumret'], np.cumprod(1 + expected_ls))
        for i, period in enumerate(result['holding_periods']):
            t = signals[i]
            assert period == {
                'period': i + 1,
                'signal_date': str(pd.Timestamp(dates[t]).date()),
                'entry_date': str(pd.Timestamp(dates[t + 1]).date()),
                'exit_date': str(pd.Timestamp(dates[t + 10]).date()),
            }
        for g, stats in enumerate(result['group_stats']):
            annual = np.prod(1 + expected[:, g]) ** (1 / years) - 1
            assert stats['ann_return'] == pytest.approx(annual)
            assert stats['ann_vol'] == pytest.approx(expected[:, g].std() * np.sqrt(244 / 10))
            assert summary.loc[name, f'Q{g+1}_ann_return'] == pytest.approx(annual)
        ls_annual = np.prod(1 + expected_ls) ** (1 / years) - 1
        assert result['long_short_stats']['ann_return'] == pytest.approx(ls_annual)
        assert summary.loc[name, 'long_short_ann_return'] == pytest.approx(ls_annual)
        assert summary.loc[name, 'holding_period_days'] == 10
        assert summary.loc[name, 'rebalance_days'] == 10
    assert captured['results'] == saved
    np.testing.assert_array_equal(captured['dates'], dates)
    np.testing.assert_array_equal(captured['open'], bench_open[:, 0])
    np.testing.assert_array_equal(captured['close'], bench_close[:, 0])
    assert captured['output'] == step4.OUTPUT
    assert captured['kwargs'] == {'horizon': 10, 'make_plots': True}
