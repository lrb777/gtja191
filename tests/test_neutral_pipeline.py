"""Tiny end-to-end checks of independent raw-IC and neutralized-IC stages."""
import json
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from scripts import step2_compute_and_evaluate as step2
from scripts import step3_neutralize_ic as step3
from src.execution import ComputingBackend
from src.data.raw_cache import open_raw_cache


@pytest.fixture
def research_case(tmp_path, monkeypatch):
    processed, raw, output = (tmp_path / name for name in ('processed', 'raw', 'output'))
    processed.mkdir()
    raw.mkdir()
    rng = np.random.default_rng(19120261105)
    days, count = 50, 96
    dates = pd.bdate_range('2020-12-01', periods=days).to_numpy()
    stocks = np.array([f'{index:06d}.SZ' for index in range(count)])
    industries = np.repeat(np.arange(3), count // 3)
    log_mv = rng.uniform(9, 14, (days, count))
    close = 40 + 4 * industries[None, :] + .8 * log_mv + rng.normal(0, 1.5, (days, count))
    open_ = close * (1 + rng.normal(0, .01, close.shape))
    panel = dict(open=open_, high=np.maximum(open_, close) + .5,
                 low=np.minimum(open_, close) - .5, close=close,
                 vol=np.full_like(close, 100), amount=close * 10, vwap=close,
                 ret=np.zeros_like(close), benchmark_open=np.full_like(close, 1000),
                 benchmark_close=np.full_like(close, 1001), circ_mv=np.exp(log_mv),
                 quote_open=open_.copy(), quote_close=close.copy(),
                 quote_valid=np.ones(close.shape, dtype=bool),
                 ipo_eligible=np.ones(close.shape, dtype=bool),
                 panel_schema_version=np.array(2, dtype=np.int16))
    np.savez(processed / 'panel.npz', **panel)
    np.save(processed / 'dates.npy', dates)
    np.save(processed / 'stocks.npy', stocks)
    industry_path = raw / '申万一级行业分类_最新版.csv'
    industry_frame = pd.DataFrame(dict(code=stocks,
                                       name=[f'Stock {i}' for i in range(count)],
                                       industry=np.array(['A', 'B', 'C'])[industries]))
    industry_frame.to_csv(industry_path, index=False, encoding='utf-8')
    legacy = processed / 'factor_all'
    legacy.mkdir()
    for name in ('alpha01.npy', 'alpha02.npy', 'daily_ic.npy'):
        (legacy / name).write_bytes(b'unversioned full-market cache must not be used')

    calls = dict(alpha01=0, alpha02=0, neutralize=0, raw_ic=0, neutral_ic=0)
    overrides = {}

    def alpha01(**data):
        calls['alpha01'] += 1
        return overrides.get('alpha01', data['close']).copy()

    def alpha02(**data):
        calls['alpha02'] += 1
        return overrides.get('alpha02', np.square(data['close'])).copy()

    funcs = dict(alpha01=alpha01, alpha02=alpha02)
    original_ols = step3.neutralize_factor

    def counted_ols(factor, dummy, market_cap):
        calls['neutralize'] += 1
        return original_ols(factor, dummy, market_cap)

    class RawBackend(ComputingBackend):
        def daily_rank_ic(self, factor, returns, min_stocks=20):
            calls['raw_ic'] += 1
            return super().daily_rank_ic(factor, returns, min_stocks)

    class NeutralBackend(ComputingBackend):
        def factor(self, function, data):
            pytest.fail('Step3 must consume the raw cache, not recompute factor formulas')

        def daily_rank_ic(self, factor, returns, min_stocks=20):
            calls['neutral_ic'] += 1
            return super().daily_rank_ic(factor, returns, min_stocks)

    args2 = SimpleNamespace(backend='cpu', device=0, output_dir=None, resume=None)
    args3 = SimpleNamespace(backend='cpu', device=0, output_dir=None, resume=None)
    for module, args, backend in ((step2, args2, RawBackend), (step3, args3, NeutralBackend)):
        monkeypatch.setattr(module, 'DATA_PROCESSED', processed)
        monkeypatch.setattr(module, 'DATA_RAW', raw, raising=False)
        monkeypatch.setattr(module, 'OUTPUT', output)
        monkeypatch.setattr(module, 'backend_arguments', lambda description, args=args: args)
        monkeypatch.setattr(module, 'ComputingBackend', backend)
        monkeypatch.setattr(module, 'get_all_alpha_funcs', lambda: funcs)
    monkeypatch.setattr(step3, 'neutralize_factor', counted_ols)
    return SimpleNamespace(processed=processed, raw=raw, output=output, panel=panel,
                           dates=dates, stocks=stocks, industries=industries, log_mv=log_mv,
                           industry_path=industry_path, industry_frame=industry_frame,
                           funcs=funcs, overrides=overrides, original_ols=original_ols,
                           calls=calls, args2=args2, args3=args3)


def neutral_path(case):
    base = case.processed / 'factor_neutralized'
    pointer = json.loads((base / 'latest.json').read_text(encoding='utf-8'))
    return base / pointer['fingerprint']


def raw_cache(case):
    return open_raw_cache(case.processed, case.funcs, (5, 10))


def raw_factor(case, name):
    if name in case.overrides:
        return case.overrides[name]
    return case.panel['close'] if name == 'alpha01' else np.square(case.panel['close'])


def independent_daily_ic(factor, panel, horizon):
    result = np.full(len(factor), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for day in range(len(factor) - horizon):
            returns = panel['quote_close'][day + horizon] / panel['quote_open'][day + 1] - 1
            paired = np.isfinite(factor[day]) & np.isfinite(returns)
            if paired.sum() >= 20:
                result[day] = spearmanr(factor[day, paired], returns[paired]).statistic
    return result


def independent_neutral_factor(case, factor):
    """Use an SVD subspace projection instead of the production least-squares call."""
    result = np.full_like(factor, np.nan)
    dummy = np.column_stack([case.industries == 1, case.industries == 2]).astype(float)
    for day in range(len(factor)):
        sample = np.isfinite(factor[day]) & np.isfinite(case.log_mv[day])
        if sample.sum() < 50:
            continue
        design = np.column_stack([dummy[sample], case.log_mv[day, sample], np.ones(sample.sum())])
        basis, singular, _ = np.linalg.svd(design, full_matrices=False)
        tolerance = np.finfo(float).eps * max(design.shape) * singular[0]
        basis = basis[:, singular > tolerance]
        result[day, sample] = factor[day, sample] - basis @ (basis.T @ factor[day, sample])
    return result


def test_raw_stage_saves_original_values_and_both_raw_ic_horizons(research_case):
    case = research_case
    step2.main()
    cache = raw_cache(case)
    assert not (case.processed / 'factor_neutralized/latest.json').exists()
    assert case.calls == dict(alpha01=1, alpha02=1, neutralize=0, raw_ic=4, neutral_ic=0)
    for name in case.funcs:
        expected = raw_factor(case, name)
        np.testing.assert_array_equal(cache.load_factor(name), expected)
        with np.load(cache.path / f'{name}.npz') as saved:
            np.testing.assert_array_equal(saved['factor'], expected)
        ic = np.load(cache.path / f'{name}_ic.npy')
        for column, horizon in enumerate((5, 10)):
            np.testing.assert_allclose(ic[:, column], independent_daily_ic(expected, case.panel, horizon),
                                       equal_nan=True, atol=1e-13, rtol=1e-13)
    assert (case.output / 'ic_results_raw.json').is_file()
    assert (case.output / 'factor_summary_raw.csv').is_file()
    assert not (case.output / 'factor_summary_neutralized.csv').exists()


def test_neutral_stage_reads_saved_raw_values_and_preserves_ic_sampling(research_case):
    case = research_case
    step2.main()
    source = raw_cache(case)
    step3.main()
    cache = neutral_path(case)
    columns = json.loads((cache / 'daily_ic_columns.json').read_text(encoding='utf-8'))
    assert columns == ['alpha01', 'alpha02']
    assert case.calls == dict(alpha01=1, alpha02=1, neutralize=2, raw_ic=4, neutral_ic=4)
    expected_series = {}
    for col, name in enumerate(columns):
        expected = independent_neutral_factor(case, raw_factor(case, name))
        actual = np.load(cache / f'{name}.npy')
        np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=1e-10, equal_nan=True)
        assert not np.allclose(actual, source.load_factor(name))
        factor_ic = np.load(cache / f'{name}_ic.npy')
        for index, horizon in enumerate((5, 10)):
            oracle = independent_daily_ic(expected, case.panel, horizon)
            expected_series[name, horizon] = oracle
            np.testing.assert_allclose(factor_ic[:, index], oracle, atol=1e-13, rtol=1e-13, equal_nan=True)
            np.testing.assert_allclose(np.load(cache / f'ic_h{horizon}.npy')[:, col], oracle,
                                       atol=1e-13, rtol=1e-13, equal_nan=True)
    sampled = np.load(cache / 'daily_ic.npy')
    indices = np.arange(0, len(case.dates), 5)
    assert np.isnan(sampled[np.setdiff1d(np.arange(len(case.dates)), indices)]).all()
    train = (case.dates >= np.datetime64('2016-01-01')) & (case.dates < np.datetime64('2021-01-01'))
    sample_ic = json.loads((cache / 'sample_ic.json').read_text(encoding='utf-8'))
    stats = json.loads((case.output / 'ic_results_neutralized.json').read_text(encoding='utf-8'))
    for col, name in enumerate(columns):
        oracle = expected_series[name, 5]
        np.testing.assert_allclose(sampled[indices, col], oracle[indices], atol=1e-13, equal_nan=True)
        assert sample_ic[name] == pytest.approx(np.nanmean(oracle[indices[train[indices]]]))
        for horizon in (5, 10):
            assert stats[name][f'full_h{horizon}']['n'] == int(np.isfinite(expected_series[name, horizon]).sum())
    assert (case.output / 'factor_summary_neutralized.csv').is_file()


def test_repeating_each_stage_reuses_its_own_completed_cache(research_case):
    case = research_case
    step2.main()
    step3.main()
    raw_path, first_neutral = raw_cache(case).path, neutral_path(case)
    first_calls = dict(case.calls)
    step2.main()
    step3.main()
    assert case.calls == first_calls
    assert raw_cache(case).path == raw_path
    assert neutral_path(case) == first_neutral


def test_industry_change_reuses_raw_cache_and_only_rebuilds_neutralized_stage(research_case):
    case = research_case
    step2.main()
    step3.main()
    raw_path, previous_neutral = raw_cache(case).path, neutral_path(case)
    first_calls = dict(case.calls)
    case.industry_frame.loc[0, 'industry'] = 'B'
    case.industry_frame.to_csv(case.industry_path, index=False, encoding='utf-8')
    step2.main()
    assert case.calls == first_calls
    assert raw_cache(case).path == raw_path
    step3.main()
    assert neutral_path(case) != previous_neutral
    assert raw_cache(case).path == raw_path
    assert case.calls['alpha01'] == case.calls['alpha02'] == 1
    assert case.calls['raw_ic'] == first_calls['raw_ic']
    assert case.calls['neutralize'] == first_calls['neutralize'] + 2
    assert case.calls['neutral_ic'] == first_calls['neutral_ic'] + 4


def test_changed_panel_requires_new_raw_cache_before_neutralization(research_case):
    case = research_case
    step2.main()
    step3.main()
    old_raw, old_neutral = raw_cache(case).path, neutral_path(case)
    first_calls = dict(case.calls)
    case.panel['close'][0, 0] += .125
    np.savez(case.processed / 'panel.npz', **case.panel)
    with pytest.raises(ValueError):
        step3.main()
    assert case.calls == first_calls
    step2.main()
    step3.main()
    assert raw_cache(case).path != old_raw
    assert neutral_path(case) != old_neutral
    assert old_raw.is_dir() and old_neutral.is_dir()
    assert case.calls['alpha01'] == case.calls['alpha02'] == 2


def test_raw_nan_inf_and_daily_coverage_are_preserved(research_case):
    case = research_case
    values = case.panel['close'].copy()
    values[0, 0] = np.nan
    values[1, 1] = np.inf
    values[2, 2] = -np.inf
    values[3] = np.nan
    case.overrides['alpha01'] = values
    step2.main()
    cache = raw_cache(case)
    np.testing.assert_array_equal(cache.load_factor('alpha01'), values)
    coverage = np.load(cache.path / 'alpha01_coverage.npy')
    assert coverage.shape == (len(values), 7)
    expected_counts = [np.isfinite(values).sum(axis=1), np.isnan(values).sum(axis=1),
                       np.isposinf(values).sum(axis=1), np.isneginf(values).sum(axis=1),
                       np.isfinite(values).sum(axis=1)]
    for col, expected in enumerate(expected_counts):
        np.testing.assert_array_equal(coverage[:, col], expected)
    for col, horizon in ((5, 5), (6, 10)):
        expected = np.zeros(len(values), dtype=int)
        expected[:-horizon] = np.isfinite(values[:-horizon]).sum(axis=1)
        np.testing.assert_array_equal(coverage[:, col], expected)
    ic = np.load(cache.path / 'alpha01_ic.npy')
    assert np.isnan(ic[3]).all()
    assert np.isfinite(ic[0]).all()  # Individual missing stocks do not erase a valid IC day.
    step3.main()
    actual = np.load(neutral_path(case) / 'alpha01.npy')
    np.testing.assert_allclose(actual, independent_neutral_factor(case, values),
                               atol=1e-9, rtol=1e-10, equal_nan=True)
    assert np.isfinite(actual[1]).sum() == values.shape[1] - 1
    assert np.isfinite(actual[2]).sum() == values.shape[1] - 1
    assert np.isnan(actual[3]).all()


def test_missing_industry_column_does_not_erase_other_valid_stocks(research_case):
    case = research_case
    values = case.panel['close'].copy()
    values[:, case.industries == 2] = np.nan
    case.overrides['alpha01'] = values
    step2.main()
    step3.main()
    actual = np.load(neutral_path(case) / 'alpha01.npy')
    np.testing.assert_allclose(actual, independent_neutral_factor(case, values),
                               atol=1e-9, rtol=1e-10, equal_nan=True)
    assert (np.isfinite(actual).sum(axis=1) == 64).all()


def test_all_nan_raw_factor_is_saved_for_diagnostics_and_not_recomputed_by_step3(research_case):
    case = research_case
    values = np.full_like(case.panel['close'], np.nan)
    case.overrides['alpha02'] = values
    step2.main()
    cache = raw_cache(case)
    with np.load(cache.path / 'alpha02.npz') as saved:
        np.testing.assert_array_equal(saved['factor'], values)
    assert np.isnan(np.load(cache.path / 'alpha02_ic.npy')).all()
    coverage = np.load(cache.path / 'alpha02_coverage.npy')
    assert (coverage[:, 0] == 0).all()
    assert (coverage[:, 1] == values.shape[1]).all()
    step3.main()
    assert case.calls['alpha01'] == case.calls['alpha02'] == 1
    columns = json.loads((neutral_path(case) / 'daily_ic_columns.json').read_text(encoding='utf-8'))
    assert columns == ['alpha01']


@pytest.mark.parametrize('state', ['missing', 'incomplete'])
def test_neutral_stage_refuses_unfinished_raw_source(research_case, state):
    case = research_case
    if state == 'incomplete':
        step2.main()
        cache = raw_cache(case)
        manifest_path = cache.path / 'manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        manifest['complete'] = False
        manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
    first_calls = dict(case.calls)
    with pytest.raises(ValueError):
        step3.main()
    assert case.calls == first_calls
    assert not (case.processed / 'factor_neutralized/latest.json').exists()


def test_neutral_stats_resume_cannot_skip_missing_neutral_cache(research_case):
    case = research_case
    step2.main()
    step3.main()
    cache = neutral_path(case)
    run = next((case.output / 'runs').glob('step3_*/run.json'))
    case.args3.resume = str(run.parent)
    manifest_path = cache / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest['complete'] = False
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
    (cache.parent / 'latest.json').unlink()
    for relative in ('records/alpha01.json', 'alpha01.npy', 'alpha01_ic.npy'):
        (cache / relative).unlink()
    first_calls = dict(case.calls)
    step3.main()
    assert case.calls['alpha01'] == case.calls['alpha02'] == 1
    assert case.calls['raw_ic'] == first_calls['raw_ic']
    assert case.calls['neutralize'] == first_calls['neutralize'] + 1
    assert case.calls['neutral_ic'] == first_calls['neutral_ic'] + 2


def test_raw_stats_resume_recomputes_only_uncommitted_raw_factor(research_case):
    case = research_case
    step2.main()
    cache = raw_cache(case)
    run = next((case.output / 'runs').glob('step2_*/run.json'))
    case.args2.resume = str(run.parent)
    manifest_path = cache.path / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest['complete'] = False
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
    (cache.root / 'latest.json').unlink()
    for relative in ('records/alpha01.json', 'alpha01.npz', 'alpha01_ic.npy', 'alpha01_coverage.npy'):
        (cache.path / relative).unlink()
    first_calls = dict(case.calls)
    step2.main()
    assert case.calls['alpha01'] == first_calls['alpha01'] + 1
    assert case.calls['alpha02'] == first_calls['alpha02']
    assert case.calls['raw_ic'] == first_calls['raw_ic'] + 2
    assert case.calls['neutralize'] == 0


@pytest.mark.parametrize('damaged_file', ['alpha01.npy', 'alpha01_ic.npy'])
def test_neutral_cache_damage_is_rejected_despite_stats_resume(research_case, damaged_file):
    case = research_case
    step2.main()
    step3.main()
    cache = neutral_path(case)
    run = next((case.output / 'runs').glob('step3_*/run.json'))
    case.args3.resume = str(run.parent)
    (cache / damaged_file).unlink()
    first_calls = dict(case.calls)
    with pytest.raises(ValueError):
        step3.main()
    assert case.calls == first_calls
