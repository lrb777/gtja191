"""Lossless raw caching, coverage and publication without full factor runs."""
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import pytest

from src.data import raw_cache as module
from src.data.raw_cache import COVERAGE_COLUMNS, RawFactorCache, open_raw_cache


def metadata(factors=('alpha01', 'alpha02'), **changes):
    identity = dict(stage='step2', factors=sorted(factors), horizons=[5, 10],
                    backend='cpu', requested_backend='cpu', device=None, input_version=1)
    identity.update(changes)
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode('utf-8')).hexdigest()
    return dict(fingerprint=fingerprint, identity=identity)


def arrays(offset=0):
    raw = np.arange(12 * 60, dtype=float).reshape(12, 60) + offset
    raw[0, :2] = [np.inf, -np.inf]
    raw[1, 0] = np.nan
    raw[2] = np.nan
    ic = np.full((12, 2), np.nan)
    ic[:7, 0] = np.linspace(-.3, .2, 7)
    ic[:2, 1] = [.1, -.1]
    coverage = coverage_for(raw)
    return raw, ic, coverage


def coverage_for(raw):
    finite = np.isfinite(raw).sum(axis=1)
    return np.column_stack([finite, np.isnan(raw).sum(axis=1),
                            np.isposinf(raw).sum(axis=1), np.isneginf(raw).sum(axis=1),
                            finite, finite, finite]).astype(np.int64)


def save(cache, name, offset=0):
    raw, ic, coverage = arrays(offset)
    cache.save(name, raw, ic, coverage=coverage)


def dates():
    return pd.bdate_range('2020-12-23', periods=12).to_numpy()


def completed(tmp_path, info=None):
    cache = RawFactorCache(tmp_path, info or metadata(), (12, 60))
    for index, name in enumerate(cache.expected_factors):
        save(cache, name, index)
    cache.finalize(dates())
    return cache


def test_compressed_raw_is_lossless_including_nan_and_infinity(tmp_path):
    cache = completed(tmp_path)
    raw, ic, coverage = arrays()
    np.testing.assert_array_equal(cache.load_factor('alpha01'), raw)
    np.testing.assert_array_equal(cache.load('alpha01')['ic'], ic)
    np.testing.assert_array_equal(cache.load('alpha01')['coverage'], coverage)
    with zipfile.ZipFile(cache.path / 'alpha01.npz') as archive:
        assert archive.namelist() == ['factor.npy']
        assert archive.getinfo('factor.npy').compress_type == zipfile.ZIP_DEFLATED
    assert cache._manifest['factor_representation'] == 'raw_factor'
    assert cache.path.parent.name == 'factor_raw'
    assert not (tmp_path / 'factor_neutralized').exists()


def test_coverage_aggregation_counts_missing_cross_sections_and_valid_ic(tmp_path):
    cache = completed(tmp_path)
    frame = pd.read_csv(cache.load_artifact('coverage_summary.csv')).set_index('factor')
    assert frame.loc['alpha01', 'n_days_zero_finite'] == 1
    assert frame.loc['alpha01', 'n_days_any_finite'] == 11
    assert frame.loc['alpha01', 'n_days_all_finite'] == 9
    assert frame.loc['alpha01', 'min_finite'] == 0
    assert frame.loc['alpha01', 'max_finite'] == 60
    assert frame.loc['alpha01', 'nan_count'] == 61
    assert frame.loc['alpha01', 'inf_count'] == 2
    assert frame.loc['alpha01', 'n_valid_ic_h5'] == 7
    assert frame.loc['alpha01', 'n_valid_ic_h10'] == 2
    assert json.loads(cache.load_artifact('coverage_columns.json').read_text()) == COVERAGE_COLUMNS
    columns = json.loads(cache.load_artifact('daily_ic_columns.json').read_text())
    assert columns == ['alpha01', 'alpha02']
    np.testing.assert_array_equal(np.load(cache.load_artifact('ic_h5.npy'))[:, 0], arrays()[1][:, 0])


def test_invalid_all_nan_factor_is_preserved_and_has_all_nan_ic(tmp_path):
    cache = RawFactorCache(tmp_path, metadata(factors=('alpha01', 'alpha30')), (12, 60))
    save(cache, 'alpha01')
    raw = np.full((12, 60), np.nan)
    cache.save('alpha30', raw, None, status='invalid', error='all NaN', coverage=coverage_for(raw))
    cache.finalize(dates())
    record = cache.load('alpha30')
    assert record['status'] == 'invalid'
    assert np.isnan(cache.load_factor('alpha30')).all()
    assert np.isnan(record['ic']).all()
    frame = pd.read_csv(cache.load_artifact('coverage_summary.csv')).set_index('factor')
    assert frame.loc['alpha30', 'n_days_zero_finite'] == 12
    assert frame.loc['alpha30', 'nan_count'] == 720
    assert frame.loc['alpha30', 'n_valid_ic_h5'] == 0
    assert json.loads(cache.load_artifact('daily_ic_columns.json').read_text()) == ['alpha01', 'alpha30']


def test_wrong_shape_invalid_can_be_recorded_without_fabricating_raw_data(tmp_path):
    cache = RawFactorCache(tmp_path, metadata(), (12, 60))
    save(cache, 'alpha01')
    cache.save('alpha02', None, None, status='invalid', error='wrong shape')
    cache.finalize(dates())
    assert cache.load('alpha02') == dict(status='invalid', error='wrong shape', ic=None, coverage=None)
    assert not (cache.path / 'alpha02.npz').exists()
    with pytest.raises(ValueError, match='不可用'):
        cache.load_factor('alpha02')


def test_errors_are_retried_and_partial_runs_do_not_publish_latest(tmp_path):
    cache = RawFactorCache(tmp_path, metadata(), (12, 60))
    save(cache, 'alpha01')
    cache.save('alpha02', None, None, status='error', error='temporary')
    assert cache.load('alpha02') is None
    with pytest.raises(ValueError, match='未完成或报错'):
        cache.finalize(dates())
    assert not (cache.root / 'latest.json').exists()
    resumed = RawFactorCache(tmp_path, dict(metadata(), resumed_from='G:/old/run'), (12, 60))
    assert resumed.load('alpha01') is not None
    save(resumed, 'alpha02')
    resumed.finalize(dates())
    assert (cache.root / 'latest.json').is_file()


def test_interruption_before_record_is_not_reused(tmp_path, monkeypatch):
    cache = RawFactorCache(tmp_path, metadata(), (12, 60))
    real = module._atomic_write

    def failure(path, writer, **kwargs):
        if Path(path).name == 'alpha01_ic.npy':
            raise OSError('disk full')
        return real(path, writer, **kwargs)

    monkeypatch.setattr(module, '_atomic_write', failure)
    with pytest.raises(OSError, match='disk full'):
        save(cache, 'alpha01')
    assert (cache.path / 'alpha01.npz').is_file()
    assert cache.load('alpha01') is None
    assert not (cache.path / 'records/alpha01.json').exists()
    assert not (cache.root / 'latest.json').exists()


@pytest.mark.parametrize('filename', ['alpha01.npz', 'alpha01_ic.npy', 'alpha01_coverage.npy'])
def test_committed_missing_file_is_rejected(tmp_path, filename):
    cache = completed(tmp_path)
    (cache.path / filename).unlink()
    with pytest.raises(ValueError, match='丢失或损坏'):
        RawFactorCache(tmp_path, metadata(), (12, 60)).load('alpha01')


@pytest.mark.parametrize('filename', ['alpha01.npz', 'alpha01_ic.npy', 'alpha01_coverage.npy', 'coverage_summary.csv'])
def test_checksum_rejects_same_size_corruption(tmp_path, filename):
    cache = completed(tmp_path)
    path = cache.path / filename
    contents = bytearray(path.read_bytes())
    contents[-1] ^= 1
    path.write_bytes(contents)
    reader = RawFactorCache(tmp_path, metadata(), (12, 60))
    with pytest.raises(ValueError, match='丢失或损坏'):
        if filename.startswith('alpha'):
            reader.load('alpha01')
        else:
            reader.load_artifact(filename)


@pytest.mark.parametrize('damage', ['missing', 'error'])
def test_complete_version_rejects_missing_or_error_record_before_recomputation(tmp_path, damage):
    cache = completed(tmp_path)
    path = cache.path / 'records/alpha01.json'
    if damage == 'missing':
        path.unlink()
    else:
        record = json.loads(path.read_text())
        record['status'] = 'error'
        path.write_text(json.dumps(record), encoding='utf-8')
    with pytest.raises(ValueError, match='记录丢失或损坏'):
        RawFactorCache(tmp_path, metadata(), (12, 60)).load('alpha01')


def test_new_partial_version_does_not_replace_previous_latest(tmp_path):
    first = completed(tmp_path)
    previous = (first.root / 'latest.json').read_bytes()
    next_cache = RawFactorCache(tmp_path, metadata(input_version=2), (12, 60))
    save(next_cache, 'alpha01')
    with pytest.raises(ValueError, match='未完成或报错'):
        next_cache.finalize(dates())
    assert (first.root / 'latest.json').read_bytes() == previous
    assert next_cache.path != first.path


def test_coverage_must_be_real_counts_and_complete_for_saved_factor(tmp_path):
    cache = RawFactorCache(tmp_path, metadata(), (12, 60))
    raw, ic, coverage = arrays()
    with pytest.raises(ValueError, match='coverage'):
        cache.save('alpha01', raw, ic)
    broken = coverage.copy()
    broken[0, 0] += 1
    with pytest.raises(ValueError, match='计数无效'):
        cache.save('alpha01', raw, ic, coverage=broken)
    broken = coverage.copy()
    broken[0, 4] = 60
    with pytest.raises(ValueError, match='计数无效'):
        cache.save('alpha01', raw, ic, coverage=broken)
    with pytest.raises(ValueError, match='计数无效'):
        cache.save('alpha01', raw, ic, coverage=coverage.astype(float))


def test_readonly_open_uses_saved_backend_and_has_no_industry_input(tmp_path, monkeypatch):
    info = metadata(backend='cuda', requested_backend='auto', device={'id': 1})
    cache = completed(tmp_path, info)
    calls = []

    def signature(stage, processed, horizons, backend, factor_names):
        calls.append((stage, Path(processed), tuple(horizons), backend.name,
                      backend.describe(), tuple(factor_names)))
        return info

    monkeypatch.setattr(module, 'run_signature', signature)
    opened = open_raw_cache(tmp_path, ['alpha01', 'alpha02'])
    assert opened.path == cache.path
    assert calls == [('step2', tmp_path, (5, 10), 'cuda',
                      {'requested': 'auto', 'device': {'id': 1}}, ('alpha01', 'alpha02'))]
    np.testing.assert_array_equal(opened.load_factor('alpha01'), arrays()[0])
    with pytest.raises(RuntimeError, match='不能发布'):
        opened.finalize(dates())
    with pytest.raises(RuntimeError, match='不能写入'):
        save(opened, 'alpha01')


def test_old_raw_cache_is_not_a_fallback(tmp_path, monkeypatch):
    (tmp_path / 'factor_all').mkdir()
    np.save(tmp_path / 'factor_all/alpha01.npy', arrays()[0])
    with pytest.raises(ValueError, match='重建原始因子缓存'):
        open_raw_cache(tmp_path, ['alpha01', 'alpha02'])
    completed(tmp_path)
    monkeypatch.setattr(module, 'run_signature', lambda *args: metadata(input_version=9))
    with pytest.raises(ValueError, match='不一致'):
        open_raw_cache(tmp_path, ['alpha01', 'alpha02'])


def test_invalid_metadata_shape_and_names_are_rejected(tmp_path):
    with pytest.raises(ValueError, match='fingerprint'):
        RawFactorCache(tmp_path, dict(metadata(), fingerprint='0' * 64), (12, 60))
    cache = completed(tmp_path)
    with pytest.raises(ValueError, match='不一致'):
        RawFactorCache(tmp_path, metadata(), (12, 61))
    pending = RawFactorCache(tmp_path, metadata(input_version=2), (12, 60))
    with pytest.raises(ValueError, match='不属于'):
        pending.save('../other', None, None)
    with pytest.raises(ValueError, match='日期轴'):
        pending.finalize(np.array(['2020-01-01'] * 12))


def test_failed_latest_publication_is_recoverable_without_rewriting_compression(tmp_path, monkeypatch):
    cache = RawFactorCache(tmp_path, metadata(), (12, 60))
    for name in cache.expected_factors:
        save(cache, name)
    real = module._atomic_json

    def failure(path, value):
        if Path(path).name == 'latest.json':
            raise PermissionError('locked latest')
        return real(path, value)

    monkeypatch.setattr(module, '_atomic_json', failure)
    with pytest.raises(PermissionError, match='locked latest'):
        cache.finalize(dates())
    assert json.loads((cache.path / 'manifest.json').read_text())['complete'] is True
    before = (cache.path / 'alpha01.npz').stat().st_mtime_ns
    monkeypatch.setattr(module, '_atomic_json', real)
    RawFactorCache(tmp_path, metadata(), (12, 60)).finalize(dates())
    assert (cache.path / 'alpha01.npz').stat().st_mtime_ns == before
    assert (cache.root / 'latest.json').exists()
