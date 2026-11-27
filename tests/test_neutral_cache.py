"""Cache versioning, atomic publication and validation without full factor runs."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.data import neutral_cache as cache_module
from src.data.neutral_cache import NeutralFactorCache, open_neutral_cache


def metadata(factors=('alpha01', 'alpha02'), **changes):
    identity = {'stage': 'step3', 'factors': sorted(factors), 'horizons': [5, 10],
                'backend': 'cpu', 'requested_backend': 'cpu', 'device': None,
                'raw_cache_fingerprint': 'a' * 64,
                'input_version': 1}
    identity.update(changes)
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode('utf-8')).hexdigest()
    return {'fingerprint': fingerprint, 'identity': identity}


def arrays(offset=0):
    values = np.arange(12 * 60, dtype=float).reshape(12, 60) + offset
    ic = np.column_stack((np.linspace(-.3, .2, 12), np.linspace(.2, -.1, 12))) + offset / 100
    return values, ic


def dates():
    # Cross the direction-training boundary so sample_ic must exclude 2021.
    return pd.bdate_range('2020-12-23', periods=12).to_numpy()


def completed(tmp_path, *, identity=None):
    identity = metadata() if identity is None else identity
    cache = NeutralFactorCache(tmp_path, identity, (12, 60))
    cache.save('alpha01', *arrays())
    cache.save('alpha02', *arrays(1))
    cache.finalize(dates())
    return cache


def test_full_and_sampled_ic_are_aligned_with_factor_columns(tmp_path):
    cache = completed(tmp_path)
    cols = json.loads(cache.load_artifact('daily_ic_columns.json').read_text())
    assert cols == ['alpha01', 'alpha02']
    for idx, horizon in enumerate((5, 10)):
        actual = np.load(cache.load_artifact(f'ic_h{horizon}.npy'))
        expected = np.column_stack((arrays()[1][:, idx], arrays(1)[1][:, idx]))
        np.testing.assert_array_equal(actual, expected)
    sampled = np.load(cache.load_artifact('daily_ic.npy'))
    np.testing.assert_array_equal(sampled[::5], np.load(cache.load_artifact('ic_h5.npy'))[::5])
    assert np.isnan(sampled[[1, 2, 3, 4, 6, 7, 8, 9, 11]]).all()
    training = pd.DatetimeIndex(dates()) < pd.Timestamp('2021-01-01')
    sample = json.loads(cache.load_artifact('sample_ic.json').read_text())
    for col, name in enumerate(cols):
        assert sample[name] == pytest.approx(np.nanmean(sampled[training, col]))
    np.testing.assert_array_equal(cache.load_factor('alpha01'), arrays()[0])
    assert isinstance(cache.load_factor('alpha01'), np.memmap)
    assert json.loads((cache.root / 'latest.json').read_text()) == {'fingerprint': cache.metadata['fingerprint']}


def test_restart_reuses_only_committed_arrays_and_ignores_resume_location(tmp_path):
    original = metadata()
    cache = NeutralFactorCache(tmp_path, original, (12, 60))
    cache.save('alpha01', *arrays())
    resumed = dict(original, resumed_from='G:/different/path/previous_run')
    second = NeutralFactorCache(tmp_path, resumed, (12, 60))
    np.testing.assert_array_equal(second.load('alpha01')['ic'], arrays()[1])
    assert second.load('alpha02') is None
    assert not (cache.root / 'latest.json').exists()


def test_error_records_are_retried_and_invalid_factors_need_no_arrays(tmp_path):
    cache = NeutralFactorCache(tmp_path, metadata(), (12, 60))
    cache.save('alpha01', None, None, status='error', error='temporary')
    cache.save('alpha02', None, None, status='invalid', error='all NaN')
    assert cache.load('alpha01') is None
    assert cache.load('alpha02') == {'status': 'invalid', 'error': 'all NaN', 'ic': None}
    with pytest.raises(ValueError, match='未完成或报错'):
        cache.finalize(dates())
    assert not (cache.root / 'latest.json').exists()
    cache.save('alpha01', *arrays())
    cache.finalize(dates())
    assert json.loads(cache.load_artifact('daily_ic_columns.json').read_text()) == ['alpha01']
    assert not (cache.path / 'alpha02.npy').exists()


def test_interrupted_array_write_has_no_commit_marker_or_latest(tmp_path, monkeypatch):
    cache = NeutralFactorCache(tmp_path, metadata(), (12, 60))
    real = cache_module._atomic_write

    def fail_ic(path, writer, **kwargs):
        if Path(path).name == 'alpha01_ic.npy':
            raise OSError('disk full')
        return real(path, writer, **kwargs)

    monkeypatch.setattr(cache_module, '_atomic_write', fail_ic)
    with pytest.raises(OSError, match='disk full'):
        cache.save('alpha01', *arrays())
    assert (cache.path / 'alpha01.npy').exists()
    assert cache.load('alpha01') is None
    assert not (cache.path / 'records/alpha01.json').exists()
    assert not (cache.root / 'latest.json').exists()


def test_incomplete_version_does_not_replace_previous_latest(tmp_path):
    first = completed(tmp_path)
    original_pointer = (first.root / 'latest.json').read_bytes()
    next_version = NeutralFactorCache(tmp_path, metadata(input_version=2), (12, 60))
    next_version.save('alpha01', *arrays())
    with pytest.raises(ValueError, match='未完成'):
        next_version.finalize(dates())
    assert (first.root / 'latest.json').read_bytes() == original_pointer
    assert first.path != next_version.path


@pytest.mark.parametrize('filename', ['alpha01.npy', 'alpha01_ic.npy'])
def test_committed_missing_arrays_are_rejected(tmp_path, filename):
    cache = completed(tmp_path)
    (cache.path / filename).unlink()
    reader = NeutralFactorCache(tmp_path, metadata(), (12, 60))
    with pytest.raises(ValueError, match='丢失或损坏'):
        reader.load('alpha01')


@pytest.mark.parametrize('damage', ['missing', 'error'])
def test_complete_batch_rejects_missing_records_before_any_recomputation(tmp_path, damage):
    cache = completed(tmp_path)
    path = cache.path / 'records/alpha01.json'
    if damage == 'missing':
        path.unlink()
    else:
        record = json.loads(path.read_text())
        record['status'] = 'error'
        path.write_text(json.dumps(record), encoding='utf-8')
    reader = NeutralFactorCache(tmp_path, metadata(), (12, 60))
    with pytest.raises(ValueError, match='记录丢失或损坏'):
        reader.load('alpha01')


@pytest.mark.parametrize('filename', ['alpha01.npy', 'alpha01_ic.npy', 'ic_h5.npy', 'daily_ic_columns.json'])
def test_same_size_corruption_fails_sha256(tmp_path, filename):
    cache = completed(tmp_path)
    path = cache.path / filename
    contents = bytearray(path.read_bytes())
    contents[-1] ^= 1
    path.write_bytes(contents)
    reader = NeutralFactorCache(tmp_path, metadata(), (12, 60))
    with pytest.raises(ValueError, match='丢失或损坏'):
        if filename.startswith('alpha'):
            reader.load('alpha01')
        else:
            reader.load_artifact(filename)


def test_record_array_shape_and_dtype_cannot_be_forged(tmp_path):
    cache = completed(tmp_path)
    path = cache.path / 'records/alpha01.json'
    record = json.loads(path.read_text())
    record['factor']['shape'] = [12, 59]
    path.write_text(json.dumps(record), encoding='utf-8')
    with pytest.raises(ValueError, match='形状或类型不一致'):
        NeutralFactorCache(tmp_path, metadata(), (12, 60)).load('alpha01')


def test_metadata_fingerprint_and_shape_must_match(tmp_path):
    info = metadata()
    corrupted = dict(info, fingerprint='0' * 64)
    with pytest.raises(ValueError, match='fingerprint'):
        NeutralFactorCache(tmp_path, corrupted, (12, 60))
    cache = completed(tmp_path)
    with pytest.raises(ValueError, match='形状'):
        NeutralFactorCache(tmp_path, info, (12, 61))
    with pytest.raises(RuntimeError, match='不能写入'):
        cache.save('alpha01', *arrays())


def test_readonly_open_recomputes_signature_without_initializing_cuda(tmp_path, monkeypatch):
    info = metadata(backend='cuda', requested_backend='auto', device={'id': 1})
    cache = completed(tmp_path, identity=info)
    calls = []

    def signature(stage, processed, horizons, backend, factor_names, extra_inputs, *, raw_cache_fingerprint=None):
        calls.append((stage, Path(processed), tuple(horizons), backend.name,
                      backend.describe(), tuple(factor_names), tuple(extra_inputs), raw_cache_fingerprint))
        return info

    monkeypatch.setattr(cache_module, 'run_signature', signature)
    monkeypatch.setattr(cache_module, 'open_raw_cache', lambda *args: SimpleNamespace(
        metadata={'fingerprint': 'a' * 64}))
    opened = open_neutral_cache(tmp_path, tmp_path / 'raw', ['alpha01', 'alpha02'])
    assert opened.path == cache.path
    assert calls[0][0:4] == ('step3', tmp_path, (5, 10), 'cuda')
    assert calls[0][4] == {'requested': 'auto', 'device': {'id': 1}}
    assert calls[0][6] == (tmp_path / 'raw/申万一级行业分类_最新版.csv',)
    assert calls[0][7] == 'a' * 64
    with pytest.raises(RuntimeError, match='不能发布'):
        opened.finalize(dates())


def test_readonly_open_rejects_changed_inputs_instead_of_raw_fallback(tmp_path, monkeypatch):
    completed(tmp_path)
    (tmp_path / 'factor_all').mkdir()
    np.save(tmp_path / 'factor_all/alpha01.npy', arrays()[0])
    monkeypatch.setattr(cache_module, 'open_raw_cache', lambda *args: SimpleNamespace(
        metadata={'fingerprint': 'a' * 64}))
    monkeypatch.setattr(cache_module, 'run_signature', lambda *args, **kwargs: metadata(input_version=99))
    with pytest.raises(ValueError, match='不一致'):
        open_neutral_cache(tmp_path, tmp_path / 'raw', ['alpha01', 'alpha02'])


def test_neutral_reader_rejects_a_different_raw_cache_version(tmp_path, monkeypatch):
    completed(tmp_path)
    monkeypatch.setattr(cache_module, 'open_raw_cache', lambda *args: SimpleNamespace(
        metadata={'fingerprint': 'b' * 64}))

    def signature(*args, raw_cache_fingerprint=None, **kwargs):
        return metadata(raw_cache_fingerprint=raw_cache_fingerprint)

    monkeypatch.setattr(cache_module, 'run_signature', signature)
    with pytest.raises(ValueError, match='不一致'):
        open_neutral_cache(tmp_path, tmp_path / 'raw', ['alpha01', 'alpha02'])


def test_neutral_reader_requires_a_complete_validated_raw_cache(tmp_path, monkeypatch):
    completed(tmp_path)

    def incomplete_raw(*args):
        raise ValueError('原始缓存未完成')

    monkeypatch.setattr(cache_module, 'open_raw_cache', incomplete_raw)
    with pytest.raises(ValueError, match='原始缓存未完成'):
        open_neutral_cache(tmp_path, tmp_path / 'raw', ['alpha01', 'alpha02'])


def test_no_latest_or_incomplete_cache_cannot_be_read(tmp_path, monkeypatch):
    monkeypatch.setattr(cache_module, 'open_raw_cache', lambda *args: SimpleNamespace(
        metadata={'fingerprint': 'a' * 64}))
    with pytest.raises(ValueError, match='重建中性化缓存'):
        open_neutral_cache(tmp_path, tmp_path / 'raw', ['alpha01', 'alpha02'])
    cache = NeutralFactorCache(tmp_path, metadata(), (12, 60))
    (cache.root / 'latest.json').write_text(json.dumps({'fingerprint': cache.metadata['fingerprint']}))
    with pytest.raises(ValueError, match='未完成'):
        open_neutral_cache(tmp_path, tmp_path / 'raw', ['alpha01', 'alpha02'])


def test_failed_pointer_publish_is_recoverable_without_factor_rewrite(tmp_path, monkeypatch):
    cache = NeutralFactorCache(tmp_path, metadata(), (12, 60))
    cache.save('alpha01', *arrays())
    cache.save('alpha02', *arrays(1))
    real = cache_module._atomic_json

    def fail_latest(path, value):
        if Path(path).name == 'latest.json':
            raise PermissionError('locked pointer')
        return real(path, value)

    monkeypatch.setattr(cache_module, '_atomic_json', fail_latest)
    with pytest.raises(PermissionError, match='locked pointer'):
        cache.finalize(dates())
    assert json.loads((cache.path / 'manifest.json').read_text())['complete'] is True
    assert not (cache.root / 'latest.json').exists()
    before = (cache.path / 'alpha01.npy').stat().st_mtime_ns
    monkeypatch.setattr(cache_module, '_atomic_json', real)
    resumed = NeutralFactorCache(tmp_path, metadata(), (12, 60))
    resumed.finalize(dates())
    assert (cache.path / 'alpha01.npy').stat().st_mtime_ns == before
    assert (cache.root / 'latest.json').exists()


def test_names_paths_and_dimensions_are_validated_before_writing(tmp_path):
    cache = NeutralFactorCache(tmp_path, metadata(), (12, 60))
    with pytest.raises(ValueError, match='不属于'):
        cache.save('../escape', *arrays())
    with pytest.raises(ValueError, match='形状错误'):
        cache.save('alpha01', np.zeros((12, 1)), arrays()[1])
    with pytest.raises(ValueError, match='日期轴'):
        cache.finalize(np.array(['2020-01-01'] * 12))


def test_absent_training_observations_keep_existing_zero_direction_stat(tmp_path):
    cache = NeutralFactorCache(tmp_path, metadata(), (12, 60))
    for name in cache.expected_factors:
        cache.save(name, *arrays())
    cache.finalize(pd.bdate_range('2021-01-04', periods=12).to_numpy())
    assert json.loads(cache.load_artifact('sample_ic.json').read_text()) == {'alpha01': 0.0, 'alpha02': 0.0}
