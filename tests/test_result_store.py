"""No production data: exercise locked output and interrupted-save recovery."""
import errno
import json
import os
from pathlib import Path
import stat

import pandas as pd
import pytest

from src.data import result_store
from src.data.result_store import ResultStore


JSON_NAME = 'ic_results_3x3.json'
CSV_NAME = 'factor_summary_3x3.csv'
STATS = {'full_h5': {'ic_mean': 0.0123, 'n': 20}}


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _finalize(store):
    return store.finalize(
        {'alpha001': STATS}, pd.DataFrame([{'factor': 'alpha001', 'ic': 0.0123}]),
        {'backend': 'cpu'}, JSON_NAME, CSV_NAME,
    )


def test_constructor_preflights_atomic_write_and_unique_directories(tmp_path, capsys):
    first = ResultStore(tmp_path, 'step2', {'fingerprint': 'code-and-data'})
    second = ResultStore(tmp_path, 'step2', {'fingerprint': 'code-and-data'})
    assert first.run_dir != second.run_dir
    manifest = _json(first.run_dir / 'run.json')
    assert manifest['metadata'] == {'fingerprint': 'code-and-data'}
    assert manifest['stage'] == 'step2'
    assert manifest['complete'] is False
    assert (first.run_dir / 'factors').is_dir()
    assert str(first.run_dir) in capsys.readouterr().out


def test_output_blocked_by_file_fails_before_computation(tmp_path):
    output = tmp_path / 'output'
    output.write_bytes(b'blocked')
    with pytest.raises(OSError):
        ResultStore(output, 'step2', {})
    assert output.read_bytes() == b'blocked'


def test_constructor_replace_failure_is_not_swallowed(tmp_path, monkeypatch):
    def fail(*args):
        raise PermissionError(errno.EACCES, 'denied')
    monkeypatch.setattr(result_store.os, 'replace', fail)
    with pytest.raises(PermissionError):
        ResultStore(tmp_path, 'step2', {})
    assert not list(tmp_path.rglob('*.tmp'))


def test_factor_checkpoints_remain_independently_readable(tmp_path):
    store = ResultStore(tmp_path, 'step2', {})
    ok = store.save_factor('alpha001', STATS)
    invalid = store.save_factor('alpha002', {}, status='invalid', error='all missing')
    failed = store.save_factor('alpha003', {}, status='error', error='compute failure')
    assert _json(ok) == {'name': 'alpha001', 'stats': STATS, 'status': 'ok', 'error': None}
    assert _json(invalid)['status'] == 'invalid'
    assert _json(failed)['error'] == 'compute failure'
    assert _json(store.run_dir / 'run.json')['complete'] is False


@pytest.mark.parametrize('name', ['../alpha001', 'alpha001/../alpha002', r'alpha001\x',
                                 'G:alpha001', 'alpha001.json', 'alpha１２３', 'alpha1'])
def test_factor_name_is_an_ascii_identifier_not_a_path(tmp_path, name):
    store = ResultStore(tmp_path, 'step2', {})
    with pytest.raises(ValueError):
        store.save_factor(name, {})
    assert list((store.run_dir / 'factors').iterdir()) == []


def test_failed_checkpoint_keeps_previous_checkpoint_and_incomplete_run(tmp_path, monkeypatch):
    store = ResultStore(tmp_path, 'step2', {})
    path = store.save_factor('alpha001', STATS)
    previous = path.read_bytes()
    original_replace = result_store.os.replace
    def fail_checkpoint(source, target):
        if Path(target) == path:
            raise PermissionError(errno.EACCES, 'checkpoint locked')
        return original_replace(source, target)
    monkeypatch.setattr(result_store.os, 'replace', fail_checkpoint)
    with pytest.raises(PermissionError):
        store.save_factor('alpha001', {'changed': True})
    assert path.read_bytes() == previous
    assert _json(store.run_dir / 'run.json')['complete'] is False
    assert not list(store.run_dir.rglob('*.tmp'))


def test_disk_full_checkpoint_keeps_other_factors(tmp_path, monkeypatch):
    store = ResultStore(tmp_path, 'step2', {})
    path = store.save_factor('alpha001', STATS)
    def disk_full(fd):
        raise OSError(errno.ENOSPC, 'disk full')
    monkeypatch.setattr(result_store.os, 'fsync', disk_full)
    with pytest.raises(OSError) as failure:
        store.save_factor('alpha002', STATS)
    assert failure.value.errno == errno.ENOSPC
    assert _json(path)['stats'] == STATS
    assert not (store.run_dir / 'factors' / 'alpha002.json').exists()
    assert _json(store.run_dir / 'run.json')['complete'] is False
    assert not list(store.run_dir.rglob('*.tmp'))


def test_finalization_marks_complete_before_publishing(tmp_path, monkeypatch):
    store = ResultStore(tmp_path, 'step2', {'fingerprint': 'same'})
    original_copy = result_store._atomic_copy
    def inspect_complete(source, target):
        manifest = _json(store.run_dir / 'run.json')
        assert manifest['complete'] is True
        assert all((store.run_dir / name).is_file() for name in manifest['artifacts'].values())
        return original_copy(source, target)
    monkeypatch.setattr(result_store, '_atomic_copy', inspect_complete)
    saved = _finalize(store)
    assert saved['published'] is True
    assert saved['publish_errors'] == {}
    assert _json(saved['json']) == {'alpha001': STATS}
    assert pd.read_csv(saved['csv']).to_dict('records') == [{'factor': 'alpha001', 'ic': 0.0123}]
    assert _json(saved['execution']) == {'backend': 'cpu'}
    assert _json(tmp_path / JSON_NAME) == _json(saved['json'])
    assert _json(store.run_dir / 'run.json')['factor_count'] == 1
    with pytest.raises(RuntimeError):
        store.save_factor('alpha002', STATS)


def test_locked_flat_output_preserved_with_complete_run(tmp_path, monkeypatch, capsys):
    target = tmp_path / JSON_NAME
    target.write_bytes(b'{"old":"unchanged"}')
    original_replace = result_store.os.replace
    def deny_old_output(source, destination):
        if Path(destination) == target:
            raise PermissionError(errno.EACCES, 'file held by another program')
        return original_replace(source, destination)
    monkeypatch.setattr(result_store.os, 'replace', deny_old_output)
    store = ResultStore(tmp_path, 'step2', {})
    saved = _finalize(store)
    assert saved['published'] is False
    assert JSON_NAME in saved['publish_errors']
    assert target.read_bytes() == b'{"old":"unchanged"}'
    assert _json(saved['json']) == {'alpha001': STATS}
    assert _json(store.run_dir / 'run.json')['complete'] is True
    assert (tmp_path / CSV_NAME).read_bytes() == saved['csv'].read_bytes()
    assert str(store.run_dir) in capsys.readouterr().err
    assert not list(tmp_path.rglob('*.tmp'))


@pytest.mark.skipif(os.name != 'nt', reason='Windows read-only destination semantics')
def test_actual_windows_readonly_target_is_never_unlocked(tmp_path):
    target = tmp_path / JSON_NAME
    target.write_bytes(b'{"old":"readonly"}')
    target.chmod(stat.S_IREAD)
    try:
        store = ResultStore(tmp_path, 'step2', {})
        saved = _finalize(store)
        assert saved['published'] is False
        assert target.read_bytes() == b'{"old":"readonly"}'
        assert target.stat().st_file_attributes & stat.FILE_ATTRIBUTE_READONLY
        assert _json(saved['json']) == {'alpha001': STATS}
        assert _json(store.run_dir / 'run.json')['complete'] is True
    finally:
        target.chmod(stat.S_IWRITE | stat.S_IREAD)


def test_disk_full_final_csv_keeps_checkpoints_and_does_not_publish(tmp_path, monkeypatch):
    old = tmp_path / JSON_NAME
    old.write_bytes(b'{"old":"complete"}')
    store = ResultStore(tmp_path, 'step2', {})
    checkpoint = store.save_factor('alpha001', STATS)
    def csv_disk_full(self, handle, **kwargs):
        handle.write('partly written')
        raise OSError(errno.ENOSPC, 'disk full')
    monkeypatch.setattr(pd.DataFrame, 'to_csv', csv_disk_full)
    with pytest.raises(OSError) as failure:
        _finalize(store)
    assert failure.value.errno == errno.ENOSPC
    assert _json(checkpoint)['stats'] == STATS
    assert _json(store.run_dir / 'run.json')['complete'] is False
    assert old.read_bytes() == b'{"old":"complete"}'
    assert not (store.run_dir / CSV_NAME).exists()
    assert not list(tmp_path.rglob('*.tmp'))


def test_complete_marker_failure_does_not_publish_or_lose_checkpoints(tmp_path, monkeypatch):
    store = ResultStore(tmp_path, 'step2', {})
    checkpoint = store.save_factor('alpha001', STATS)
    original_replace = result_store.os.replace
    def deny_complete(source, target):
        if Path(target) == store.run_dir / 'run.json':
            raise OSError(errno.ENOSPC, 'cannot save completion marker')
        return original_replace(source, target)
    monkeypatch.setattr(result_store.os, 'replace', deny_complete)
    with pytest.raises(OSError):
        _finalize(store)
    assert _json(checkpoint)['stats'] == STATS
    assert _json(store.run_dir / 'run.json')['complete'] is False
    assert not (tmp_path / JSON_NAME).exists()
    assert not list(tmp_path.rglob('*.tmp'))


def test_publish_disk_full_still_returns_complete_results(tmp_path, monkeypatch):
    store = ResultStore(tmp_path, 'step3', {})
    def disk_full(*args):
        raise OSError(errno.ENOSPC, 'disk full during compatibility copy')
    monkeypatch.setattr(result_store, '_atomic_copy', disk_full)
    saved = _finalize(store)
    assert saved['published'] is False
    assert len(saved['publish_errors']) == 3
    assert _json(saved['json']) == {'alpha001': STATS}
    assert saved['execution'].name == 'execution_step3.json'
    assert _json(store.run_dir / 'run.json')['complete'] is True
