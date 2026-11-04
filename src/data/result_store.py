"""Durable small result records and safe publication of completed runs.

The unique run directory is authoritative. Flat output files are compatibility
copies: a locked or read-only old file must never destroy newly computed data.
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from uuid import uuid4


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _atomic_write(path, writer, *, binary=False):
    """Write, flush and replace within one directory; preserve old on failure."""
    path = Path(path)
    options = {} if binary else {'encoding': 'utf-8', 'newline': ''}
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='wb' if binary else 'w', dir=path.parent,
            prefix=f'.{path.name}.', suffix='.tmp', delete=False, **options,
        ) as handle:
            temporary = Path(handle.name)
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                # Preserve the original failure, including PermissionError and
                # disk-full errors. Orphan temps are never complete checkpoints.
                pass


def _atomic_json(path, value):
    _atomic_write(path, lambda handle: json.dump(
        value, handle, ensure_ascii=False, indent=2, allow_nan=False,
    ))


def _atomic_copy(source, target):
    def copy(handle):
        with Path(source).open('rb') as original:
            shutil.copyfileobj(original, handle)
    _atomic_write(target, copy, binary=True)


def _artifact_name(name, suffix):
    # Reject Windows separators and drive paths even on a non-Windows machine.
    if (not isinstance(name, str)
            or re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name) is None
            or not name.endswith(suffix) or name == 'run.json'):
        raise ValueError(f'Invalid result filename: {name!r}')
    return name


class ResultStore:
    """Persist checkpoints before accepting a factor as completed.

    ``run.json`` keeps caller metadata under ``metadata``. Its ``complete`` flag
    becomes true only after every canonical run artifact has been saved.
    """

    def __init__(self, output, stage, run_metadata):
        if (not isinstance(stage, str)
                or re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*', stage) is None):
            raise ValueError(f'Invalid computation stage: {stage!r}')
        self.output = Path(output)
        self.stage = stage
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        self.run_dir = self.output / 'runs' / f'{stage}_{stamp}_{uuid4().hex[:8]}'
        self.run_dir.mkdir(parents=True, exist_ok=False)
        (self.run_dir / 'factors').mkdir()
        self._manifest = {
            'schema_version': 1,
            'stage': stage,
            'created_at': _utc_now(),
            'complete': False,
            'metadata': dict(run_metadata),
        }
        # This is an actual create/flush/replace preflight, not an unreliable
        # os.access check. Callers construct the store before expensive work.
        _atomic_json(self.run_dir / 'run.json', self._manifest)
        print(f'运行结果目录: {self.run_dir}', flush=True)

    def save_factor(self, name, stats, status='ok', error=None):
        if self._manifest['complete']:
            raise RuntimeError('A completed run cannot accept checkpoints.')
        if (not isinstance(name, str)
                or re.fullmatch(r'alpha[0-9]{2,3}', name) is None):
            raise ValueError(f'Invalid factor name: {name!r}')
        if status not in ('ok', 'invalid', 'error'):
            raise ValueError(f'Invalid factor status: {status!r}')
        record = {'name': name, 'stats': stats, 'status': status, 'error': error}
        path = self.run_dir / 'factors' / f'{name}.json'
        _atomic_json(path, record)
        return path

    def finalize(self, results, csv_frame, backend_info, json_name, csv_name):
        if self._manifest['complete']:
            raise RuntimeError('This run has already been finalized.')
        json_name = _artifact_name(json_name, '.json')
        csv_name = _artifact_name(csv_name, '.csv')
        execution_name = f'execution_{self.stage}.json'
        if json_name == execution_name:
            raise ValueError('Result and execution filenames must be distinct.')
        artifacts = {
            'json': self.run_dir / json_name,
            'csv': self.run_dir / csv_name,
            'execution': self.run_dir / execution_name,
        }
        _atomic_json(artifacts['json'], results)
        _atomic_write(artifacts['csv'], lambda handle: csv_frame.to_csv(handle, index=False))
        _atomic_json(artifacts['execution'], backend_info)
        manifest = dict(self._manifest)
        manifest.update({
            'complete': True,
            'completed_at': _utc_now(),
            'factor_count': len(results),
            'artifacts': {kind: path.name for kind, path in artifacts.items()},
        })
        # Complete is the commit marker. A failure above or here remains an
        # incomplete run with its earlier factor checkpoints available.
        _atomic_json(self.run_dir / 'run.json', manifest)
        self._manifest = manifest

        publish_errors = {}
        for source in artifacts.values():
            target = self.output / source.name
            try:
                _atomic_copy(source, target)
            except OSError as error:
                publish_errors[source.name] = str(error)
                print(
                    f'警告: 无法更新 {target}: {error}。'
                    f'完整新结果已保存在 {self.run_dir}',
                    file=sys.stderr, flush=True,
                )
        return {
            **artifacts, 'run_dir': self.run_dir,
            'published': not publish_errors, 'publish_errors': publish_errors,
        }
