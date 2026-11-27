"""Versioned, atomic caches of neutralized factors and their daily Rank IC.

The factor record is the per-factor commit marker. The complete manifest and
latest pointer are only published after every expected factor has a non-error
record. Old raw-factor caches are deliberately outside this namespace.
"""
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .result_store import _atomic_json, _atomic_write
from .run_resume import run_signature
from .raw_cache import open_raw_cache


REPRESENTATION = 'industry_size_ols_residual'
_REBUILD = '请先运行Step2保存原始缓存，再运行 scripts/step3_neutralize_ic.py 重建中性化缓存。'


def _read_json(path):
    try:
        value = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise ValueError(f'无法读取中性化缓存清单 {path}。{_REBUILD}') from exc
    if not isinstance(value, dict):
        raise ValueError(f'无效中性化缓存清单 {path}。{_REBUILD}')
    return value


def _digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _metadata_identity(metadata):
    if not isinstance(metadata, dict) or not isinstance(metadata.get('identity'), dict):
        raise ValueError('缓存需要有效的计算签名 identity。')
    fingerprint = metadata.get('fingerprint')
    calculated = hashlib.sha256(json.dumps(metadata['identity'], sort_keys=True).encode('utf-8')).hexdigest()
    if not isinstance(fingerprint, str) or re.fullmatch(r'[0-9a-f]{64}', fingerprint) is None or fingerprint != calculated:
        raise ValueError('缓存计算签名 fingerprint 与 identity 不一致。')
    return fingerprint, metadata['identity']


class NeutralFactorCache:
    """Persist one calculation version without retaining large factor arrays."""

    def __init__(self, processed, metadata, shape, horizons=(5, 10), *, _readonly=False):
        fingerprint, identity = _metadata_identity(metadata)
        self.metadata = dict(metadata)
        self.shape = tuple(shape)
        if len(self.shape) != 2 or any(isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0 for n in self.shape):
            raise ValueError('因子缓存 shape 必须是非负二维整数形状。')
        self.shape = tuple(int(n) for n in self.shape)
        self.horizons = tuple(horizons)
        if (not self.horizons or len(set(self.horizons)) != len(self.horizons)
                or any(isinstance(h, bool) or not isinstance(h, (int, np.integer)) or h < 1 for h in self.horizons)):
            raise ValueError('缓存收益周期必须是互不重复的正整数。')
        self.horizons = tuple(int(h) for h in self.horizons)
        if identity.get('horizons') != list(self.horizons):
            raise ValueError('缓存收益周期与计算签名不一致。')
        expected = identity.get('factors')
        if (not isinstance(expected, list) or expected != sorted(set(expected))
                or any(not isinstance(name, str) or re.fullmatch(r'alpha[0-9]{2,3}', name) is None for name in expected)):
            raise ValueError('缓存需要计算签名中的有效因子名称列表。')
        self.expected_factors = list(expected)
        self.root = Path(processed) / 'factor_neutralized'
        self.path = self.root / fingerprint
        self._readonly = _readonly
        self._verified = {}
        manifest_path = self.path / 'manifest.json'
        if manifest_path.exists():
            manifest = _read_json(manifest_path)
            self._check_manifest(manifest)
            self._manifest = manifest
        elif _readonly:
            raise ValueError(f'中性化缓存未完成或不存在。{_REBUILD}')
        else:
            (self.path / 'records').mkdir(parents=True, exist_ok=True)
            self._manifest = {
                'schema_version': 1,
                'factor_representation': REPRESENTATION,
                'metadata': dict(metadata),
                'shape': list(self.shape),
                'horizons': list(self.horizons),
                'expected_factors': self.expected_factors,
                'complete': False,
            }
            _atomic_json(manifest_path, self._manifest)

    def _check_manifest(self, manifest):
        saved = manifest.get('metadata', {})
        try:
            _metadata_identity(saved)
        except ValueError as exc:
            raise ValueError(f'中性化缓存元信息损坏。{_REBUILD}') from exc
        if (manifest.get('schema_version') != 1
                or manifest.get('factor_representation') != REPRESENTATION
                or saved.get('fingerprint') != self.metadata['fingerprint']
                or saved.get('identity') != self.metadata['identity']
                or manifest.get('shape') != list(self.shape)
                or manifest.get('horizons') != list(self.horizons)
                or manifest.get('expected_factors') != self.expected_factors
                or not isinstance(manifest.get('complete'), bool)):
            raise ValueError(f'中性化缓存版本、输入、形状或计算规则不一致。{_REBUILD}')

    def _name(self, name):
        if name not in self.expected_factors:
            raise ValueError(f'因子不属于当前缓存版本: {name!r}')
        return name

    def _record(self, name):
        self._name(name)
        path = self.path / 'records' / f'{name}.json'
        if not path.exists():
            return None
        record = _read_json(path)
        if (record.get('name') != name or record.get('fingerprint') != self.metadata['fingerprint']
                or record.get('status') not in ('ok', 'invalid', 'error')):
            raise ValueError(f'因子缓存记录损坏: {name}。{_REBUILD}')
        return record

    def _verify_file(self, spec, *, expected_name=None, expected_shape=None):
        if not isinstance(spec, dict):
            raise ValueError(f'中性化缓存缺少文件校验信息。{_REBUILD}')
        filename = spec.get('name')
        if (not isinstance(filename, str) or re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', filename) is None
                or expected_name is not None and filename != expected_name):
            raise ValueError(f'中性化缓存文件名不合法。{_REBUILD}')
        if expected_shape is not None and (spec.get('shape') != list(expected_shape) or spec.get('dtype') != 'float64'):
            raise ValueError(f'中性化缓存数组形状或类型不一致: {filename}。{_REBUILD}')
        path = self.path / filename
        try:
            stat = path.stat()
            identity = (stat.st_size, stat.st_mtime_ns, spec.get('sha256'))
            if stat.st_size != spec.get('size'):
                raise ValueError('file size mismatch')
            if self._verified.get(filename) != identity:
                if _digest(path) != spec.get('sha256'):
                    raise ValueError('SHA256 mismatch')
                after = path.stat()
                if (after.st_size, after.st_mtime_ns) != (stat.st_size, stat.st_mtime_ns):
                    raise ValueError('file changed during verification')
                if expected_shape is not None:
                    array = np.load(path, mmap_mode='r', allow_pickle=False)
                    if array.shape != tuple(expected_shape) or array.dtype != np.dtype('float64'):
                        raise ValueError('array shape or dtype mismatch')
                    del array
                self._verified[filename] = identity
        except (OSError, ValueError, EOFError) as exc:
            raise ValueError(f'中性化缓存文件丢失或损坏: {filename}。{_REBUILD}') from exc
        return path

    def _file_spec(self, path, array=None):
        stat = path.stat()
        spec = {'name': path.name, 'size': stat.st_size, 'sha256': _digest(path)}
        if array is not None:
            spec.update(shape=list(array.shape), dtype=str(array.dtype))
        self._verified[path.name] = (stat.st_size, stat.st_mtime_ns, spec['sha256'])
        return spec

    def _write_array(self, name, value):
        path = self.path / name
        value = np.asarray(value, dtype=np.float64)
        _atomic_write(path, lambda handle: np.save(handle, value, allow_pickle=False), binary=True)
        return self._file_spec(path, value)

    def load(self, name):
        record = self._record(name)
        if record is None or record['status'] == 'error':
            if self._manifest['complete']:
                raise ValueError(f'已完成中性化缓存的因子记录丢失或损坏: {name}。{_REBUILD}')
            return None
        result = {'status': record['status'], 'error': record.get('error'), 'ic': None}
        if record['status'] == 'ok':
            self._verify_file(record.get('factor'), expected_name=f'{name}.npy', expected_shape=self.shape)
            path = self._verify_file(record.get('ic'), expected_name=f'{name}_ic.npy',
                                     expected_shape=(self.shape[0], len(self.horizons)))
            result['ic'] = np.load(path, allow_pickle=False)
        return result

    def save(self, name, factor, ic, status='ok', error=None):
        self._name(name)
        if self._readonly or self._manifest['complete']:
            raise RuntimeError('已完成或只读的中性化缓存不能写入因子。')
        if status not in ('ok', 'invalid', 'error'):
            raise ValueError(f'无效因子缓存状态: {status!r}')
        record = {'name': name, 'fingerprint': self.metadata['fingerprint'], 'status': status, 'error': error}
        if status == 'ok':
            if np.shape(factor) != self.shape or np.shape(ic) != (self.shape[0], len(self.horizons)):
                raise ValueError(f'因子或IC数组形状错误: {name}')
            record['factor'] = self._write_array(f'{name}.npy', factor)
            record['ic'] = self._write_array(f'{name}_ic.npy', ic)
        # Only this marker makes the arrays reusable after interruption.
        _atomic_json(self.path / 'records' / f'{name}.json', record)

    def load_factor(self, name, mmap_mode='r'):
        record = self._record(name)
        if record is None or record['status'] != 'ok':
            raise ValueError(f'中性化因子不可用: {name}。{_REBUILD}')
        path = self._verify_file(record.get('factor'), expected_name=f'{name}.npy', expected_shape=self.shape)
        return np.load(path, mmap_mode=mmap_mode, allow_pickle=False)

    def load_artifact(self, filename):
        if not self._manifest['complete']:
            raise ValueError(f'中性化缓存未完成。{_REBUILD}')
        artifacts = self._manifest.get('artifacts', {})
        if filename not in artifacts:
            raise ValueError(f'中性化缓存没有文件 {filename!r}。{_REBUILD}')
        spec = artifacts[filename]
        expected_shape = tuple(spec['shape']) if isinstance(spec, dict) and 'shape' in spec else None
        return self._verify_file(spec, expected_name=filename, expected_shape=expected_shape)

    def finalize(self, dates):
        if self._readonly:
            raise RuntimeError('只读的中性化缓存不能发布。')
        date_index = pd.DatetimeIndex(pd.to_datetime(dates))
        if (len(date_index) != self.shape[0] or date_index.hasnans
                or not date_index.is_unique or not date_index.is_monotonic_increasing):
            raise ValueError('缓存日期轴必须与面板一致、有效、升序且不重复。')
        records = {}
        missing = []
        for name in self.expected_factors:
            record = self.load(name)
            if record is None:
                missing.append(name)
            elif record['status'] == 'ok':
                records[name] = record
        if missing:
            raise ValueError(f'中性化缓存尚有未完成或报错因子: {", ".join(missing)}；本次不发布缓存。')
        if self._manifest['complete']:
            for filename in self._manifest.get('artifacts', {}):
                self.load_artifact(filename)
            _atomic_json(self.root / 'latest.json', {'fingerprint': self.metadata['fingerprint']})
            return self.path
        if 5 not in self.horizons:
            raise ValueError('轮动缓存需要五日IC。')
        columns = list(records)
        artifacts = {}
        matrices = {}
        for idx, horizon in enumerate(self.horizons):
            matrix = np.column_stack([records[name]['ic'][:, idx] for name in columns]) if columns else np.empty((self.shape[0], 0))
            filename = f'ic_h{horizon}.npy'
            artifacts[filename] = self._write_array(filename, matrix)
            matrices[horizon] = matrix
        sampled = np.full(matrices[5].shape, np.nan)
        sampled[::5] = matrices[5][::5]
        artifacts['daily_ic.npy'] = self._write_array('daily_ic.npy', sampled)
        training = (date_index >= pd.Timestamp('2016-01-01')) & (date_index < pd.Timestamp('2021-01-01'))
        sample_ic = {}
        for idx, name in enumerate(columns):
            values = sampled[training, idx]
            values = values[np.isfinite(values)]
            sample_ic[name] = float(values.mean()) if len(values) else 0.0
        for filename, value in (('daily_ic_columns.json', columns), ('sample_ic.json', sample_ic)):
            path = self.path / filename
            _atomic_json(path, value)
            artifacts[filename] = self._file_spec(path)
        manifest = dict(self._manifest)
        manifest.update(complete=True, artifacts=artifacts, available_factors=columns,
                        ic_sample_step=5, direction_training_start='2016-01-01',
                        direction_training_end_exclusive='2021-01-01')
        _atomic_json(self.path / 'manifest.json', manifest)
        self._manifest = manifest
        _atomic_json(self.root / 'latest.json', {'fingerprint': self.metadata['fingerprint']})
        return self.path


def open_neutral_cache(processed, raw, factor_names, horizons=(5, 10)):
    """Open the completed cache only if it matches current inputs and code."""
    root = Path(processed) / 'factor_neutralized'
    pointer = _read_json(root / 'latest.json')
    fingerprint = pointer.get('fingerprint')
    if not isinstance(fingerprint, str) or re.fullmatch(r'[0-9a-f]{64}', fingerprint) is None:
        raise ValueError(f'中性化缓存指针无效。{_REBUILD}')
    manifest = _read_json(root / fingerprint / 'manifest.json')
    if manifest.get('complete') is not True:
        raise ValueError(f'中性化缓存未完成。{_REBUILD}')
    metadata = manifest.get('metadata', {})
    saved_fingerprint, identity = _metadata_identity(metadata)
    if fingerprint != saved_fingerprint:
        raise ValueError(f'中性化缓存指针与清单不一致。{_REBUILD}')
    backend = SimpleNamespace(name=identity.get('backend'), describe=lambda: {
        'requested': identity.get('requested_backend', identity.get('backend')),
        'device': identity.get('device'),
    })
    source = open_raw_cache(processed, factor_names, horizons)
    current = run_signature('step3', processed, horizons, backend, factor_names,
                            (Path(raw) / '申万一级行业分类_最新版.csv',),
                            raw_cache_fingerprint=source.metadata['fingerprint'])
    if current.get('fingerprint') != fingerprint or current.get('identity') != identity:
        raise ValueError(f'中性化缓存与当前面板、行业分类、公式、收益周期或环境不一致。{_REBUILD}')
    return NeutralFactorCache(processed, metadata, manifest.get('shape', ()), horizons, _readonly=True)
