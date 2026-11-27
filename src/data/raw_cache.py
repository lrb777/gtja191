"""Independent, lossless raw-factor cache with IC and coverage diagnostics.

Raw values retain their NaN and infinity values. Compression changes storage,
not factor semantics. A record is committed only after its files are durable.
"""
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace
import zipfile

import numpy as np
import pandas as pd

from .result_store import _atomic_json, _atomic_write
from .run_resume import run_signature


REPRESENTATION = 'raw_factor'


def coverage_columns(horizons):
    return ['finite', 'nan', 'pos_inf', 'neg_inf', 'signal_eligible_finite',
            *[f'joint_h{h}' for h in horizons]]


COVERAGE_COLUMNS = coverage_columns((5, 10))
_REBUILD = '请先运行 scripts/step2_compute_and_evaluate.py 重建原始因子缓存。'


def _read_json(path):
    try:
        value = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise ValueError(f'无法读取原始因子缓存清单 {path}。{_REBUILD}') from exc
    if not isinstance(value, dict):
        raise ValueError(f'无效原始因子缓存清单 {path}。{_REBUILD}')
    return value


def _digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def _identity(metadata):
    if not isinstance(metadata, dict) or not isinstance(metadata.get('identity'), dict):
        raise ValueError('原始缓存需要计算签名 identity。')
    expected = hashlib.sha256(json.dumps(metadata['identity'], sort_keys=True).encode('utf-8')).hexdigest()
    fingerprint = metadata.get('fingerprint')
    if (not isinstance(fingerprint, str) or re.fullmatch(r'[0-9a-f]{64}', fingerprint) is None
            or fingerprint != expected):
        raise ValueError('原始缓存 fingerprint 与 identity 不一致。')
    return fingerprint, metadata['identity']


class RawFactorCache:
    """A raw calculation version, independent of the neutralization method."""

    def __init__(self, processed, metadata, shape, horizons=(5, 10), *, _readonly=False):
        fingerprint, identity = _identity(metadata)
        self.metadata = dict(metadata)
        self.shape = tuple(shape)
        if (len(self.shape) != 2 or any(isinstance(n, bool) or not isinstance(n, (int, np.integer))
                                       or n < 0 for n in self.shape)):
            raise ValueError('原始缓存 shape 必须是非负二维整数形状。')
        self.shape = tuple(int(n) for n in self.shape)
        self.horizons = tuple(horizons)
        if (not self.horizons or len(set(self.horizons)) != len(self.horizons)
                or any(isinstance(h, bool) or not isinstance(h, (int, np.integer)) or h < 1
                       for h in self.horizons)
                or identity.get('horizons') != list(self.horizons)):
            raise ValueError('原始缓存收益周期与计算签名不一致。')
        self.horizons = tuple(int(h) for h in self.horizons)
        self.coverage_columns = coverage_columns(self.horizons)
        names = identity.get('factors')
        if (not isinstance(names, list)
                or any(not isinstance(name, str) or re.fullmatch(r'alpha[0-9]{2,3}', name) is None for name in names)
                or names != sorted(set(names))):
            raise ValueError('原始缓存需要有效且排序唯一的因子名称。')
        self.expected_factors = list(names)
        self.root = Path(processed) / 'factor_raw'
        self.path = self.root / fingerprint
        self._readonly = _readonly
        self._verified = {}
        manifest = self.path / 'manifest.json'
        if manifest.exists():
            self._manifest = _read_json(manifest)
            self._check_manifest()
        elif _readonly:
            raise ValueError(f'原始缓存未完成或不存在。{_REBUILD}')
        else:
            (self.path / 'records').mkdir(parents=True, exist_ok=True)
            self._manifest = dict(schema_version=1, factor_representation=REPRESENTATION,
                                  metadata=dict(metadata), shape=list(self.shape),
                                  horizons=list(self.horizons), expected_factors=self.expected_factors,
                                  coverage_columns=self.coverage_columns, complete=False)
            _atomic_json(manifest, self._manifest)

    def _check_manifest(self):
        manifest = self._manifest
        saved = manifest.get('metadata', {})
        _identity(saved)
        if (manifest.get('schema_version') != 1 or manifest.get('factor_representation') != REPRESENTATION
                or saved.get('fingerprint') != self.metadata['fingerprint']
                or saved.get('identity') != self.metadata['identity']
                or manifest.get('shape') != list(self.shape)
                or manifest.get('horizons') != list(self.horizons)
                or manifest.get('expected_factors') != self.expected_factors
                or manifest.get('coverage_columns') != self.coverage_columns
                or not isinstance(manifest.get('complete'), bool)):
            raise ValueError(f'原始缓存版本、输入或形状不一致。{_REBUILD}')

    def _name(self, name):
        if name not in self.expected_factors:
            raise ValueError(f'因子不属于当前原始缓存版本: {name!r}')

    def _record(self, name):
        self._name(name)
        path = self.path / 'records' / f'{name}.json'
        if not path.exists():
            return None
        record = _read_json(path)
        if (record.get('name') != name or record.get('fingerprint') != self.metadata['fingerprint']
                or record.get('status') not in ('ok', 'invalid', 'error')):
            raise ValueError(f'原始因子记录损坏: {name}。{_REBUILD}')
        return record

    def _file_spec(self, path, array=None):
        stat = path.stat()
        spec = dict(name=path.name, size=stat.st_size, sha256=_digest(path))
        if array is not None:
            spec.update(shape=list(array.shape), dtype=str(array.dtype))
        self._verified[path.name] = (stat.st_size, stat.st_mtime_ns, spec['sha256'])
        return spec

    def _verify_file(self, spec, name, shape=None, dtype=None, compressed=False):
        if (not isinstance(spec, dict) or spec.get('name') != name
                or re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name) is None):
            raise ValueError(f'原始缓存文件校验信息无效。{_REBUILD}')
        if shape is not None and (spec.get('shape') != list(shape) or spec.get('dtype') != str(np.dtype(dtype))):
            raise ValueError(f'原始缓存数组形状或类型不一致: {name}。{_REBUILD}')
        path = self.path / name
        try:
            stat = path.stat()
            identity = (stat.st_size, stat.st_mtime_ns, spec.get('sha256'))
            if stat.st_size != spec.get('size'):
                raise ValueError('file size mismatch')
            if self._verified.get(name) != identity:
                if _digest(path) != spec.get('sha256'):
                    raise ValueError('SHA256 mismatch')
                if shape is not None:
                    if compressed:
                        # Read only the .npy header, not a second large matrix.
                        with zipfile.ZipFile(path) as archive:
                            if archive.namelist() != ['factor.npy']:
                                raise ValueError('unexpected compressed members')
                            with archive.open('factor.npy') as handle:
                                version = np.lib.format.read_magic(handle)
                                reader = {(1, 0): np.lib.format.read_array_header_1_0,
                                          (2, 0): np.lib.format.read_array_header_2_0}.get(version)
                                if reader is None:
                                    raise ValueError('unsupported npy header')
                                actual_shape, _, actual_dtype = reader(handle)
                    else:
                        values = np.load(path, mmap_mode='r', allow_pickle=False)
                        actual_shape, actual_dtype = values.shape, values.dtype
                        del values
                    if tuple(actual_shape) != tuple(shape) or actual_dtype != np.dtype(dtype):
                        raise ValueError('array shape or dtype mismatch')
                after = path.stat()
                if (after.st_size, after.st_mtime_ns) != (stat.st_size, stat.st_mtime_ns):
                    raise ValueError('file changed during verification')
                self._verified[name] = identity
        except (OSError, ValueError, EOFError, zipfile.BadZipFile) as exc:
            raise ValueError(f'原始缓存文件丢失或损坏: {name}。{_REBUILD}') from exc
        return path

    def _write_array(self, name, values, dtype=np.float64):
        values = np.asarray(values, dtype=dtype)
        path = self.path / name
        _atomic_write(path, lambda handle: np.save(handle, values, allow_pickle=False), binary=True)
        return self._file_spec(path, values)

    def load(self, name):
        record = self._record(name)
        if record is None or record['status'] == 'error':
            if self._manifest['complete']:
                raise ValueError(f'已完成原始缓存的因子记录丢失或损坏: {name}。{_REBUILD}')
            return None
        result = dict(status=record['status'], error=record.get('error'), ic=None, coverage=None)
        if record['status'] == 'ok' and not all(key in record for key in ('factor', 'ic', 'coverage')):
            raise ValueError(f'成功原始因子缺少数组: {name}。{_REBUILD}')
        if 'factor' in record:
            self._verify_file(record['factor'], f'{name}.npz', self.shape, np.float64, compressed=True)
        if 'ic' in record:
            path = self._verify_file(record['ic'], f'{name}_ic.npy', (self.shape[0], len(self.horizons)), np.float64)
            result['ic'] = np.load(path, allow_pickle=False)
        if 'coverage' in record:
            path = self._verify_file(record['coverage'], f'{name}_coverage.npy',
                                     (self.shape[0], len(self.coverage_columns)), np.int64)
            result['coverage'] = np.load(path, allow_pickle=False)
        return result

    def save(self, name, factor, ic, status='ok', error=None, coverage=None):
        self._name(name)
        if self._readonly or self._manifest['complete']:
            raise RuntimeError('已完成或只读的原始缓存不能写入因子。')
        if status not in ('ok', 'invalid', 'error'):
            raise ValueError(f'无效原始因子状态: {status!r}')
        record = dict(name=name, fingerprint=self.metadata['fingerprint'], status=status, error=error)
        if status == 'ok' and factor is None:
            raise ValueError('成功因子必须保存原始矩阵。')
        if status != 'error' and factor is not None:
            factor = np.asarray(factor, dtype=np.float64)
            if factor.shape != self.shape or np.shape(coverage) != (self.shape[0], len(self.coverage_columns)):
                raise ValueError('原始因子或coverage数组形状错误；保存矩阵需要逐日coverage。')
            given = np.asarray(coverage)
            if (not np.issubdtype(given.dtype, np.integer) or np.any(given < 0)
                    or np.any(given[:, :4].sum(axis=1) != self.shape[1])
                    or np.any(given[:, 4:] > given[:, :1])):
                raise ValueError('原始因子coverage计数无效。')
            if ic is None:
                ic = np.full((self.shape[0], len(self.horizons)), np.nan)
            if np.shape(ic) != (self.shape[0], len(self.horizons)):
                raise ValueError('原始IC数组形状错误。')
            path = self.path / f'{name}.npz'
            temporary = path.with_name(f'.{path.name}.tmp.npz')
            try:
                np.savez_compressed(temporary, factor=factor)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
            record['factor'] = self._file_spec(path, factor)
            record['ic'] = self._write_array(f'{name}_ic.npy', ic)
            record['coverage'] = self._write_array(f'{name}_coverage.npy', given, np.int64)
        elif status != 'error' and (ic is not None or coverage is not None):
            raise ValueError('缺少原始矩阵时不能单独保存IC或coverage。')
        _atomic_json(self.path / 'records' / f'{name}.json', record)

    def load_factor(self, name):
        record = self._record(name)
        if record is None or record['status'] == 'error' or 'factor' not in record:
            raise ValueError(f'原始因子矩阵不可用: {name}。{_REBUILD}')
        path = self._verify_file(record['factor'], f'{name}.npz', self.shape, np.float64, compressed=True)
        try:
            with np.load(path, allow_pickle=False) as archive:
                result = archive['factor']
        except (OSError, ValueError, EOFError, zipfile.BadZipFile) as exc:
            raise ValueError(f'原始因子矩阵无法解压: {name}。{_REBUILD}') from exc
        return result

    def load_artifact(self, filename):
        if not self._manifest['complete']:
            raise ValueError(f'原始缓存未完成。{_REBUILD}')
        spec = self._manifest.get('artifacts', {}).get(filename)
        shape = spec.get('shape') if isinstance(spec, dict) else None
        dtype = spec.get('dtype') if isinstance(spec, dict) else None
        return self._verify_file(spec, filename, shape, dtype)

    def finalize(self, dates):
        if self._readonly:
            raise RuntimeError('只读的原始缓存不能发布。')
        dates = pd.DatetimeIndex(pd.to_datetime(dates))
        if len(dates) != self.shape[0] or dates.hasnans or not dates.is_unique or not dates.is_monotonic_increasing:
            raise ValueError('原始缓存日期轴必须与面板一致、有效、升序且不重复。')
        loaded = {name: self.load(name) for name in self.expected_factors}
        missing = [name for name, record in loaded.items() if record is None]
        if missing:
            raise ValueError(f'原始缓存尚有未完成或报错因子: {", ".join(missing)}；本次不发布缓存。')
        if self._manifest['complete']:
            for filename in self._manifest.get('artifacts', {}):
                self.load_artifact(filename)
            _atomic_json(self.root / 'latest.json', dict(fingerprint=self.metadata['fingerprint']))
            return self.path
        columns = [name for name, record in loaded.items() if record['ic'] is not None]
        artifacts = {}
        for column, horizon in enumerate(self.horizons):
            values = np.column_stack([loaded[name]['ic'][:, column] for name in columns]) if columns else np.empty((self.shape[0], 0))
            filename = f'ic_h{horizon}.npy'
            artifacts[filename] = self._write_array(filename, values)
        summary = []
        for name, record in loaded.items():
            row = dict(factor=name, status=record['status'], error=record['error'])
            coverage, ic = record['coverage'], record['ic']
            if coverage is not None:
                finite = coverage[:, 0]
                row.update(n_days_any_finite=int((finite > 0).sum()), n_days_zero_finite=int((finite == 0).sum()),
                           n_days_all_finite=int((finite == self.shape[1]).sum()),
                           min_finite=int(finite.min()) if len(finite) else 0,
                           max_finite=int(finite.max()) if len(finite) else 0,
                           nan_count=int(coverage[:, 1].sum()),
                           inf_count=int(coverage[:, 2:4].sum()))
            if ic is not None:
                row.update({f'n_valid_ic_h{h}': int(np.isfinite(ic[:, idx]).sum())
                            for idx, h in enumerate(self.horizons)})
            summary.append(row)
        for filename, value in (('daily_ic_columns.json', columns),
                                ('coverage_columns.json', self.coverage_columns)):
            path = self.path / filename
            _atomic_json(path, value)
            artifacts[filename] = self._file_spec(path)
        path = self.path / 'coverage_summary.csv'
        _atomic_write(path, lambda handle: pd.DataFrame(summary).to_csv(handle, index=False))
        artifacts[path.name] = self._file_spec(path)
        manifest = dict(self._manifest, complete=True, artifacts=artifacts, available_factors=columns)
        _atomic_json(self.path / 'manifest.json', manifest)
        self._manifest = manifest
        _atomic_json(self.root / 'latest.json', dict(fingerprint=self.metadata['fingerprint']))
        return self.path


def open_raw_cache(processed, factor_names, horizons=(5, 10)):
    """Validate a completed raw version without any neutralization dependency."""
    root = Path(processed) / 'factor_raw'
    pointer = _read_json(root / 'latest.json')
    fingerprint = pointer.get('fingerprint')
    if not isinstance(fingerprint, str) or re.fullmatch(r'[0-9a-f]{64}', fingerprint) is None:
        raise ValueError(f'原始缓存指针无效。{_REBUILD}')
    manifest = _read_json(root / fingerprint / 'manifest.json')
    if manifest.get('complete') is not True:
        raise ValueError(f'原始缓存未完成。{_REBUILD}')
    metadata = manifest.get('metadata', {})
    saved, identity = _identity(metadata)
    if saved != fingerprint:
        raise ValueError(f'原始缓存指针与清单不一致。{_REBUILD}')
    backend = SimpleNamespace(name=identity.get('backend'), describe=lambda: {
        'requested': identity.get('requested_backend', identity.get('backend')), 'device': identity.get('device')})
    current = run_signature('step2', processed, horizons, backend, factor_names)
    if current.get('fingerprint') != fingerprint or current.get('identity') != identity:
        raise ValueError(f'原始缓存与当前面板、股票轴、因子公式、收益周期或环境不一致。{_REBUILD}')
    return RawFactorCache(processed, metadata, manifest.get('shape', ()), horizons, _readonly=True)
