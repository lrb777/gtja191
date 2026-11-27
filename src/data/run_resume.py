"""Validate small factor checkpoints before reusing results from a run."""
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd


def run_signature(stage, processed, horizons, backend, factor_names, extra_inputs=(), raw_cache_fingerprint=None):
    """Identify inputs and formula code without hashing multi-GB panel contents.

    File sizes and nanosecond modification times detect replaced input files.
    Formula/settings code is SHA256 hashed. Drive letters are deliberately not
    part of the signature, so the same USB files can move between E/G.
    """
    project = Path(__file__).resolve().parents[2]
    sources = [project / 'config' / 'settings.py', project / 'src' / 'execution.py',
               project / 'src' / 'data' / 'panel_utils.py']
    for relative in ('src/data/raw_cache.py', 'src/data/ic_reporting.py', 'src/data/result_store.py', 'src/data/run_resume.py'):
        path = project / relative
        if path.is_file():
            sources.append(path)
    for folder in ('src/lib', 'src/factors', 'src/cuda'):
        sources.extend(sorted((project / folder).glob('*.py')))
    script = 'step2_compute_and_evaluate.py' if stage == 'step2' else 'step3_neutralize_ic.py'
    code = hashlib.sha256()
    for source in sources:
        code.update(source.relative_to(project).as_posix().encode('utf-8'))
        code.update(source.read_bytes())
    core_digest = code.hexdigest()
    if stage == 'step3':
        neutral_source = project / 'src/data/neutral_cache.py'
        if neutral_source.is_file():
            code.update(neutral_source.read_bytes())
    code.update((project / 'scripts' / script).read_bytes())
    inputs = []
    paths = [Path(processed) / name for name in ('panel.npz', 'dates.npy', 'stocks.npy')]
    paths.extend(Path(path) for path in extra_inputs)
    for path in paths:
        stat = path.stat()
        entry = {'name': path.name, 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
        if path.suffix == '.npz':
            with zipfile.ZipFile(path) as archive:
                entry['members'] = [{'name': item.filename, 'size': item.file_size, 'crc32': item.CRC}
                                    for item in archive.infolist()]
        else:
            entry['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        inputs.append(entry)
    description = backend.describe()
    identity = {'stage': stage, 'inputs': inputs, 'code_sha256': code.hexdigest(),
                'core_code_sha256': core_digest,
                'horizons': list(horizons), 'backend': backend.name,
                'requested_backend': description.get('requested', backend.name),
                'device': description.get('device'),
                'numpy': np.__version__, 'pandas': pd.__version__,
                'factors': sorted(factor_names)}
    if stage == 'step3' and raw_cache_fingerprint is not None:
        identity['raw_cache_fingerprint'] = raw_cache_fingerprint
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode('utf-8')).hexdigest()
    return {'fingerprint': fingerprint, 'identity': identity}


def load_resume(run_dir, metadata, factor_names):
    """Only reuse completed factor records with matching input/code identity."""
    if run_dir is None:
        return {}
    run_dir = Path(run_dir).expanduser().resolve()
    manifest = json.loads((run_dir / 'run.json').read_text(encoding='utf-8'))
    if not isinstance(manifest, dict) or manifest.get('schema_version') != 1:
        raise ValueError('不支持的检查点清单格式。')
    saved_metadata = manifest.get('metadata', {})
    if not isinstance(saved_metadata, dict):
        raise ValueError('无效检查点元信息。')
    if saved_metadata.get('fingerprint') != metadata['fingerprint']:
        raise ValueError('恢复失败：面板文件、计算代码、收益周期或计算后端与原运行不同。请重新计算，不要混用检查点。')
    expected = set(factor_names)
    restored = {}
    for path in sorted((run_dir / 'factors').glob('*.json')):
        record = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(record, dict):
            raise ValueError(f'无效检查点记录：{path.name}')
        name = record.get('name')
        if name not in expected or path.stem != name:
            raise ValueError(f'无效检查点因子名称：{path.name}')
        if record.get('status') not in ('ok', 'invalid', 'error'):
            raise ValueError(f'无效检查点状态：{path.name}')
        if record.get('status') == 'error':
            continue  # Errors are retried, never treated as completed results.
        stats = record.get('stats')
        if not isinstance(stats, dict) or (record['status'] == 'ok' and not stats):
            raise ValueError(f'无效检查点统计：{path.name}')
        restored[name] = record
    return restored


def newest_raw_ic(output, default_path, metadata=None):
    """Prefer a newer completed Step2 run when a locked flat file stayed old."""
    output, default_path = Path(output), Path(default_path)
    candidates = []
    for manifest_path in (output / 'runs').glob('step2_*/run.json'):
        try:
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            if not isinstance(manifest, dict):
                continue
            result = manifest_path.parent / 'ic_results_3x3.json'
            compatible = True
            if metadata is not None:
                identity = metadata['identity']
                previous = manifest.get('metadata', {}).get('identity', {})
                relevant = lambda entries: [item for item in entries if item['name'] in ('panel.npz', 'dates.npy')]
                compatible = (previous.get('horizons') == identity['horizons']
                              and previous.get('core_code_sha256') == identity['core_code_sha256']
                              and relevant(previous.get('inputs', [])) == relevant(identity['inputs']))
            if (compatible and manifest.get('stage') == 'step2'
                    and manifest.get('complete') is True and result.is_file()):
                candidates.append(result)
        except (OSError, ValueError):
            continue
    return max(candidates, key=lambda p: p.stat().st_mtime_ns) if candidates else default_path
