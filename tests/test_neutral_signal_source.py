"""Signal selection must use IC and scores from the same neutralized batch."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts import step6_multifactor_rotor_signals as step6


def setup_signals(tmp_path, monkeypatch):
    processed = tmp_path / 'processed'
    processed.mkdir()
    dates = pd.bdate_range('2020-12-14', periods=61).to_numpy()
    stocks = np.array([f'{i:06d}.SZ' for i in range(30)])
    np.save(processed / 'dates.npy', dates)
    np.save(processed / 'stocks.npy', stocks)
    legacy = processed / 'factor_all'
    legacy.mkdir()
    scores = np.tile(np.arange(30, dtype=float), (61, 1))
    np.save(legacy / 'alpha01.npy', -scores)
    path = processed / 'test_neutral_batch'
    path.mkdir()
    sampled_ic = np.full((61, 2), np.nan)
    sampled_ic[::5] = [-0.20, 0.05]
    np.save(path / 'daily_ic.npy', sampled_ic)
    (path / 'daily_ic_columns.json').write_text(json.dumps(['alpha01', 'alpha02']), encoding='utf-8')
    (path / 'sample_ic.json').write_text(json.dumps({'alpha01': -0.1, 'alpha02': 0.1}), encoding='utf-8')
    loads = []
    cache = SimpleNamespace(
        path=path, metadata={'fingerprint': 'f' * 64},
        load_artifact=lambda filename: path / filename,
        load_factor=lambda name: loads.append(name) or scores,
    )

    def unused_factor(**data):
        pytest.fail('Signal generation must not calculate raw factor values')

    monkeypatch.setattr(step6, 'DATA_PROCESSED', processed)
    monkeypatch.setattr(step6, 'OUTPUT', tmp_path / 'output')
    monkeypatch.setattr(step6, 'TOP_N', 2)
    monkeypatch.setattr(step6, 'CANDIDATE_N', 5)
    monkeypatch.setattr(step6, 'get_all_alpha_funcs', lambda: {'alpha01': unused_factor, 'alpha02': unused_factor})
    monkeypatch.setattr(step6, 'open_neutral_cache', lambda *args: cache)
    monkeypatch.setattr(sys, 'argv', ['step6', '--lookback', '20'])
    return cache, loads, tmp_path / 'output/goldminer_multifactor/signals'


def test_negative_ic_uses_neutral_scores_and_preserves_sampling_direction(tmp_path, monkeypatch):
    cache, loads, output = setup_signals(tmp_path, monkeypatch)
    step6.main()
    targets = pd.read_csv(output / 'targets.csv')
    first = targets[targets.period_id == 1].sort_values('rank')
    assert first.local_symbol.tolist() == [f'{i:06d}.SZ' for i in range(5)]
    assert first.factor_value.tolist() == list(range(5))
    assert set(targets.factor) == {'alpha01'}
    assert loads == ['alpha01']
    manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['factor_representation'] == 'industry_size_ols_residual'
    assert manifest['factor_cache_fingerprint'] == cache.metadata['fingerprint']
    assert manifest['ic_sample_step'] == 5
    assert manifest['top_n'] == 2


def test_missing_neutral_cache_does_not_fall_back_to_raw(tmp_path, monkeypatch):
    _, _, output = setup_signals(tmp_path, monkeypatch)

    def missing(*args):
        raise ValueError('Run Step2 for a compatible neutralized cache')

    monkeypatch.setattr(step6, 'open_neutral_cache', missing)
    with pytest.raises(ValueError, match='Step2'):
        step6.main()
    assert not output.exists()
