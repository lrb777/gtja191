"""Saved holding windows determine benchmark endpoints, independent of spacing."""
import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


_SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'step4_export_curves.py'
_SPEC = importlib.util.spec_from_file_location('export_curves_horizon_under_test', _SCRIPT)
export_cli = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(export_cli)


@pytest.fixture
def saved():
    calendar = pd.bdate_range('2024-01-02', periods=31)
    signals = [0, 10]
    result = {
        'output_schema_version': 5,
        'holding_period_days': 10,
        'rebalance_days': 10,
        'total_periods': 2,
        'group_period_returns': [[.01, .02, .03, .04, .05]] * 2,
        'missing_diagnostics': {'rebalance_indices': signals},
        'holding_periods': [
            {'period': i + 1,
             'signal_date': str(calendar[t].date()),
             'entry_date': str(calendar[t + 1].date()),
             'exit_date': str(calendar[t + 10].date())}
            for i, t in enumerate(signals)],
    }
    return {'alpha70': result}, calendar


def test_schema3_legacy_defaults_to_five_without_guessing_signal_spacing(saved):
    _, calendar = saved
    legacy = {'alpha70': {'output_schema_version': 3,
                          'missing_diagnostics': {'rebalance_indices': [0, 10, 20]}}}
    assert export_cli.infer_horizon(legacy, calendar) == 5
    assert export_cli.infer_horizon(legacy, calendar, override=5) == 5
    with pytest.raises(ValueError, match='disagrees'):
        export_cli.infer_horizon(legacy, calendar, override=10)


def test_new_ten_day_metadata_agrees_with_saved_full_calendar_endpoints(saved):
    results, calendar = saved
    assert export_cli.infer_horizon(results, calendar, override=10) == 10


def test_ten_day_metadata_without_saved_periods_still_uses_ten(saved):
    results, calendar = saved
    del results['alpha70']['holding_periods']
    assert export_cli.infer_horizon(results, calendar) == 10


def test_schema4_dates_use_trading_days_without_metadata(saved):
    results, calendar = saved
    result = results['alpha70']
    result['output_schema_version'] = 4
    del result['holding_period_days'], result['rebalance_days']
    assert (pd.Timestamp(result['holding_periods'][0]['exit_date'])
            - pd.Timestamp(result['holding_periods'][0]['signal_date'])).days == 14
    assert export_cli.infer_horizon(results, calendar) == 10


def test_conflicting_factor_horizons_are_rejected_instead_of_silent_five_day_export(saved):
    results, calendar = saved
    results['alpha42'] = {'output_schema_version': 3}
    with pytest.raises(ValueError, match='Mixed holding horizons'):
        export_cli.infer_horizon(results, calendar)


@pytest.mark.parametrize('value', [True, False, 0, -1, 10., '10', None])
def test_invalid_saved_day_metadata_is_rejected(saved, value):
    results, calendar = saved
    results['alpha70']['holding_period_days'] = value
    with pytest.raises(ValueError, match='positive integer'):
        export_cli.infer_horizon(results, calendar)


@pytest.mark.parametrize('field', ['holding_period_days', 'rebalance_days'])
def test_conflicting_saved_metadata_and_dates_are_rejected(saved, field):
    results, calendar = saved
    results['alpha70'][field] = 5
    with pytest.raises(ValueError, match='inconsistent holding horizons'):
        export_cli.infer_horizon(results, calendar)


def test_conflicting_period_windows_are_rejected_even_without_metadata(saved):
    results, calendar = saved
    result = results['alpha70']
    del result['holding_period_days'], result['rebalance_days']
    result['holding_periods'][1]['exit_date'] = str(calendar[15].date())
    with pytest.raises(ValueError, match='inconsistent holding horizons'):
        export_cli.infer_horizon(results, calendar)


@pytest.mark.parametrize('field,value,match', [
    ('entry_date', '2024-01-04', 'entry t\\+1'),
    ('exit_date', '2024-01-06', 'absent from the full market calendar'),
    ('signal_date', 'invalid', 'invalid saved holding-period dates'),
])
def test_malformed_saved_endpoints_are_rejected(saved, field, value, match):
    results, calendar = saved
    results['alpha70']['holding_periods'][0][field] = value
    with pytest.raises(ValueError, match=match):
        export_cli.infer_horizon(results, calendar)


def test_saved_signal_indices_must_match_dates(saved):
    results, calendar = saved
    results['alpha70']['missing_diagnostics']['rebalance_indices'] = [1, 10]
    with pytest.raises(ValueError, match='signal_date disagrees'):
        export_cli.infer_horizon(results, calendar)


def test_saved_period_count_must_match_dates(saved):
    results, calendar = saved
    results['alpha70']['total_periods'] = 3
    with pytest.raises(ValueError, match='total_periods'):
        export_cli.infer_horizon(results, calendar)


@pytest.mark.parametrize('kind', ['duplicate', 'unsorted', 'invalid'])
def test_full_market_calendar_must_be_valid_for_date_offset_inference(saved, kind):
    results, calendar = saved
    values = calendar.tolist()
    if kind == 'duplicate':
        values[1] = values[0]
    elif kind == 'unsorted':
        values[1], values[2] = values[2], values[1]
    else:
        values[1] = pd.NaT
    with pytest.raises(ValueError, match='full market calendar'):
        export_cli.infer_horizon(results, values)


def test_explicit_override_cannot_change_saved_ten_day_endpoints(saved):
    results, calendar = saved
    with pytest.raises(ValueError, match='--horizon=5 disagrees'):
        export_cli.infer_horizon(results, calendar, override=5)


def test_cli_exports_saved_ten_day_index_endpoints_and_preserves_input(saved, tmp_path, monkeypatch):
    results, calendar = saved
    original = copy.deepcopy(results)
    processed = tmp_path / 'processed'
    processed.mkdir()
    np.save(processed / 'dates.npy', calendar.to_numpy())
    result_path = tmp_path / 'results.json'
    result_path.write_text(json.dumps(results), encoding='utf-8')
    opens = np.full(len(calendar), 100.)
    closes = np.full(len(calendar), 100.)
    # Using the former hardcoded five-day endpoints would produce -90% and -80%.
    closes[[5, 15]] = [10., 20.]
    closes[[10, 20]] = [110., 120.]
    monkeypatch.setattr(export_cli, 'DATA_PROCESSED', processed)
    monkeypatch.setattr(export_cli, 'load_benchmark', lambda *args: (opens, closes))
    manifest = export_cli.main([
        '--results', str(result_path), '--output-dir', str(tmp_path / 'report'),
        '--no-plots', '--horizon', '10'])
    wide = pd.read_csv(manifest['files']['period_returns'])
    assert manifest['horizon'] == 10
    assert wide['exit_date'].tolist() == [str(calendar[i].date()) for i in [10, 20]]
    np.testing.assert_allclose(wide['csi500_matched_return'], [.1, .2])
    assert json.loads(result_path.read_text(encoding='utf-8')) == original
