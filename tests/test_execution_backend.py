"""Backend selection and isolation must preserve the reference CPU path."""
import builtins
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.execution import ComputingBackend
from src.factors.alpha_001_050 import alpha14
from src.data.panel_utils import daily_rank_ic


def fractional_power_factor(base, exponent, **kw):
    return base ** exponent


def block_cupy(monkeypatch):
    original = builtins.__import__

    def without_cuda(name, *args, **kwargs):
        if name == 'cupy' or name.startswith('cupy.'):
            raise ImportError('Simulated machine without CuPy')
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', without_cuda)


def test_cpu_needs_no_cuda_installation(monkeypatch):
    block_cupy(monkeypatch)
    backend = ComputingBackend('cpu')
    values = np.arange(240, dtype=float).reshape(8, 30)
    data = {name: values for name in ('open', 'high', 'low', 'close', 'vol', 'amount', 'vwap')}
    actual = backend.factor(alpha14, data)
    np.testing.assert_array_equal(actual, alpha14(**data))
    np.testing.assert_array_equal(backend.daily_rank_ic(values, values),
                                  daily_rank_ic(values, values))
    assert backend.name == 'cpu'


def test_explicit_cuda_does_not_silently_run_on_cpu(monkeypatch):
    block_cupy(monkeypatch)
    with pytest.raises(RuntimeError, match='CUDA'):
        ComputingBackend('cuda')


def test_auto_fallback_is_visible_and_recorded(monkeypatch, capsys):
    block_cupy(monkeypatch)
    backend = ComputingBackend('auto')
    assert backend.name == 'cpu'
    assert backend.describe()['fallbacks'][0]['stage'] == 'initialization'
    assert 'CPU' in capsys.readouterr().out


def test_unknown_backend_rejected():
    with pytest.raises(ValueError):
        ComputingBackend('cdua')


@pytest.mark.parametrize('requested', ['cuda', 'auto'])
def test_gpu_error_stops_before_publishing_results(tmp_path, monkeypatch, requested):
    script = Path(__file__).resolve().parents[1] / 'scripts' / 'step2_compute_and_evaluate.py'
    spec = importlib.util.spec_from_file_location('cuda_failure_run', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    processed = tmp_path / 'processed'
    processed.mkdir()
    values = np.ones((30, 30))
    np.savez(processed / 'panel.npz', close=values, quote_open=values, quote_close=values,
             quote_valid=np.ones_like(values, dtype=bool),
             ipo_eligible=np.ones_like(values, dtype=bool), panel_schema_version=np.array(2),
             circ_mv=values * 1e8)
    np.save(processed / 'dates.npy', np.arange('2019-01-01', '2019-01-31', dtype='datetime64[D]'))
    stocks = [f'{index:06d}.SZ' for index in range(30)]
    np.save(processed / 'stocks.npy', np.array(stocks))
    output = tmp_path / 'output'

    class FailingCuda:
        name = 'cuda'

        def __init__(self, *args):
            pass

        def describe(self):
            return {'backend': 'cuda'}

        def factor(self, function, data):
            raise RuntimeError('Simulated GPU kernel failure')

    monkeypatch.setattr(module, 'DATA_PROCESSED', processed)
    monkeypatch.setattr(module, 'OUTPUT', output)
    monkeypatch.setattr(module, 'ComputingBackend', FailingCuda)
    monkeypatch.setattr(module, 'backend_arguments', lambda _: SimpleNamespace(backend=requested, device=0))
    monkeypatch.setattr(module, 'get_all_alpha_funcs', lambda: {'alpha01': lambda **kw: None})
    with pytest.raises(RuntimeError, match='Simulated GPU kernel failure'):
        module.main()
    assert not (output / 'ic_results_3x3.json').exists()
    assert not (output / 'factor_summary_3x3.csv').exists()
    assert not (output / 'ic_results_raw.json').exists()
    assert not (output / 'factor_summary_raw.csv').exists()
    assert not (output / 'ic_results_neutralized.json').exists()
    assert not (output / 'factor_summary_neutralized.csv').exists()
    import json
    runs = list((output / 'runs').iterdir())
    assert len(runs) == 1
    assert runs[0].name.startswith('step2_')
    assert json.loads((runs[0] / 'run.json').read_text(encoding='utf-8'))['complete'] is False
    assert json.loads((runs[0] / 'factors' / 'alpha01.json').read_text(encoding='utf-8'))['status'] == 'error'
    assert not (processed / 'factor_raw/latest.json').exists()


def test_cuda_does_not_replace_cpu_function_globals():
    pytest.importorskip('cupy')
    try:
        backend = ComputingBackend('cuda')
    except RuntimeError as exc:
        pytest.skip(str(exc))
    original_numpy = alpha14.__globals__['np']
    original_delay = alpha14.__globals__['DELAY']
    values = np.arange(240, dtype=float).reshape(8, 30)
    data = {name: values for name in ('open', 'high', 'low', 'close', 'vol', 'amount', 'vwap')}
    expected = alpha14(**data)
    np.testing.assert_array_equal(backend.factor(alpha14, data), expected)
    assert alpha14.__globals__['np'] is original_numpy
    assert alpha14.__globals__['DELAY'] is original_delay
    np.testing.assert_array_equal(alpha14(**data), expected)


def test_fractional_power_preserves_numpy_ties_and_ic():
    pytest.importorskip('cupy')
    try:
        backend = ComputingBackend('cuda')
    except RuntimeError as exc:
        pytest.skip(str(exc))
    # Mathematically identical powers round to the same NumPy float, while
    # libdevice pow may differ by one ulp and split the subsequent IC tie.
    base = np.array([[2/3, 4/9, 0.8, 0.7, 0.6] * 5] * 3)
    exponent = np.array([[2/21, 1/21, 0.3, 0.4, 0.5] * 5] * 3)
    expected = fractional_power_factor(base, exponent)
    actual = backend.factor(fractional_power_factor, {'base': base, 'exponent': exponent})
    np.testing.assert_array_equal(actual, expected)
    assert actual[0, 0] == actual[0, 1]
    returns = np.arange(actual.size, dtype=float).reshape(actual.shape)
    np.testing.assert_array_equal(backend.daily_rank_ic(actual, returns), daily_rank_ic(expected, returns))
    assert backend.describe()['cpu_compatibility']['factors'] == ['fractional_power_factor']
