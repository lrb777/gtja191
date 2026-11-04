"""Explicit CPU/CUDA execution without changing the reference factor formulas.

CUDA functions get a private globals dictionary: NumPy expressions and operator
names resolve to CuPy implementations. Original CPU functions stay untouched.
Data supplied to one backend instance must remain unchanged during the run.
"""
import argparse
import ast
import builtins
from contextlib import nullcontext
import inspect
import textwrap
import types

import numpy as np

from src.data.panel_utils import daily_rank_ic


class _CudaNumpy:
    def __init__(self, cupy):
        self._cupy = cupy

    def __getattr__(self, name):
        # CuPy arithmetic already implements IEEE NaN/Inf; it does not support
        # NumPy's floating-point warning flags. Do not change array values.
        if name == 'errstate':
            return lambda **kwargs: nullcontext()
        if name == 'power':
            from src.cuda.power import numpy_power
            return numpy_power
        return getattr(self._cupy, name)


class _PowerDispatch(ast.NodeTransformer):
    """Preserve the formula, dispatching ** through the compatibility bridge."""
    def visit_BinOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, ast.Pow):
            return ast.copy_location(ast.Call(func=ast.Name(id='_numpy_power_operator', ctx=ast.Load()),
                                              args=[node.left, node.right], keywords=[]), node)
        return node


class ComputingBackend:
    def __init__(self, mode='cpu', device=0):
        if mode not in ('cpu', 'cuda', 'auto'):
            raise ValueError('backend must be cpu, cuda or auto')
        self.requested = mode
        self.name = 'cpu'
        self.device_info = None
        self.fallbacks = []
        self._cp = None
        self._functions = {}
        self._source_data = None
        self._device_data = {}
        self._device_id = device
        self._power_factors = set()
        self._power_calls = 0
        if mode != 'cpu':
            try:
                import cupy as cp
                if cp.cuda.runtime.getDeviceCount() <= device or device < 0:
                    raise RuntimeError(f'CUDA device {device} does not exist')
                with cp.cuda.Device(device):
                    # Exercise NVRTC and the runtime, not just driver detection.
                    probe = cp.arange(4, dtype=cp.float64)
                    if float(cp.sum(probe * probe).get()) != 14:
                        raise RuntimeError('CUDA startup computation failed')
                    from src.cuda.ts_operators import SUM, SMA
                    from src.cuda.cross_section import RANK, REGBETA
                    smoke = cp.arange(6, dtype=cp.float64).reshape(3, 2)
                    SUM(smoke, 2)
                    SMA(smoke, 2, 1)
                    RANK(smoke)
                    REGBETA(smoke, cp.arange(3, dtype=cp.float64), 2)
                    cp.cuda.get_current_stream().synchronize()
                    props = cp.cuda.runtime.getDeviceProperties(device)
                self._cp = cp
                self.name = 'cuda'
                label = props['name']
                if isinstance(label, bytes):
                    label = label.decode('utf-8')
                self.device_info = {'id': device, 'name': label,
                                    'memory_bytes': int(props['totalGlobalMem']),
                                    'cupy': cp.__version__, 'dtype': 'float64'}
            except Exception as exc:
                message = ('CUDA 初始化失败。请确认 NVIDIA 驱动、匹配 CUDA 版本的 CuPy、'
                           f'以及 --device 参数；详情：{exc}')
                if mode == 'cuda':
                    raise RuntimeError(message) from exc
                self.fallbacks.append({'stage': 'initialization', 'reason': str(exc)})
                print(message + '；auto 模式改用 CPU。', flush=True)

    def _clone(self, function):
        if function in self._functions:
            return self._functions[function]
        from src.cuda import ts_operators, cross_section, special
        modules = {'src.lib.ts_operators': ts_operators,
                   'src.lib.cross_section': cross_section,
                   'src.lib.special': special}
        namespace = function.__globals__.copy()
        namespace['np'] = _CudaNumpy(self._cp)
        for name, value in list(namespace.items()):
            module_name = getattr(value, '__module__', None)
            if module_name in modules and hasattr(modules[module_name], name):
                namespace[name] = getattr(modules[module_name], name)

        def gpu_import(name, globals=None, locals=None, fromlist=(), level=0):
            if level == 0 and name in modules and fromlist:
                return modules[name]
            return builtins.__import__(name, globals, locals, fromlist, level)

        namespace['__builtins__'] = {**vars(builtins), '__import__': gpu_import}
        source = textwrap.dedent(inspect.getsource(function))
        tree = ast.parse(source)
        if any(isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow)
               for node in ast.walk(tree)):
            from src.cuda.power import numpy_power

            def compatible_power(base, exponent):
                self._power_factors.add(function.__name__)
                self._power_calls += 1
                return numpy_power(base, exponent, operator=True)

            namespace['_numpy_power_operator'] = compatible_power
            tree = _PowerDispatch().visit(tree)
            ast.fix_missing_locations(tree)
            ast.increment_lineno(tree, function.__code__.co_firstlineno - 1)
            exec(compile(tree, function.__code__.co_filename, 'exec'), namespace)
            clone = namespace[function.__name__]
        else:
            clone = types.FunctionType(function.__code__, namespace, function.__name__,
                                       function.__defaults__, function.__closure__)
        clone.__kwdefaults__ = function.__kwdefaults__
        self._functions[function] = clone
        return clone

    def _inputs(self, function, data):
        if self._source_data is not data:
            self._device_data.clear()
            self._source_data = data
            self._cp.get_default_memory_pool().free_all_blocks()
        # Ignore genuine quote and qualification fields; they are only needed
        # for CPU return-label construction, never for the factor formulas.
        inputs = {}
        for name, parameter in inspect.signature(function).parameters.items():
            if parameter.kind == inspect.Parameter.VAR_KEYWORD or name not in data:
                continue
            if name not in self._device_data:
                value = data[name]
                self._device_data[name] = (self._cp.asarray(value, dtype=self._cp.float64)
                                           if isinstance(value, np.ndarray) else value)
            inputs[name] = self._device_data[name]
        return inputs

    def _oom_fallback(self, stage, exc):
        if self.requested != 'auto' or not isinstance(exc, self._cp.cuda.memory.OutOfMemoryError):
            raise exc
        self.fallbacks.append({'stage': stage, 'reason': 'CUDA out of memory'})
        print(f'{stage}: GPU 显存不足，本次计算改用 CPU。', flush=True)

    def factor(self, function, data):
        if self.name == 'cpu':
            return function(**data)
        cp = self._cp
        try:
            with cp.cuda.Device(self._device_id):
                result = self._clone(function)(**self._inputs(function, data))
                host_result = cp.asnumpy(result)
                del result
                return host_result
        except cp.cuda.memory.OutOfMemoryError as exc:
            self._oom_fallback(function.__name__, exc)
            return function(**data)
        finally:
            with cp.cuda.Device(self._device_id):
                cp.get_default_memory_pool().free_all_blocks()

    def daily_rank_ic(self, factor, returns, min_stocks=20):
        if self.name == 'cpu':
            return daily_rank_ic(factor, returns, min_stocks)
        from src.cuda.cross_section import daily_rank_ic_cuda
        cp = self._cp
        try:
            with cp.cuda.Device(self._device_id):
                result = daily_rank_ic_cuda(factor, returns, min_stocks)
                return cp.asnumpy(result)
        except cp.cuda.memory.OutOfMemoryError as exc:
            self._oom_fallback('daily_rank_ic', exc)
            return daily_rank_ic(factor, returns, min_stocks)
        finally:
            with cp.cuda.Device(self._device_id):
                cp.get_default_memory_pool().free_all_blocks()

    def describe(self):
        return {'requested': self.requested, 'backend': self.name,
                'device': self.device_info, 'fallbacks': self.fallbacks,
                'cpu_compatibility': {'operation': 'NumPy power preserves ranking ties',
                                      'operator_calls': self._power_calls,
                                      'factors': sorted(self._power_factors)} if self.name == 'cuda' else None}


def backend_arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--backend', choices=('cpu', 'cuda', 'auto'), default='cpu',
                        help='cpu: reference (default); cuda: require GPU; auto: GPU with explicit CPU fallback')
    parser.add_argument('--device', type=int, default=0, help='CUDA device index (default: 0)')
    parser.add_argument('--output-dir', help='Override output folder (default: project/output)')
    parser.add_argument('--resume', help='Resume completed factor checkpoints from a previous run directory')
    return parser.parse_args()
