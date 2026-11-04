"""The operator missing-value contract on CUDA, always in float64."""
import numpy as np
import cupy as cp


def as_float(values):
    result = cp.array(values, dtype=cp.float64, copy=True, order='C')
    result[~cp.isfinite(result)] = cp.nan
    return result


def panel(values):
    result = as_float(values)
    if result.ndim != 2:
        raise ValueError('算子面板必须为二维数组，行是日期、列是股票。')
    return result


def window(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError('窗口长度必须为正整数。')
    return int(value)


def finish(values):
    return as_float(values)


def condition(values):
    values = as_float(values)
    return cp.where(cp.isfinite(values), (values != 0).astype(cp.float64), cp.nan)
