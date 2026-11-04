"""Shared numerical input rules for the Alpha191 operator layer.

Missing numerical input is represented by NaN. Neither infinity nor a missing
boolean condition may be silently converted into an observation.
"""
import numpy as np


def as_float(values):
    """Return an independent float array with every nonfinite value as NaN."""
    result = np.array(values, dtype=np.float64, copy=True)
    result[~np.isfinite(result)] = np.nan
    return result


def panel(values):
    """Validate the shared (date, stock) shape, without modifying the caller."""
    result = as_float(values)
    if result.ndim != 2:
        raise ValueError('算子面板必须为二维数组，行是日期、列是股票。')
    return result


def window(value):
    """A rolling window or sequence length is a strictly positive integer."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError('窗口长度必须为正整数。')
    return int(value)


def finish(values):
    """Keep undefined/overflowed results missing; do not repair them as zero."""
    return as_float(values)


def condition(values):
    """Three-state condition: finite nonzero=1, finite zero=0, missing=NaN."""
    result = as_float(values)
    known = np.isfinite(result)
    result[known] = (result[known] != 0).astype(float)
    return result
